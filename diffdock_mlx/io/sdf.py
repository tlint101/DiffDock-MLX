"""CSV batch input loader, multi-record ``.sdf`` pose writer, and batch results CSV writer.

Pure Python stdlib ``csv`` + RDKit (optional ``pandas`` is lazily imported only when DataFrame I/O is requested):
- Parses ``name,smiles`` batch CSVs (preserving arbitrary extra user columns verbatim,
  accepting a shared ``--protein_path`` or per-row ``protein_path`` override, optional
  per-row pocket columns ``ref_ligand`` and ``pocket_center_{x,y,z}``, and failing
  fast on ``protein_sequence`` without ``protein_path`` because ESMFold is out of scope).
- Uncenters predicted poses by ``+ original_center``, ranks by DiffDock confidence
  (descending) or VinaMetal affinity (ascending) with optional PoseBusters ranking or
  filtering (``pb_filter``), embeds ``MOL_NAME``, ``POSE_RANK``, ``DIFFDOCK_CONFIDENCE``,
  ``VINA_AFFINITY``, ``VINA_INTER``, ``VINA_INTRA``, ``PB_VALID``, and ``PB_FAILED`` with
  record title ``_Name = <mol_name>_rank<r>``, and writes multi-pose ``.sdf`` outputs.
- Writes incremental per-pose ``results.csv`` preserving all original input columns in
  input order followed by score/validation/status columns.
"""

from __future__ import annotations

import copy
import csv
import io
import math
import operator
import re
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from types import TracebackType
from typing import IO, TYPE_CHECKING, Any, Self

import numpy as np
from rdkit import Chem
from rdkit.Geometry import Point3D

from diffdock_mlx.config import VALID_PB_FILTERS

if TYPE_CHECKING:
    from diffdock_mlx.io.posebusters import PoseBustersResult
    from diffdock_mlx.io.vina import VinaScore

RESULTS_SCORE_COLUMNS: tuple[str, ...] = (
    "pose_rank",
    "diffdock_confidence",
    "vina_affinity",
    "vina_inter",
    "vina_intra",
    "pb_valid",
    "pb_failed",
    "status",
)
POSE_FILTER_COLUMNS: tuple[str, ...] = (
    "name",
    "pose_rank",
    "diffdock_confidence",
    "vina_affinity",
    "vina_inter",
    "vina_intra",
    "pb_valid",
    "pb_failed",
)
_VALID_RANK_BY: frozenset[str] = frozenset({"confidence", "vina"})
_VALID_PB_FILTERS: frozenset[str] = frozenset(VALID_PB_FILTERS)
_RANK_SUFFIX_RE = re.compile(r"_rank(\d+)$")


@dataclass(frozen=True)
class ComplexInput:
    """
    Single complex specification loaded from a batch CSV or DataFrame.

    :ivar complex_name: Validated safe molecule/complex identifier.
    :ivar protein_path: Path to the receptor ``.pdb`` file.
    :ivar ligand: Ligand SMILES string or 3D ligand structure file path.
    :ivar row_data: Verbatim original input columns mapped to string values in input order.
    :ivar ref_ligand: Optional per-row reference ligand file path (``.sdf``/``.mol2``/
        ``.pdb``/``.pdbqt``) defining the binding pocket (primary override).
    :ivar pocket_center: Optional per-row explicit 3D pocket center ``(x, y, z)`` in
        raw PDB Ångströms (secondary fallback).
    """

    complex_name: str
    protein_path: Path
    ligand: str
    row_data: dict[str, str] = field(default_factory=dict)
    ref_ligand: str | None = None
    pocket_center: tuple[float, float, float] | None = None


@dataclass(frozen=True)
class PoseResult:
    """Ranked docked pose record with confidence, optional VinaMetal/PoseBusters scores, and SDF path."""

    rank: int
    confidence: float | None
    vina_affinity: float | None
    vina_inter: float | None
    vina_intra: float | None
    sdf_path: Path
    pb_valid: bool | None = None
    pb_failed: str | None = None


def validate_complex_name(name: str) -> str:
    """
    Validate that ``name`` is a single safe filename/directory component without traversal.

    :param name: Candidate molecule or complex identifier.
    :return: The validated identifier string.
    :raises ValueError: If ``name`` is empty, has leading/trailing whitespace, contains control
        characters or path separators, is ``.``/``..``, or is absolute.
    """
    if (
        not isinstance(name, str)
        or not name.strip()
        or name != name.strip()
        or name.strip() in (".", "..")
        or any(ord(c) < 32 or ord(c) == 127 for c in name)
        or "/" in name
        or "\\" in name
        or Path(name).is_absolute()
    ):
        raise ValueError(
            f"Invalid complex_name {name!r}: must be a single safe name "
            "without leading/trailing whitespace, control characters, path separators, or traversal."
        )
    return name


def _stringify_cell(value: Any) -> str:
    """Format a CSV or DataFrame cell as a string, mapping None/NaN/NA/NaT to ''."""
    if value is None:
        return ""
    if isinstance(value, float) and math.isnan(value):
        return ""
    try:
        is_neq = operator.ne(value, value)
        if isinstance(is_neq, (bool, np.bool_)) and bool(is_neq):
            return ""
        if str(is_neq) == "<NA>":
            return ""
    except (TypeError, ValueError):
        pass
    text = str(value)
    if text in ("<NA>", "NaT"):
        return ""
    return text


def _clean_csv_cell(value: str | None) -> str | None:
    if value is None:
        return None
    stripped = value.strip()
    if not stripped or stripped.lower() in ("nan", "none"):
        return None
    return stripped


def _parse_pocket_center_row(
    row_data: Mapping[str, str],
    pc_cols: tuple[str | None, str | None, str | None],
    *,
    source_label: str,
    row_idx: int,
    complex_name: str,
) -> tuple[float, float, float] | None:
    """
    Parse optional per-row ``pocket_center_{x,y,z}`` columns with strict all-or-none validation.

    :param row_data: Mapping of original input column names to stringified cell values.
    :param pc_cols: Resolved column names ``(x_col, y_col, z_col)`` or ``None`` if absent.
    :param source_label: Human-readable input source label for error messages.
    :param row_idx: Zero-based input row index for error messages.
    :param complex_name: Validated molecule/complex name for error messages.
    :return: Validated finite ``(x, y, z)`` float tuple, or ``None`` when all three are blank.
    :raises ValueError: If only one or two coordinates are populated (all-or-none violation) or
        if any coordinate cannot be parsed as a finite float.
    """
    axis_names = ("pocket_center_x", "pocket_center_y", "pocket_center_z")
    raw_vals = [
        _clean_csv_cell(row_data.get(col)) if col is not None else None
        for col in pc_cols
    ]

    filled_count = sum(v is not None for v in raw_vals)
    if filled_count == 0:
        return None
    if filled_count != 3:
        present_axes = [
            axis for axis, val in zip(axis_names, raw_vals, strict=True) if val is not None
        ]
        missing_axes = [
            axis for axis, val in zip(axis_names, raw_vals, strict=True) if val is None
        ]
        raise ValueError(
            f"{source_label} row {row_idx} ({complex_name!r}) has incomplete pocket_center "
            f"coordinates (provided {', '.join(present_axes)}; missing {', '.join(missing_axes)}). "
            "Specify all three of 'pocket_center_x', 'pocket_center_y', 'pocket_center_z' "
            "or leave all three blank."
        )

    parsed: list[float] = []
    for axis, raw in zip(axis_names, raw_vals, strict=True):
        assert raw is not None
        try:
            val = float(raw)
        except ValueError as exc:
            raise ValueError(
                f"{source_label} row {row_idx} ({complex_name!r}) has invalid float for "
                f"{axis!r}: {raw!r}."
            ) from exc
        if not math.isfinite(val):
            raise ValueError(
                f"{source_label} row {row_idx} ({complex_name!r}) has non-finite float for "
                f"{axis!r}: {raw!r}."
            )
        parsed.append(val)

    return (parsed[0], parsed[1], parsed[2])


def _build_col_map(columns: Sequence[str]) -> dict[str, str]:
    """
    Map stripped lowercased column names to their first matching original header.

    :param columns: Sequence of original column headers.
    :return: Dictionary mapping ``col.strip().lower()`` to the first matching header string.
    """
    col_by_lower: dict[str, str] = {}
    for col in columns:
        low = col.strip().lower()
        if low not in col_by_lower:
            col_by_lower[low] = col
    return col_by_lower


def _parse_batch_rows(
    rows: Iterable[Mapping[Any, Any]],
    input_columns: Sequence[str],
    *,
    source_label: str,
    default_protein_path: Path | str | None = None,
) -> tuple[list[ComplexInput], list[str]]:
    """
    Shared row parser and validator for CSV files and duck-typed DataFrames.

    Recognizes ``name``, ``smiles``, ``protein_path``, ``protein_sequence``, ``ref_ligand``,
    and ``pocket_center_{x,y,z}`` headers case-insensitively while preserving every original
    input column verbatim in input order in ``ComplexInput.row_data`` and the returned column
    list.

    :param rows: Iterable of row mappings keyed by original column names.
    :param input_columns: Sequence of original column names in input order.
    :param source_label: Human-readable input source label for error messages.
    :param default_protein_path: Optional shared receptor ``.pdb`` path used when a row omits
        ``protein_path``.
    :return: Tuple ``(entries, input_columns)`` preserving exact input row and column order.
    :raises ValueError: If required columns/values are missing, names are duplicate or unsafe,
        a row supplies ``protein_sequence`` without ``protein_path``, or per-row
        ``pocket_center_{x,y,z}`` values violate all-or-none finite float validation.
    """
    cols = [str(c) for c in input_columns]
    col_by_lower = _build_col_map(cols)

    missing_cols = [col for col in ("name", "smiles") if col not in col_by_lower]
    if missing_cols:
        raise ValueError(
            f"{source_label} must include 'name' and 'smiles' columns "
            f"(missing: {', '.join(missing_cols)}). Found columns: {cols}"
        )

    name_col = col_by_lower["name"]
    smiles_col = col_by_lower["smiles"]
    prot_col = col_by_lower.get("protein_path")
    seq_col = col_by_lower.get("protein_sequence")
    ref_lig_col = col_by_lower.get("ref_ligand")
    pc_cols: tuple[str | None, str | None, str | None] = (
        col_by_lower.get("pocket_center_x"),
        col_by_lower.get("pocket_center_y"),
        col_by_lower.get("pocket_center_z"),
    )
    default_prot = (
        _clean_csv_cell(str(default_protein_path)) if default_protein_path is not None else None
    )

    entries: list[ComplexInput] = []
    seen_names: set[str] = set()
    for idx, row in enumerate(rows):
        row_data = {col: _stringify_cell(row.get(col)) for col in cols}

        raw_name = _clean_csv_cell(row_data.get(name_col))
        if raw_name is None:
            raise ValueError(f"{source_label} row {idx} is missing required 'name' value.")
        complex_name = validate_complex_name(raw_name)

        if complex_name in seen_names:
            raise ValueError(
                f"Duplicate molecule name {complex_name!r} at {source_label} row {idx}"
            )
        seen_names.add(complex_name)

        row_prot = _clean_csv_cell(row_data.get(prot_col)) if prot_col is not None else None
        resolved_prot = row_prot if row_prot is not None else default_prot
        protein_sequence = (
            _clean_csv_cell(row_data.get(seq_col)) if seq_col is not None else None
        )

        if resolved_prot is None:
            if protein_sequence is not None:
                raise ValueError(
                    f"{source_label} row {idx} ({complex_name!r}) supplies 'protein_sequence' "
                    "without 'protein_path'. ESMFold structure prediction is out of "
                    "scope for DiffDock-MLX; please pass --protein_path or provide "
                    "a PDB file in 'protein_path'."
                )
            raise ValueError(
                f"{source_label} row {idx} ({complex_name!r}) is missing a receptor PDB: "
                "pass --protein_path or include a 'protein_path' column."
            )

        ligand_val = _clean_csv_cell(row_data.get(smiles_col))
        if ligand_val is None:
            raise ValueError(f"{source_label} row {idx} ({complex_name!r}) is missing 'smiles'.")

        ref_ligand = (
            _clean_csv_cell(row_data.get(ref_lig_col)) if ref_lig_col is not None else None
        )
        pocket_center = _parse_pocket_center_row(
            row_data,
            pc_cols,
            source_label=source_label,
            row_idx=idx,
            complex_name=complex_name,
        )

        entries.append(
            ComplexInput(
                complex_name=complex_name,
                protein_path=Path(resolved_prot),
                ligand=ligand_val,
                row_data=row_data,
                ref_ligand=ref_ligand,
                pocket_center=pocket_center,
            )
        )

    return entries, cols


def load_batch_csv(
    csv_path: Path | str,
    *,
    default_protein_path: Path | str | None = None,
) -> tuple[list[ComplexInput], list[str]]:
    """
    Parse a ``name,smiles`` batch CSV file.

    Matches ``name``, ``smiles``, ``protein_path``, ``protein_sequence``, ``ref_ligand``, and
    ``pocket_center_{x,y,z}`` headers case-insensitively (e.g. ``Name`` / ``SMILES`` /
    ``Ref_Ligand``) while preserving exact original input column names and order in
    ``ComplexInput.row_data`` and ``results.csv``. Rows may optionally specify
    ``protein_path`` to override ``default_protein_path``, ``ref_ligand`` for per-row pocket
    reference ligands, and all three of ``pocket_center_x``, ``pocket_center_y``,
    ``pocket_center_z`` (validated all-or-none as finite floats), and fail fast if
    ``protein_sequence`` is provided without a PDB path (ESMFold is out of scope).

    :param csv_path: Path to input ``.csv`` file (UTF-8 or UTF-8 with BOM).
    :param default_protein_path: Shared receptor ``.pdb`` path used for any row that omits
        ``protein_path`` (per-row ``protein_path`` overrides when present).
    :return: Tuple ``(entries, input_columns)`` preserving exact input CSV row and column order.
    :raises FileNotFoundError: If ``csv_path`` does not exist.
    :raises ValueError: If required columns/values are missing, molecule names are duplicate or
        unsafe, a row supplies ``protein_sequence`` without ``protein_path``, or per-row
        ``pocket_center_{x,y,z}`` values are incomplete or non-finite.
    """
    path = Path(csv_path).expanduser()
    if not path.is_file():
        raise FileNotFoundError(f"Batch CSV not found: {path}")

    with path.open("r", encoding="utf-8-sig", newline="") as fh:
        reader = csv.DictReader(fh)
        input_columns = list(reader.fieldnames or ())
        return _parse_batch_rows(
            reader,
            input_columns,
            source_label=f"CSV {path}",
            default_protein_path=default_protein_path,
        )


def load_batch_dataframe(
    df: Any,
    *,
    default_protein_path: Path | str | None = None,
) -> tuple[list[ComplexInput], list[str]]:
    """
    Parse a duck-typed DataFrame (e.g. ``pandas.DataFrame``) without importing pandas.

    Matches ``name``, ``smiles``, ``protein_path``, ``protein_sequence``, ``ref_ligand``, and
    ``pocket_center_{x,y,z}`` headers case-insensitively while preserving exact original
    column names and order in ``ComplexInput.row_data`` and ``results.csv``. ``None`` /
    ``NaN`` / ``<NA>`` / ``NaT`` cells are normalized to ``""``.

    :param df: Duck-typed DataFrame exposing ``columns`` and ``to_dict(orient="records")``.
    :param default_protein_path: Shared receptor ``.pdb`` path used for any row that omits
        ``protein_path`` (per-row ``protein_path`` overrides when present).
    :return: Tuple ``(entries, input_columns)`` preserving exact input row and column order.
    :raises TypeError: If ``df`` does not expose ``columns`` and ``to_dict``.
    :raises ValueError: If required columns/values are missing, molecule names are duplicate or
        unsafe, a row supplies ``protein_sequence`` without ``protein_path``, or per-row
        ``pocket_center_{x,y,z}`` values are incomplete or non-finite.
    """
    if not (hasattr(df, "columns") and hasattr(df, "to_dict")):
        raise TypeError(
            "Expected a DataFrame-like object with 'columns' and 'to_dict', "
            f"got {type(df).__name__}"
        )
    input_columns = [str(c) for c in df.columns]
    records = [
        {str(k): _stringify_cell(v) for k, v in rec.items()}
        for rec in df.to_dict(orient="records")
    ]
    return _parse_batch_rows(
        records,
        input_columns,
        source_label="DataFrame",
        default_protein_path=default_protein_path,
    )


def extract_primary_confidence(confidence: Any) -> float:
    """Safely slice the primary confidence logit (``reshape(-1)[0]``), clamping non-finite (``NaN``/``±Inf``) values to ``-1000.0``."""
    arr = np.asarray(confidence, dtype=np.float64).reshape(-1)
    if arr.size == 0:
        return -1000.0
    val = float(arr[0])
    if not math.isfinite(val):
        return -1000.0
    return val


def _prepare_pose_template_and_center(
    rdkit_mol: Chem.Mol,
    original_center: Any,
    *,
    remove_hs: bool = True,
) -> tuple[Chem.Mol, np.ndarray]:
    """
    Deep-copy a template RDKit molecule (optionally stripping hydrogens) and normalize ``original_center``.

    :param rdkit_mol: Template RDKit molecule (deep-copied; never mutated in place).
    :param original_center: Receptor centering offset convertible to shape ``(1, 3)`` float64.
    :param remove_hs: If ``True``, strip hydrogens via ``Chem.RemoveAllHs``.
    :return: Tuple ``(template_mol, center)`` where ``center`` has shape ``(1, 3)`` float64.
    """
    center = np.asarray(original_center, dtype=np.float64).reshape(1, 3)
    template_mol = copy.deepcopy(rdkit_mol)
    if remove_hs:
        template_mol = Chem.RemoveAllHs(template_mol)
    return template_mol, center


def _build_mol_with_coords(
    mol: Chem.Mol,
    coords: np.ndarray,
    *,
    target_label: str,
    title: str | None = None,
    properties: Mapping[str, str] | None = None,
) -> Chem.Mol:
    """
    Deep-copy ``mol``, apply 3D coordinates ``(N, 3)``, and set optional title/properties.

    :param mol: Template RDKit molecule (deep-copied; never mutated in place).
    :param coords: Finite 3D coordinate array of shape ``(mol.GetNumAtoms(), 3)``.
    :param target_label: Human-readable target label included in non-finite coordinate errors.
    :param title: Optional SDF record ``_Name`` title.
    :param properties: Optional mapping of SDF property tag names to string values.
    :return: Deep-copied RDKit molecule with updated 3D conformer coordinates.
    :raises ValueError: If ``coords`` shape disagrees with ``mol`` atom count or contains non-finite values.
    """
    pts = np.asarray(coords, dtype=np.float64)
    n_atoms = mol.GetNumAtoms()
    if pts.shape != (n_atoms, 3):
        raise ValueError(
            f"Coordinates shape {pts.shape} does not match molecule atom count ({n_atoms}, 3)"
        )
    if not np.isfinite(pts).all():
        raise ValueError(f"Non-finite coordinates encountered for {target_label}")

    mol_copy = copy.deepcopy(mol)
    if mol_copy.GetNumConformers() == 0:
        mol_copy.AddConformer(Chem.Conformer(n_atoms), assignId=True)
    conf = mol_copy.GetConformer()
    for atom_idx in range(n_atoms):
        x, y, z = pts[atom_idx]
        conf.SetAtomPosition(atom_idx, Point3D(float(x), float(y), float(z)))
    if title is not None:
        mol_copy.SetProp("_Name", str(title))
    if properties:
        for key, value in properties.items():
            mol_copy.SetProp(str(key), str(value))
    return mol_copy


def build_uncentered_pose_mols(
    rdkit_mol: Chem.Mol,
    poses: Sequence[Any],
    original_center: Any,
    *,
    remove_hs: bool = True,
) -> list[Chem.Mol]:
    """
    Build deep-copied RDKit molecules for each pose uncentered by ``+ original_center``.

    :param rdkit_mol: Template RDKit molecule (deep-copied; never mutated in place).
    :param poses: Sequence of origin-centered 3D coordinate arrays of shape ``(N_atoms, 3)``.
    :param original_center: Receptor centering offset ``(3,)`` or ``(1, 3)`` added back to poses.
    :param remove_hs: Strip hydrogens from ``rdkit_mol`` before assigning pose coordinates.
    :return: List of uncentered RDKit ``Chem.Mol`` objects in input pose order.
    """
    template_mol, center = _prepare_pose_template_and_center(
        rdkit_mol, original_center, remove_hs=remove_hs
    )
    return [
        _build_mol_with_coords(
            template_mol,
            np.asarray(pose, dtype=np.float64) + center,
            target_label=f"pose_{idx}",
        )
        for idx, pose in enumerate(poses)
    ]


def _format_pose_score_fields(
    res: PoseResult,
    *,
    uppercase_keys: bool = False,
    omit_missing: bool = False,
) -> dict[str, str]:
    """
    Format numeric pose score and PoseBusters fields for SDF tags or ``results.csv`` rows.

    :param res: Ranked :class:`PoseResult` to format.
    :param uppercase_keys: If ``True``, emit uppercase SDF tag names; otherwise lowercase CSV headers.
    :param omit_missing: If ``True``, omit fields whose value is ``None`` (SDF tag semantics);
        otherwise emit ``""`` (CSV cell semantics).
    :return: Ordered dictionary of formatted field strings.
    """
    raw_fields: tuple[tuple[str, str | None], ...] = (
        ("pose_rank", str(res.rank)),
        ("diffdock_confidence", f"{res.confidence:.4f}" if res.confidence is not None else None),
        ("vina_affinity", f"{res.vina_affinity:.3f}" if res.vina_affinity is not None else None),
        ("vina_inter", f"{res.vina_inter:.3f}" if res.vina_inter is not None else None),
        ("vina_intra", f"{res.vina_intra:.3f}" if res.vina_intra is not None else None),
        ("pb_valid", ("True" if res.pb_valid else "False") if res.pb_valid is not None else None),
        ("pb_failed", str(res.pb_failed) if res.pb_failed is not None else None),
    )
    return {
        (key.upper() if uppercase_keys else key): ("" if val is None else val)
        for key, val in raw_fields
        if not (omit_missing and val is None)
    }


def write_poses_sdf(
    rdkit_mol: Chem.Mol,
    poses: Sequence[Any],
    confidences: Sequence[Any] | None,
    original_center: Any,
    sdf_path: Path | str,
    *,
    mol_name: str = "complex",
    remove_hs: bool = True,
    vina_scores: Sequence[VinaScore | None] | None = None,
    pb_results: Sequence[PoseBustersResult | None] | None = None,
    pb_filter: str = "none",
    rank_by: str = "confidence",
    writer: Chem.SDWriter | None = None,
) -> list[PoseResult]:
    """
    Uncenter, rank/filter poses, embed SDF metadata, and write multi-record ``.sdf`` output.

    Each pose record is titled ``_Name = <mol_name>_rank<r>`` and embeds ``MOL_NAME``,
    ``POSE_RANK``, plus ``DIFFDOCK_CONFIDENCE`` (when ``confidences`` is provided),
    ``VINA_AFFINITY``, ``VINA_INTER``, ``VINA_INTRA`` (when ``vina_scores`` is present),
    and ``PB_VALID``, ``PB_FAILED`` (when ``pb_results`` is present). When ``writer`` is
    passed, records are appended directly to that open ``Chem.SDWriter`` without closing it
    (used for ``sdf_mode="multiple"`` combined batch SDFs); otherwise a new ``Chem.SDWriter``
    is opened and closed at ``sdf_path``. If ``pb_filter="drop"`` leaves zero passing poses,
    no records (and no empty SDF file) are written and ``[]`` is returned.

    :param rdkit_mol: Template RDKit molecule (deep-copied; never mutated in place).
    :param poses: Sequence of origin-centered 3D coordinate arrays of shape ``(N_atoms, 3)``.
    :param confidences: Optional sequence of confidence logits matching ``poses`` length.
    :param original_center: Receptor centering offset ``(3,)`` or ``(1, 3)`` added back to poses.
    :param sdf_path: Destination ``.sdf`` path (recorded on returned :class:`PoseResult` items).
    :param mol_name: Molecule identifier embedded in ``_Name`` and ``MOL_NAME``.
    :param remove_hs: Strip hydrogens from ``rdkit_mol`` before writing (default ``True``).
    :param vina_scores: Optional sequence of :class:`VinaScore` (or ``None``) matching ``poses``.
    :param pb_results: Optional sequence of :class:`PoseBustersResult` (or ``None``) matching ``poses``.
    :param pb_filter: PoseBusters filtering/ranking policy: ``"none"`` (annotate only),
        ``"rank"`` (promote ``pb_valid=True`` ahead of invalid poses preserving ``rank_by``),
        or ``"drop"`` (discard invalid poses).
    :param rank_by: Pose ranking metric, ``"confidence"`` (descending) or ``"vina"`` (ascending).
    :param writer: Optional open ``Chem.SDWriter`` for streaming multiple molecules into one SDF.
    :return: List of ranked :class:`PoseResult` records in written order.
    :raises ValueError: If ``rank_by`` or ``pb_filter`` is unsupported or score sequence lengths
        disagree with ``poses``.
    """
    rank_mode = str(rank_by).strip().lower()
    if rank_mode not in _VALID_RANK_BY:
        raise ValueError(f"Unsupported rank_by {rank_by!r}; expected 'confidence' or 'vina'.")
    pb_filter_mode = str(pb_filter).strip().lower()
    if pb_filter_mode not in _VALID_PB_FILTERS:
        raise ValueError(
            f"Unsupported pb_filter {pb_filter!r}; expected one of {VALID_PB_FILTERS}."
        )

    n_poses = len(poses)
    if vina_scores is not None and len(vina_scores) != n_poses:
        raise ValueError(
            f"Number of vina_scores ({len(vina_scores)}) != number of poses ({n_poses})"
        )
    if pb_results is not None and len(pb_results) != n_poses:
        raise ValueError(
            f"Number of pb_results ({len(pb_results)}) != number of poses ({n_poses})"
        )
    if confidences is not None and len(confidences) != n_poses:
        raise ValueError(
            f"Number of confidences ({len(confidences)}) != number of poses ({n_poses})"
        )
    if n_poses == 0:
        return []

    template_mol, center = _prepare_pose_template_and_center(
        rdkit_mol, original_center, remove_hs=remove_hs
    )
    uncentered = [np.asarray(p, dtype=np.float64) + center for p in poses]

    def _vina_key(pose_idx: int, conf_tie: float) -> tuple[int, float, float, int]:
        vs = vina_scores[pose_idx] if vina_scores is not None else None
        if vs is None or not np.isfinite(vs.affinity):
            return (1, float("inf"), conf_tie, pose_idx)
        return (0, float(vs.affinity), conf_tie, pose_idx)

    scores: list[float] | None = (
        [extract_primary_confidence(c) for c in confidences] if confidences is not None else None
    )
    if scores is None:
        order = (
            sorted(range(n_poses), key=lambda i: _vina_key(i, 0.0))
            if (rank_mode == "vina" and vina_scores is not None)
            else list(range(n_poses))
        )
    elif rank_mode == "vina":
        order = sorted(range(n_poses), key=lambda i: _vina_key(i, -scores[i]))
    else:
        order = sorted(range(n_poses), key=lambda i: (-scores[i], i))

    if pb_results is not None:
        if pb_filter_mode == "rank":
            order = [
                i for i in order if pb_results[i] is not None and pb_results[i].pb_valid
            ] + [
                i for i in order if pb_results[i] is None or not pb_results[i].pb_valid
            ]
        elif pb_filter_mode == "drop":
            order = [
                i for i in order if pb_results[i] is not None and pb_results[i].pb_valid
            ]

    if not order:
        return []

    out_path = Path(sdf_path).expanduser()
    prepared_mols: list[Chem.Mol] = []
    results: list[PoseResult] = []
    for rank_idx, pose_idx in enumerate(order):
        rank = rank_idx + 1
        conf_val = float(scores[pose_idx]) if scores is not None else None
        vs = vina_scores[pose_idx] if vina_scores is not None else None
        pbr = pb_results[pose_idx] if pb_results is not None else None
        pose_result = PoseResult(
            rank=rank,
            confidence=conf_val,
            vina_affinity=float(vs.affinity) if vs is not None else None,
            vina_inter=float(vs.inter) if vs is not None else None,
            vina_intra=float(vs.intra) if vs is not None else None,
            sdf_path=out_path,
            pb_valid=bool(pbr.pb_valid) if pbr is not None else None,
            pb_failed=str(pbr.pb_failed) if pbr is not None else None,
        )
        props = {
            "MOL_NAME": mol_name,
            **_format_pose_score_fields(pose_result, uppercase_keys=True, omit_missing=True),
        }
        mol_copy = _build_mol_with_coords(
            template_mol,
            uncentered[pose_idx],
            target_label=str(out_path),
            title=f"{mol_name}_rank{rank}",
            properties=props,
        )
        prepared_mols.append(mol_copy)
        results.append(pose_result)

    owns_writer = writer is None
    if owns_writer:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        active_writer = Chem.SDWriter(str(out_path))
    else:
        active_writer = writer

    try:
        for mol_copy in prepared_mols:
            active_writer.write(mol_copy)
    finally:
        if owns_writer:
            active_writer.close()

    return results


class BatchResultsCSVWriter:
    """
    Incremental stdlib ``csv.DictWriter`` context manager for batch docking results.

    Preserves all user input columns in input order followed by canonical lowercase
    :data:`RESULTS_SCORE_COLUMNS`. Any user input column whose stripped lowercased name
    collides with a reserved output column is disambiguated as ``input_<col>`` (appending
    ``_1``, ``_2``, ... if ``input_<col>`` also collides case-insensitively) so user data
    is preserved verbatim and downstream tools such as :func:`pose_filter` always read the
    canonical output columns.
    """

    def __init__(self, csv_path: Path | str, input_columns: Sequence[str]) -> None:
        """
        Initialize the batch CSV writer and resolve output fieldnames.

        :param csv_path: Destination ``results.csv`` path (supports ``~`` expansion).
        :param input_columns: Sequence of original input column names in input order.
        """
        self.csv_path = Path(csv_path).expanduser()
        self.input_columns = list(input_columns)

        reserved_lower: frozenset[str] = frozenset(c.strip().lower() for c in RESULTS_SCORE_COLUMNS)
        used_lower: set[str] = set(reserved_lower)
        for col in self.input_columns:
            low = col.strip().lower()
            if low not in reserved_lower:
                used_lower.add(low)

        self._input_col_map: list[tuple[str, str]] = []
        output_input_cols: list[str] = []
        for col in self.input_columns:
            low = col.strip().lower()
            if low in reserved_lower:
                base_name = f"input_{col.strip()}"
                candidate = base_name
                suffix = 1
                while candidate.strip().lower() in used_lower:
                    candidate = f"{base_name}_{suffix}"
                    suffix += 1
                used_lower.add(candidate.strip().lower())
                out_col = candidate
            else:
                out_col = col
            self._input_col_map.append((col, out_col))
            output_input_cols.append(out_col)

        self.fieldnames = [*output_input_cols, *RESULTS_SCORE_COLUMNS]
        self._fh: IO[str] | None = None
        self._writer: csv.DictWriter[str] | None = None

    def __enter__(self) -> Self:
        self.csv_path.parent.mkdir(parents=True, exist_ok=True)
        self._fh = self.csv_path.open("w", encoding="utf-8", newline="")
        self._writer = csv.DictWriter(
            self._fh,
            fieldnames=self.fieldnames,
            extrasaction="ignore",
        )
        self._writer.writeheader()
        self._fh.flush()
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        del exc_type, exc, tb
        if self._fh is not None:
            self._fh.close()
        self._fh = None
        self._writer = None

    def _require_open(self) -> tuple[IO[str], csv.DictWriter[str]]:
        if self._fh is None or self._writer is None:
            raise RuntimeError("BatchResultsCSVWriter must be used inside a 'with' block.")
        return self._fh, self._writer

    def write_poses(
        self,
        row_data: Mapping[str, str],
        pose_results: Sequence[PoseResult],
    ) -> None:
        """Append one CSV row per ``PoseResult`` and flush immediately."""
        fh, writer = self._require_open()
        base = {out_col: str(row_data.get(src_col, "")) for src_col, out_col in self._input_col_map}
        for res in pose_results:
            writer.writerow({**base, **_format_pose_score_fields(res), "status": "ok"})
        fh.flush()

    def write_status_row(self, row_data: Mapping[str, str], status: str) -> None:
        """Append a single status row with blank score/validation columns and flush immediately."""
        fh, writer = self._require_open()
        out_row = {
            **{out_col: str(row_data.get(src_col, "")) for src_col, out_col in self._input_col_map},
            **dict.fromkeys(RESULTS_SCORE_COLUMNS, ""),
            "status": status,
        }
        writer.writerow(out_row)
        fh.flush()

    def write_error(self, row_data: Mapping[str, str], exc: BaseException) -> None:
        """Append a single error row with blank score columns and flush immediately."""
        msg = " ".join(str(exc).splitlines()).strip()
        status = f"error: {type(exc).__name__}: {msg}" if msg else f"error: {type(exc).__name__}"
        self.write_status_row(row_data, status)


def _extract_pose_mol_name(mol: Chem.Mol, fallback_stem: str) -> str:
    """Extract molecule name from ``MOL_NAME``, else ``_Name`` prefix before ``_rank``, else stem."""
    if mol.HasProp("MOL_NAME"):
        val = mol.GetProp("MOL_NAME").strip()
        if val:
            return val
    if mol.HasProp("_Name"):
        title = mol.GetProp("_Name").strip()
        if title:
            if "_rank" in title:
                prefix = title.rsplit("_rank", 1)[0].strip()
                if prefix:
                    return prefix
            return title
    return fallback_stem


def _extract_pose_rank(mol: Chem.Mol) -> tuple[int | None, str]:
    """Extract integer pose rank and raw string from ``POSE_RANK`` or ``_Name`` ``_rank<r>`` suffix."""
    if mol.HasProp("POSE_RANK"):
        raw = mol.GetProp("POSE_RANK").strip()
        if raw:
            try:
                return int(raw), raw
            except ValueError:
                return None, raw
    if mol.HasProp("_Name"):
        match = _RANK_SUFFIX_RE.search(mol.GetProp("_Name").strip())
        if match is not None:
            return int(match.group(1)), match.group(1)
    return None, ""


def _parse_finite_float_prop(mol: Chem.Mol, prop: str) -> tuple[float | None, str]:
    """Parse a finite floating-point SDF tag, returning ``(None, '')`` if missing or non-finite."""
    if not mol.HasProp(prop):
        return None, ""
    raw = mol.GetProp(prop).strip()
    if not raw:
        return None, ""
    try:
        val = float(raw)
    except ValueError:
        return None, ""
    if not math.isfinite(val):
        return None, ""
    return val, raw


def _parse_pb_valid_prop(mol: Chem.Mol) -> bool | None:
    """Parse case-insensitive ``PB_VALID`` (``'true'``/``'false'``); missing/invalid returns ``None``."""
    if not mol.HasProp("PB_VALID"):
        return None
    low = mol.GetProp("PB_VALID").strip().lower()
    if low == "true":
        return True
    if low == "false":
        return False
    return None


def _normalize_rank_key(raw: str | None) -> int | str | None:
    """Normalize a CSV ``pose_rank`` cell into an ``int`` (or string fallback) for lockstep matching."""
    cleaned = _clean_csv_cell(raw)
    if cleaned is None:
        return None
    try:
        return int(cleaned)
    except ValueError:
        try:
            fval = float(cleaned)
        except ValueError:
            return cleaned
        if math.isfinite(fval) and fval.is_integer():
            return int(fval)
        return cleaned


def _validate_optional_finite_float(value: float | None, name: str) -> float | None:
    """
    Validate an optional finite float parameter, rejecting booleans and non-finite values.

    :param value: Candidate numeric cutoff or ``None``.
    :param name: Parameter name included in exception messages.
    :return: Finite ``float``, or ``None`` when ``value`` is ``None``.
    :raises TypeError: If ``value`` is a ``bool`` or non-numeric type.
    :raises ValueError: If ``value`` cannot be parsed as a float or is ``NaN``/``±Inf``.
    """
    if value is None:
        return None
    if isinstance(value, bool):
        raise TypeError(f"{name} must be a finite float or None, got bool")
    val = float(value)
    if not math.isfinite(val):
        raise ValueError(f"{name} must be finite, got {value!r}")
    return val


def _write_csv_rows(
    target: Path | str | IO[str],
    fieldnames: Sequence[str],
    rows: Iterable[Mapping[str, Any]],
) -> None:
    """
    Write a CSV header and dictionary rows to a file path or open text stream.

    :param target: Destination file path (expanding ``~`` and creating parent directories)
        or an open writable text stream.
    :param fieldnames: Ordered CSV column headers.
    :param rows: Iterable of row mappings to emit (extra keys ignored).
    """
    if isinstance(target, (Path, str)):
        out_path = Path(target).expanduser()
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with out_path.open("w", encoding="utf-8", newline="") as fh:
            _write_csv_rows(fh, fieldnames, rows)
        return
    writer = csv.DictWriter(target, fieldnames=list(fieldnames), extrasaction="ignore")
    writer.writeheader()
    writer.writerows(rows)


def _try_import_pandas() -> Any | None:
    """Lazily import ``pandas``, returning ``None`` when unavailable."""
    try:
        import pandas as pd
    except ImportError:
        return None
    return pd


def _pose_filter_detailed(
    sdf_path: Path | str,
    out_sdf: Path | str | None = None,
    *,
    pb_valid: bool | None = None,
    conf_cutoff: float | None = None,
    vina_cutoff: float | None = None,
    top_k: int | None = None,
    in_csv: Path | str | None = None,
    out_csv: Path | str | None = None,
    _build_table: bool = True,
) -> tuple[Any, int, int, int]:
    """Internal implementation of :func:`pose_filter` returning ``(table, kept, total, n_mols)``."""
    if pb_valid is not None and not isinstance(pb_valid, bool):
        raise TypeError(f"pb_valid must be a bool or None, got {type(pb_valid).__name__}")

    conf_cutoff_f = _validate_optional_finite_float(conf_cutoff, "conf_cutoff")
    vina_cutoff_f = _validate_optional_finite_float(vina_cutoff, "vina_cutoff")

    top_k_int: int | None = None
    if top_k is not None:
        if isinstance(top_k, bool) or int(top_k) <= 0:
            raise ValueError(f"top_k must be a positive integer, got {top_k!r}")
        top_k_int = int(top_k)

    src = Path(sdf_path).expanduser()
    if not src.exists():
        raise FileNotFoundError(f"SDF path not found: {src}")
    if src.is_dir():
        out_sdf_resolved = Path(out_sdf).expanduser().resolve() if out_sdf is not None else None
        sdf_files = sorted(
            p
            for p in src.iterdir()
            if p.is_file()
            and p.suffix.lower() == ".sdf"
            and (out_sdf_resolved is None or p.resolve() != out_sdf_resolved)
        )
    elif src.is_file():
        sdf_files = [src]
    else:
        raise FileNotFoundError(f"SDF path is neither a file nor a directory: {src}")

    need_mols = out_sdf is not None
    need_keys = in_csv is not None and (out_csv is not None or _build_table)
    need_records = in_csv is None and _build_table
    need_csv_rows = in_csv is None and out_csv is not None
    need_tag_fields = need_records or need_csv_rows

    in_fieldnames: list[str] = []
    in_rows: list[dict[str, str]] = []
    in_name_col: str | None = None
    in_rank_col: str | None = None
    if in_csv is not None:
        in_csv_path = Path(in_csv).expanduser()
        if not in_csv_path.is_file():
            raise FileNotFoundError(f"Input CSV not found: {in_csv_path}")
        with in_csv_path.open("r", encoding="utf-8-sig", newline="") as fh:
            reader = csv.DictReader(fh)
            in_fieldnames = list(reader.fieldnames or ())
            col_by_lower = _build_col_map(in_fieldnames)
            in_name_col = col_by_lower.get("name") or col_by_lower.get("mol_name")
            in_rank_col = col_by_lower.get("pose_rank")
            if in_name_col is None or in_rank_col is None:
                raise ValueError(
                    f"Input CSV {in_csv_path} must contain 'name' (or 'mol_name') and 'pose_rank' "
                    f"columns for lockstep filtering. Found columns: {in_fieldnames}"
                )
            if need_keys:
                in_rows = [
                    {col: _stringify_cell(row.get(col)) for col in in_fieldnames} for row in reader
                ]

    total_poses = 0
    kept_count = 0
    kept_mols: list[Chem.Mol] = []
    kept_records: list[dict[str, Any]] = []
    kept_csv_rows: list[dict[str, str]] = []
    kept_keys: set[tuple[str, int | str]] = set()
    kept_per_mol: dict[str, int] = {}

    for fpath in sdf_files:
        for mol in Chem.SDMolSupplier(str(fpath), removeHs=False, sanitize=False):
            if mol is None:
                continue
            total_poses += 1

            # Exact logical-AND filter pipeline (parse only tags needed for active predicates)
            if pb_valid is not None and _parse_pb_valid_prop(mol) is not pb_valid:
                continue
            conf_val, conf_raw = (
                _parse_finite_float_prop(mol, "DIFFDOCK_CONFIDENCE")
                if conf_cutoff_f is not None
                else (None, "")
            )
            if conf_cutoff_f is not None and (conf_val is None or conf_val < conf_cutoff_f):
                continue
            vina_aff, vina_aff_raw = (
                _parse_finite_float_prop(mol, "VINA_AFFINITY")
                if vina_cutoff_f is not None
                else (None, "")
            )
            if vina_cutoff_f is not None and (vina_aff is None or vina_aff > vina_cutoff_f):
                continue

            mol_name = _extract_pose_mol_name(mol, fpath.stem)
            if top_k_int is not None and kept_per_mol.get(mol_name, 0) >= top_k_int:
                continue

            kept_per_mol[mol_name] = kept_per_mol.get(mol_name, 0) + 1
            kept_count += 1
            if need_mols:
                kept_mols.append(mol)
            if not (need_keys or need_tag_fields):
                continue

            pose_rank, pose_rank_raw = _extract_pose_rank(mol)
            if need_keys:
                rank_key: int | str = pose_rank if pose_rank is not None else pose_rank_raw
                if rank_key != "":
                    kept_keys.add((mol_name, rank_key))
            if not need_tag_fields:
                continue

            if conf_cutoff_f is None:
                conf_val, conf_raw = _parse_finite_float_prop(mol, "DIFFDOCK_CONFIDENCE")
            if vina_cutoff_f is None:
                vina_aff, vina_aff_raw = _parse_finite_float_prop(mol, "VINA_AFFINITY")
            pb_val = pb_valid if pb_valid is not None else _parse_pb_valid_prop(mol)
            vina_inter, vina_inter_raw = _parse_finite_float_prop(mol, "VINA_INTER")
            vina_intra, vina_intra_raw = _parse_finite_float_prop(mol, "VINA_INTRA")
            pb_failed_str = mol.GetProp("PB_FAILED") if mol.HasProp("PB_FAILED") else ""

            if need_records:
                kept_records.append(
                    {
                        "name": mol_name,
                        "pose_rank": pose_rank,
                        "diffdock_confidence": conf_val,
                        "vina_affinity": vina_aff,
                        "vina_inter": vina_inter,
                        "vina_intra": vina_intra,
                        "pb_valid": pb_val,
                        "pb_failed": pb_failed_str,
                    }
                )
            if need_csv_rows:
                # Preserve verbatim raw SDF tag strings without reformatting.
                kept_csv_rows.append(
                    {
                        "name": mol_name,
                        "pose_rank": str(pose_rank) if pose_rank is not None else pose_rank_raw,
                        "diffdock_confidence": conf_raw,
                        "vina_affinity": vina_aff_raw,
                        "vina_inter": vina_inter_raw,
                        "vina_intra": vina_intra_raw,
                        "pb_valid": ("True" if pb_val else "False") if pb_val is not None else "",
                        "pb_failed": pb_failed_str,
                    }
                )

    if out_sdf is not None:
        out_sdf_path = Path(out_sdf).expanduser()
        out_sdf_path.parent.mkdir(parents=True, exist_ok=True)
        if not kept_mols:
            out_sdf_path.write_bytes(b"")
        else:
            writer = Chem.SDWriter(str(out_sdf_path))
            writer.SetKekulize(False)
            try:
                for mol in kept_mols:
                    writer.write(mol)
            finally:
                writer.close()

    result: Any = None
    if need_keys:
        assert in_name_col is not None and in_rank_col is not None
        filtered_in_rows = [
            row
            for row in in_rows
            if (row_name := row.get(in_name_col, "").strip())
            and (row_rank := _normalize_rank_key(row.get(in_rank_col))) is not None
            and (row_name, row_rank) in kept_keys
        ]
        out_csv_path = Path(out_csv).expanduser() if out_csv is not None else None
        if out_csv_path is not None:
            _write_csv_rows(out_csv_path, in_fieldnames, filtered_in_rows)
        if _build_table:
            if (pd := _try_import_pandas()) is None:
                result = filtered_in_rows
            elif out_csv_path is not None:
                result = pd.read_csv(out_csv_path)
            else:
                buf = io.StringIO()
                _write_csv_rows(buf, in_fieldnames, filtered_in_rows)
                buf.seek(0)
                result = pd.read_csv(buf)
    elif in_csv is None:
        if out_csv is not None:
            _write_csv_rows(out_csv, POSE_FILTER_COLUMNS, kept_csv_rows)
        if _build_table:
            pd = _try_import_pandas()
            result = (
                kept_records
                if pd is None
                else pd.DataFrame(kept_records, columns=list(POSE_FILTER_COLUMNS))
            )

    return result, kept_count, total_poses, len(kept_per_mol)


def pose_filter(
    sdf_path: Path | str,
    out_sdf: Path | str | None = None,
    *,
    pb_valid: bool | None = None,
    conf_cutoff: float | None = None,
    vina_cutoff: float | None = None,
    top_k: int | None = None,
    in_csv: Path | str | None = None,
    out_csv: Path | str | None = None,
) -> Any:
    """
    Filter docked ``.sdf`` poses post-hoc by PoseBusters validity, confidence, Vina affinity, and ``top_k``.

    Reads one ``.sdf`` file or all ``*.sdf`` files in a directory (sorted deterministically) with
    ``removeHs=False, sanitize=False``, preserving exact coordinates, record ``_Name``, original
    ``POSE_RANK``, and all embedded SDF tags verbatim. Filters are applied in logical-AND order:

    1. ``pb_valid``: parses ``PB_VALID`` (``"true"``/``"false"``, case-insensitive); missing/invalid fails.
    2. ``conf_cutoff``: requires finite ``DIFFDOCK_CONFIDENCE >= conf_cutoff``; missing/NaN fails.
    3. ``vina_cutoff``: requires finite ``VINA_AFFINITY <= vina_cutoff``; missing/NaN fails.
    4. ``top_k``: keeps at most the first ``top_k`` surviving poses per ``MOL_NAME`` in SDF order.

    :param sdf_path: Path to a single ``.sdf`` file or a directory containing ``*.sdf`` files.
    :param out_sdf: Optional output ``.sdf`` path for surviving poses. Always overwrites cleanly
        (writes an empty 0-byte file if zero poses survive so stale records are never left behind).
    :param pb_valid: Optional required ``PB_VALID`` boolean (``True`` or ``False``).
    :param conf_cutoff: Optional minimum ``DIFFDOCK_CONFIDENCE`` score (inclusive ``>=``).
    :param vina_cutoff: Optional maximum ``VINA_AFFINITY`` energy in kcal/mol (inclusive ``<=``).
    :param top_k: Optional maximum number of surviving poses retained per ``MOL_NAME`` (must be ``> 0``).
    :param in_csv: Optional input ``results.csv`` filtered in lockstep by surviving
        ``(name, pose_rank)`` pairs while preserving all original CSV columns in order.
    :param out_csv: Optional destination ``.csv`` path for filtered rows (or summary records when
        ``in_csv`` is ``None``).
    :return: ``pandas.DataFrame`` of surviving poses (lazy-imported ``pandas``), falling back to
        ``list[dict[str, Any]]`` when ``pandas`` is not installed.
    :raises FileNotFoundError: If ``sdf_path`` or ``in_csv`` does not exist.
    :raises ValueError: If ``top_k <= 0``, cutoffs are non-finite, or ``in_csv`` lacks required
        ``name``/``pose_rank`` columns.
    :raises TypeError: If ``pb_valid`` is not a ``bool`` or ``None``.
    """
    result, _, _, _ = _pose_filter_detailed(
        sdf_path=sdf_path,
        out_sdf=out_sdf,
        pb_valid=pb_valid,
        conf_cutoff=conf_cutoff,
        vina_cutoff=vina_cutoff,
        top_k=top_k,
        in_csv=in_csv,
        out_csv=out_csv,
        _build_table=True,
    )
    return result


__all__ = [
    "POSE_FILTER_COLUMNS",
    "RESULTS_SCORE_COLUMNS",
    "BatchResultsCSVWriter",
    "ComplexInput",
    "PoseResult",
    "build_uncentered_pose_mols",
    "extract_primary_confidence",
    "load_batch_csv",
    "load_batch_dataframe",
    "pose_filter",
    "validate_complex_name",
    "write_poses_sdf",
]
