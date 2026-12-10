"""PoseBusters physical and chemical pose plausibility checks for DiffDock-MLX.

Lazily imports ``posebusters`` and ``pandas`` so CLI startup (e.g. ``diffdock-mlx --help``)
and runs with ``--posebusters false`` incur zero import overhead.

Supports ``"dock"`` (full 22-check blind-docking suite including the 50-conformer UFF
internal energy ratio check, cached per molecule by InChI), ``"dock_fast"`` (21 checks,
omits internal energy), ``"redock"`` (28 checks including crystal-ligand identity and
``RMSD <= 2 A`` against a 3D reference ligand file), and ``"redock_fast"`` (27 checks,
omits internal energy), reusing a single parsed RDKit receptor ``Mol`` across poses and
batch ligands.
"""

from __future__ import annotations

import logging
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

try:
    from diffdock_mlx.config import VALID_PB_MODES
except ImportError:  # pragma: no cover - fallback before config.py exports VALID_PB_MODES
    VALID_PB_MODES: tuple[str, ...] = ("dock", "dock_fast", "redock", "redock_fast")

_VALID_PB_MODES: frozenset[str] = frozenset(VALID_PB_MODES)
_REDOCK_PB_MODES: frozenset[str] = frozenset({"redock", "redock_fast"})
logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class PoseBustersResult:
    """
    PoseBusters physical and chemical validity summary for one docked pose.

    :ivar pb_valid: ``True`` if every active PoseBusters check passed, else ``False``.
    :ivar pb_failed: Empty string when valid, else semicolon-separated failed check names.
    """

    pb_valid: bool
    pb_failed: str


def _import_posebusters() -> tuple[Any, Any]:
    """Lazily import ``PoseBusters`` and ``pandas``, raising a clear install hint if absent."""
    try:
        import pandas as pd
        from posebusters import PoseBusters
    except ImportError as exc:
        raise RuntimeError(
            "posebusters is required for PoseBusters pose validation. "
            "Install with: pip install 'posebusters>=0.6'"
        ) from exc
    return PoseBusters, pd


def load_receptor_mol(protein_pdb: Path | str) -> Any:
    """
    Parse a receptor structure file into an RDKit ``Chem.Mol`` for PoseBusters reuse.

    For ``.pdb`` files, matches ``posebusters``'s bundled ``dock.yml`` receptor loader
    verbatim (``sanitize=False``, ``removeHs=False``, ``proximityBonding=False``) so
    in-memory evaluation produces identical results to file-path evaluation while avoiding
    expensive distance-based bonding and valence sanitization failures on raw PDB files.

    :param protein_pdb: Path to the receptor ``.pdb`` (or ``.sdf``/``.mol2``/``.mol``) file.
    :return: Parsed RDKit ``Chem.Mol`` with ``_Path`` property populated.
    :raises FileNotFoundError: If ``protein_pdb`` does not exist.
    :raises ValueError: If RDKit fails to parse the receptor structure.
    """
    from rdkit import Chem

    rec_path = Path(protein_pdb)
    if not rec_path.is_file():
        raise FileNotFoundError(f"Receptor file does not exist: {rec_path}")

    suffix = rec_path.suffix.lower()
    if suffix == ".pdb":
        mol = Chem.MolFromPDBFile(
            str(rec_path),
            sanitize=False,
            removeHs=False,
            proximityBonding=False,
        )
    elif suffix == ".mol2":
        mol = Chem.MolFromMol2File(str(rec_path), sanitize=False, removeHs=False)
    elif suffix == ".sdf":
        suppl = Chem.SDMolSupplier(str(rec_path), sanitize=False, removeHs=False)
        mol = suppl[0] if len(suppl) > 0 else None
    elif suffix == ".mol":
        mol = Chem.MolFromMolFile(str(rec_path), sanitize=False, removeHs=False)
    else:
        raise ValueError(
            f"Unsupported receptor file format {rec_path.suffix!r} for PoseBusters: {rec_path}"
        )

    if mol is None:
        raise ValueError(f"RDKit failed to load receptor for PoseBusters: {rec_path}")

    mol.SetProp("_Path", str(rec_path))
    return mol


def _extract_pb_result(row: Any, pd_mod: Any) -> PoseBustersResult:
    """Convert one PoseBusters ``full_report=False`` result row into ``PoseBustersResult``."""
    failed: list[str] = []
    for col, val in row.items():
        if bool(pd_mod.isna(val)) or not bool(val):
            failed.append(str(col))
    return PoseBustersResult(pb_valid=(len(failed) == 0), pb_failed=";".join(failed))


def _resolve_true_ligand(true_ligand: Path | str | Any) -> Any:
    """Resolve ``true_ligand`` for PoseBusters ``redock`` / ``redock_fast`` modes.

    Passes ``.sdf`` / ``.mol`` / ``.mol2`` / ``.pdb`` paths directly to ``PoseBusters`` so
    its bundled ``redock.yml`` loader (``load_all=True, sanitize=False, add_hs=False``) runs
    verbatim, converts ``.pdbqt`` files to an RDKit ``Mol`` via ``read_molecule``, and copies
    in-memory RDKit ``Mol`` instances without mutating the caller's object.

    :param true_ligand: Reference 3D ligand path or RDKit ``Chem.Mol``.
    :return: Resolved ``Path`` or copied RDKit ``Chem.Mol`` suitable for ``mol_true``.
    :raises FileNotFoundError: If a path-like ``true_ligand`` does not exist on disk.
    :raises ValueError: If a ``.pdbqt`` file fails to load via RDKit.
    """
    from rdkit import Chem

    if isinstance(true_ligand, (str, Path)):
        ref_path = Path(true_ligand)
        if not ref_path.is_file():
            raise FileNotFoundError(
                f"Reference ligand file for PoseBusters redock mode does not exist: {ref_path}"
            )
        if ref_path.suffix.lower() == ".pdbqt":
            from diffdock_mlx.featurization.ligand import read_molecule

            mol = read_molecule(ref_path, sanitize=False, remove_hs=False)
            mol.SetProp("_Path", str(ref_path))
            return mol
        return ref_path
    if isinstance(true_ligand, Chem.Mol):
        return Chem.Mol(true_ligand)
    return true_ligand


def evaluate_poses_posebusters(
    pose_mols: Sequence[Any],
    protein_pdb: Path | str,
    *,
    mode: str = "dock",
    receptor_mol: Any | None = None,
    true_ligand: Path | str | Any | None = None,
) -> list[PoseBustersResult]:
    """
    Evaluate docked ligand poses against a receptor using PoseBusters.

    Executes in-process (``max_workers=0``) so PoseBusters' InChI-keyed internal-energy
    conformer cache is shared across all poses of the same molecule and in-memory RDKit
    ``Mol`` objects incur zero serialization or disk I/O overhead. Caller-supplied
    ``pose_mols`` are never mutated.

    :param pose_mols: Sequence of RDKit ``Chem.Mol`` objects, each carrying one 3D pose conformer
        in the uncentered receptor coordinate frame.
    :param protein_pdb: Path to the receptor ``.pdb`` structure (used when ``receptor_mol`` is
        omitted).
    :param mode: PoseBusters configuration preset: ``"dock"`` (default, 22 checks),
        ``"dock_fast"`` (21 checks, omits internal energy), ``"redock"`` (28 checks including
        identity and ``RMSD <= 2 A`` against ``true_ligand``), or ``"redock_fast"`` (27 checks,
        omits internal energy).
    :param receptor_mol: Optional pre-parsed receptor RDKit ``Chem.Mol`` from
        :func:`load_receptor_mol` for reuse across batch ligands.
    :param true_ligand: Reference 3D ligand file path (``.sdf``/``.mol2``/``.pdb``/``.pdbqt``)
        or RDKit ``Chem.Mol``; required when ``mode`` is ``"redock"`` or ``"redock_fast"``.
    :return: List of :class:`PoseBustersResult` aligned 1-to-1 with ``pose_mols``.
    :raises ValueError: If ``mode`` is not in ``VALID_PB_MODES``, or if ``mode`` is
        ``"redock"``/``"redock_fast"`` and ``true_ligand`` is ``None``.
    :raises FileNotFoundError: If ``true_ligand`` is a path that does not exist on disk.
    :raises RuntimeError: If ``posebusters`` or ``pandas`` is not installed.
    """
    eff_mode = str(mode).strip().lower()
    if eff_mode not in _VALID_PB_MODES:
        raise ValueError(
            f"Unsupported PoseBusters mode {mode!r}; expected one of {VALID_PB_MODES}."
        )
    needs_true = eff_mode in _REDOCK_PB_MODES
    if needs_true and true_ligand is None:
        raise ValueError(
            f"PoseBusters mode {eff_mode!r} requires a 3D reference ligand file "
            "(.sdf, .mol2, .pdb, or .pdbqt) via true_ligand. "
            "Use pb_mode='dock' or pb_mode='dock_fast' for SMILES inputs."
        )

    n_poses = len(pose_mols)
    if n_poses == 0:
        return []

    from rdkit import Chem

    posebusters_cls, pd_mod = _import_posebusters()
    rec_mol = receptor_mol if receptor_mol is not None else load_receptor_mol(protein_pdb)
    mol_true = _resolve_true_ligand(true_ligand) if needs_true else None

    results: list[PoseBustersResult] = [
        PoseBustersResult(pb_valid=False, pb_failed="mol_pred_loaded")
    ] * n_poses

    valid_indices: list[int] = []
    valid_copies: list[Any] = []
    for idx, mol in enumerate(pose_mols):
        if mol is None or mol.GetNumConformers() == 0:
            continue
        # Copy each Mol so PoseBusters never mutates caller objects and every pose gets a
        # unique object identity in PoseBusters' result index.
        valid_copies.append(Chem.Mol(mol))
        valid_indices.append(idx)

    if not valid_copies:
        return results

    pb = posebusters_cls(config=eff_mode, max_workers=0)
    try:
        df = pb.bust(
            mol_pred=valid_copies,
            mol_true=mol_true,
            mol_cond=rec_mol,
            full_report=False,
        )
        if len(df) != len(valid_copies):
            raise RuntimeError(
                f"PoseBusters returned {len(df)} rows for {len(valid_copies)} poses"
            )
        for out_idx, row_pos in zip(valid_indices, range(len(valid_copies)), strict=True):
            results[out_idx] = _extract_pb_result(df.iloc[row_pos], pd_mod)
    except Exception as exc:  # noqa: BLE001
        logger.warning(
            "Batched PoseBusters (%s) failed (%s); falling back to per-pose evaluation.",
            eff_mode,
            exc,
        )
        for out_idx, mol_copy in zip(valid_indices, valid_copies, strict=True):
            try:
                single_df = pb.bust(
                    mol_pred=[mol_copy],
                    mol_true=mol_true,
                    mol_cond=rec_mol,
                    full_report=False,
                )
                if len(single_df) == 1:
                    results[out_idx] = _extract_pb_result(single_df.iloc[0], pd_mod)
                else:
                    results[out_idx] = PoseBustersResult(
                        pb_valid=False, pb_failed="posebusters_error"
                    )
            except Exception as pose_exc:  # noqa: BLE001
                logger.warning(
                    "PoseBusters (%s) failed on pose %d: %s",
                    eff_mode,
                    out_idx,
                    pose_exc,
                )
                results[out_idx] = PoseBustersResult(
                    pb_valid=False, pb_failed="posebusters_error"
                )

    return results


__all__ = [
    "VALID_PB_MODES",
    "PoseBustersResult",
    "evaluate_poses_posebusters",
    "load_receptor_mol",
]
