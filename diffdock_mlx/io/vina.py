"""Metal-accelerated VinaMetal in-place pose rescoring (Vina, Vinardo, and SMINA presets).

Lazily imports ``vina_metal`` so CLI startup (e.g. ``--help``) stays fast and
zero-overhead when Vina rescoring is disabled via ``--vina_score false``.

Supports all six ``vina-metal>=0.2.0`` scoring function presets: ``"vina"`` (default, alias
``"default"``), ``"vinardo"``, ``"ad4_scoring"``, ``"dkoes_scoring"``, and ``"dkoes_fast"``.

Scoring uses ``VinaMetal.score_pose_batch_gpu(..., use_non_cache=True)`` on the
Apple Silicon Metal GPU with a single 3x3x3 dummy grid (``atom_types=[0]``) to
build the exact 8.0 Å receptor spatial cell list once per complex and score all
poses in parallel with zero trilinear grid bias and zero coordinate movement.
"""

from __future__ import annotations

import tempfile
import warnings
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from rdkit import Chem

from diffdock_mlx.config import VALID_VINA_SCORING_FUNCTIONS
from diffdock_mlx.io.sdf import _build_mol_with_coords, _prepare_pose_template_and_center

_VALID_SCORING_FUNCTIONS: frozenset[str] = frozenset(VALID_VINA_SCORING_FUNCTIONS)
_MAX_BATCH_BOX_EXTENT_A: float = 300.0


@dataclass(frozen=True)
class VinaScore:
    """In-place VinaMetal scoring energy breakdown (kcal/mol)."""

    affinity: float
    inter: float
    intra: float


def _import_vina_metal() -> tuple[Any, Any, Any, Any, Any, Any]:
    """Lazily import ``vina_metal`` + ``meeko`` components, raising a clear install hint."""
    try:
        import meeko
        from vina_metal import VinaMetal
        from vina_metal.dock import initial_pose_vector
        from vina_metal.pdbqt import parse_ligand_pdbqt
        from vina_metal.prep import prep_receptor
        from vina_metal.scoring import conf_independent
    except ImportError as exc:
        raise RuntimeError(
            "vina-metal is required for Vina rescoring. Install with: pip install vina-metal"
        ) from exc
    return VinaMetal, initial_pose_vector, parse_ligand_pdbqt, prep_receptor, conf_independent, meeko


def _clean_receptor_pdb(
    pdb_path: Path,
    tmp_dir: Path,
    *,
    default_his_to_hie: bool = False,
) -> Path:
    """
    Write a cleaned receptor ``.pdb`` for Meeko/VinaMetal preparation when needed.

    Retains only the first ``MODEL``, strips ``ANISOU`` records, keeps the first
    alternate location encountered per ``(chainID + resSeq + iCode, atomName)``
    atom key (clearing its altloc column to ``" "``), optionally renames ``HIS``
    to ``HIE``, and ensures every emitted record terminates with a newline before
    appending an ``END`` record.

    ``HETATM`` records are intentionally stripped during ``.pdb`` cleanup so raw
    crystallographic waters, co-crystallized ligands, and unparameterized
    cofactors do not cause Meeko receptor-preparation errors or spurious Vina
    clashes. Pass a pre-prepared ``.pdbqt`` file if non-polymer cofactors or
    metals should be scored by VinaMetal.

    :param pdb_path: Input receptor structure path (returned unchanged unless ``.pdb``
        and cleanup or rewriting is required).
    :param tmp_dir: Temporary directory where the cleaned ``.pdb`` is written.
    :param default_his_to_hie: If ``True``, rename ``HIS`` residues to ``HIE`` for
        Meeko pH 7.4 fallback when unhydrogenated PDBs tie ``HIE``/``HID``.
    :return: Path to the cleaned temporary ``.pdb``, or ``pdb_path`` unchanged if no
        rewrite is needed.
    """
    if pdb_path.suffix.lower() != ".pdb":
        return pdb_path

    lines = pdb_path.read_text(encoding="utf-8", errors="replace").splitlines(keepends=True)
    needs_rewrite = default_his_to_hie or any(
        ln.startswith(("HETATM", "ANISOU", "MODEL"))
        or (ln.startswith("ATOM  ") and len(ln) > 16 and ln[16] != " ")
        for ln in lines
    )
    if not needs_rewrite:
        return pdb_path

    kept: list[str] = []
    seen_model = False
    seen_atoms: set[tuple[str, str]] = set()
    for ln in lines:
        if ln.startswith("MODEL"):
            if seen_model:
                break
            seen_model = True
            continue
        if ln.startswith("ENDMDL"):
            if seen_model:
                break
            continue
        if ln.startswith("ATOM  "):
            alt = ln[16] if len(ln) > 16 else " "
            atom_key = (ln[21:27], ln[12:16])
            if alt != " ":
                if atom_key in seen_atoms:
                    continue
                seen_atoms.add(atom_key)
                out_ln = ln[:16] + " " + ln[17:]
            else:
                seen_atoms.add(atom_key)
                out_ln = ln
            if default_his_to_hie and out_ln[17:20] == "HIS":
                out_ln = out_ln[:17] + "HIE" + out_ln[20:]
            if not out_ln.endswith("\n"):
                out_ln += "\n"
            kept.append(out_ln)
        elif ln.startswith(("TER", "END")):
            kept.append(ln if ln.endswith("\n") else ln + "\n")
    if not any(ln.startswith("END") for ln in kept):
        kept.append("END\n")

    suffix = "_hie.pdb" if default_his_to_hie else "_polymer.pdb"
    clean_path = tmp_dir / f"{pdb_path.stem}{suffix}"
    clean_path.write_text("".join(kept), encoding="utf-8")
    return clean_path


def _prepare_receptor_pdbqt(
    protein_pdb: Path,
    tmp_dir: Path,
    prep_receptor_fn: Any,
) -> Path:
    """Prepare receptor ``.pdb``/``.pqr`` -> ``.pdbqt`` once (or pass through ``.pdbqt``)."""
    if protein_pdb.suffix.lower() == ".pdbqt":
        return protein_pdb

    out_pdbqt = tmp_dir / f"{protein_pdb.stem}.pdbqt"
    clean_pdb = _clean_receptor_pdb(protein_pdb, tmp_dir, default_his_to_hie=False)
    try:
        prep_receptor_fn(clean_pdb, out_pdbqt, allow_bad_res=True)
    except RuntimeError:
        # Raw unhydrogenated RCSB PDBs tie HIE/HID in Meeko; retry with standard pH 7.4 HIE.
        if protein_pdb.suffix.lower() != ".pdb":
            raise
        clean_hie = _clean_receptor_pdb(protein_pdb, tmp_dir, default_his_to_hie=True)
        prep_receptor_fn(clean_hie, out_pdbqt, allow_bad_res=True)
    return out_pdbqt


def _prep_pose_ligand_pdbqt_str(
    template_mol: Chem.Mol,
    coords: np.ndarray,
    pose_name: str,
    *,
    meeko_mod: Any | None = None,
) -> str:
    """
    Build an in-memory Meeko ligand PDBQT string strictly at ``coords`` (zero disk I/O).

    :param template_mol: Template RDKit molecule (deep-copied; never mutated in place).
    :param coords: Uncentered 3D pose coordinates of shape ``(N_atoms, 3)``.
    :param pose_name: Pose identifier included in validation and preparation errors.
    :param meeko_mod: Optional pre-imported ``meeko`` module (lazily imported when ``None``).
    :return: Prepared ligand PDBQT string.
    :raises ValueError: If ``coords`` shape mismatches ``template_mol`` or contains non-finite values.
    :raises RuntimeError: If ``meeko`` is not installed or PDBQT conversion fails.
    """
    mol_pose = _build_mol_with_coords(template_mol, coords, target_label=f"pose {pose_name!r}")
    if any(atom.GetTotalNumHs(includeNeighbors=False) > 0 for atom in mol_pose.GetAtoms()):
        mol_pose = Chem.AddHs(mol_pose, addCoords=True)

    if meeko_mod is None:
        try:
            import meeko as meeko_mod
        except ImportError as exc:
            raise RuntimeError(
                "meeko is required for ligand PDBQT preparation. Install with: pip install meeko"
            ) from exc

    mol_setups = meeko_mod.MoleculePreparation(rigid_macrocycles=True).prepare(mol_pose)
    if not mol_setups:
        raise RuntimeError(f"Meeko produced no setups for {pose_name!r}")
    pdbqt_str, is_ok, err_msg = meeko_mod.PDBQTWriterLegacy.write_string(mol_setups[0])
    if not is_ok:
        raise RuntimeError(f"Meeko PDBQT conversion failed for {pose_name!r}: {err_msg}")
    return str(pdbqt_str)


def _prep_pose_ligand_model(
    template_mol: Chem.Mol,
    coords: np.ndarray,
    pose_name: str,
    *,
    meeko_mod: Any,
    parse_ligand_pdbqt_fn: Any,
) -> Any:
    """
    Build an in-memory ``vina_metal`` ``LigandModel`` strictly at ``coords`` (zero disk I/O).

    :param template_mol: Template RDKit molecule (deep-copied; never mutated in place).
    :param coords: Uncentered 3D pose coordinates of shape ``(N_atoms, 3)``.
    :param pose_name: Pose identifier forwarded to ``parse_ligand_pdbqt_fn`` and errors.
    :param meeko_mod: Pre-imported ``meeko`` module.
    :param parse_ligand_pdbqt_fn: ``vina_metal.pdbqt.parse_ligand_pdbqt`` callable.
    :return: Parsed ``vina_metal`` ``LigandModel``.
    :raises ValueError: If ``coords`` shape mismatches ``template_mol`` or contains non-finite values.
    :raises RuntimeError: If Meeko PDBQT preparation fails.
    """
    pdbqt_str = _prep_pose_ligand_pdbqt_str(template_mol, coords, pose_name, meeko_mod=meeko_mod)
    return parse_ligand_pdbqt_fn(pdbqt_str, is_string=True, name=pose_name)


def _ligand_active_coords(lig: Any, *, use_smina: bool) -> np.ndarray:
    """Return coordinates of ligand atoms active under the selected scoring taxonomy."""
    if use_smina and hasattr(lig, "smina_types"):
        mask = lig.smina_types >= 0
        if np.any(mask):
            return lig.orig_coords[mask]
    return lig.orig_coords[lig.heavy_mask]


def _score_batch_metal_non_cache(
    vm: Any,
    lig_models: list[Any],
    *,
    initial_pose_vector_fn: Any,
    conf_independent_fn: Any,
) -> list[VinaScore]:
    """Score prepared ``LigandModel``s in place on Metal GPU with exact non-cache evaluation."""
    use_smina = str(getattr(vm._table, "taxonomy", "xs19")).strip().lower() == "smina"
    all_active = np.concatenate(
        [_ligand_active_coords(lig, use_smina=use_smina) for lig in lig_models],
        axis=0,
    )
    all_min = all_active.min(axis=0)
    all_max = all_active.max(axis=0)
    all_center = 0.5 * (all_min + all_max)
    all_box = np.maximum(all_max - all_min + 4.0, 4.0)
    coarse_spacing = float(max(float(np.max(all_box)) / 2.0, 1.0))

    # Build the 8.0 Å GPU spatial cell list covering all poses using a 3x3x3 dummy grid (108 B).
    vm.compute_vina_maps(
        center=all_center.tolist(),
        box_size=all_box.tolist(),
        spacing=coarse_spacing,
        atom_types=[0],
    )
    max_tors = max((int(lig.num_torsions) for lig in lig_models), default=0)
    pose_stride = 7 + max_tors
    pose_vecs = np.stack(
        [initial_pose_vector_fn(lig, pose_stride) for lig in lig_models],
        axis=0,
    )
    lids = np.arange(len(lig_models), dtype=np.int32)
    energies, _, _ = vm.score_pose_batch_gpu(
        lig_models,
        lids,
        pose_vecs,
        v_curl=1e30,
        use_non_cache=True,
    )
    eval_affinity_fn = getattr(vm._table, "eval_affinity", None)
    rot_weight = float(vm._table.rot_weight)
    out: list[VinaScore] = []
    for idx, lig in enumerate(lig_models):
        e_inter = float(energies[idx, 0])
        e_intra = float(energies[idx, 1])
        if eval_affinity_fn is not None:
            aff = float(eval_affinity_fn(e_inter, lig))
        else:
            aff = float(conf_independent_fn(e_inter, lig.num_movable_torsions, rot_weight))
        out.append(VinaScore(affinity=aff, inter=e_inter, intra=e_intra))
    return out


def score_poses_vinametal(
    protein_pdb: Path | str,
    rdkit_mol: Chem.Mol,
    poses: Sequence[Any],
    original_center: Any,
    *,
    sf_name: str = "vina",
    remove_hs: bool = True,
) -> list[VinaScore | None]:
    """
    Score DiffDock poses strictly in place on Metal GPU using ``vina-metal``.

    :param protein_pdb: Path to the receptor ``.pdb`` (or ``.pqr``/``.pdbqt``) structure.
    :param rdkit_mol: Template RDKit molecule (deep-copied; never mutated in place).
    :param poses: Sequence of ``N`` origin-centered pose arrays of shape ``(N_atoms, 3)``.
    :param original_center: Receptor centering offset ``(3,)`` or ``(1, 3)`` added back to poses.
    :param sf_name: Scoring function preset name (default ``"vina"``). Supports all six
        ``vina-metal>=0.2.0`` presets: ``"vina"`` (alias ``"default"``), ``"vinardo"``,
        ``"ad4_scoring"``, ``"dkoes_scoring"``, and ``"dkoes_fast"``.
    :param remove_hs: Strip hydrogens from ``rdkit_mol`` before setting pose coords (default ``True``).
    :return: List of length ``len(poses)`` containing ``VinaScore`` or ``None`` if receptor,
        per-pose preparation, or Metal GPU scoring failed (warnings emitted instead of aborting).
    :raises ValueError: If ``sf_name`` is not a supported ``vina-metal`` scoring function preset.
    :raises RuntimeError: If ``vina-metal`` or ``meeko`` is not installed.
    """
    sf = str(sf_name).strip().lower()
    if sf not in _VALID_SCORING_FUNCTIONS:
        raise ValueError(
            f"Unsupported Vina scoring function {sf_name!r}; expected one of "
            f"{VALID_VINA_SCORING_FUNCTIONS}."
        )

    n_poses = len(poses)
    if n_poses == 0:
        return []

    (
        vina_metal_cls,
        initial_pose_vector_fn,
        parse_ligand_pdbqt_fn,
        prep_receptor_fn,
        conf_independent_fn,
        meeko_mod,
    ) = _import_vina_metal()

    rec_path = Path(protein_pdb).expanduser()
    template_mol, center = _prepare_pose_template_and_center(
        rdkit_mol, original_center, remove_hs=remove_hs
    )

    results: list[VinaScore | None] = [None] * n_poses
    with tempfile.TemporaryDirectory(prefix="diffdock_mlx_vina_") as tmp_dir:
        try:
            rec_pdbqt = _prepare_receptor_pdbqt(rec_path, Path(tmp_dir), prep_receptor_fn)
            vm = vina_metal_cls(sf_name=sf)
            vm.set_receptor(rec_pdbqt)
        except Exception as exc:  # noqa: BLE001
            warnings.warn(
                f"VinaMetal receptor preparation failed for {rec_path}: {exc}. "
                "Skipping Vina rescoring for this complex.",
                RuntimeWarning,
                stacklevel=2,
            )
            return results

        valid_indices: list[int] = []
        valid_ligs: list[Any] = []
        for idx, pose in enumerate(poses):
            try:
                uncentered = np.asarray(pose, dtype=np.float64) + center
                lig_model = _prep_pose_ligand_model(
                    template_mol,
                    uncentered,
                    f"pose_{idx}",
                    meeko_mod=meeko_mod,
                    parse_ligand_pdbqt_fn=parse_ligand_pdbqt_fn,
                )
            except Exception as exc:  # noqa: BLE001
                warnings.warn(
                    f"VinaMetal ligand preparation failed for pose {idx}: {exc}.",
                    RuntimeWarning,
                    stacklevel=2,
                )
                continue
            valid_indices.append(idx)
            valid_ligs.append(lig_model)

        if not valid_ligs:
            return results

        try:
            use_smina = str(getattr(vm._table, "taxonomy", "xs19")).strip().lower() == "smina"
            all_active = np.concatenate(
                [_ligand_active_coords(lig, use_smina=use_smina) for lig in valid_ligs],
                axis=0,
            )
            has_active = all_active.shape[0] > 0
            max_extent = (
                float(np.max(all_active.max(axis=0) - all_active.min(axis=0) + 4.0))
                if has_active
                else 0.0
            )
        except Exception as exc:  # noqa: BLE001
            warnings.warn(
                f"VinaMetal GPU scoring failed for {rec_path}: {exc}. "
                "Skipping Vina rescoring for this complex.",
                RuntimeWarning,
                stacklevel=2,
            )
            return results

        if not has_active:
            warnings.warn(
                f"VinaMetal found no active ligand atoms for {rec_path}; "
                "skipping Vina rescoring for this complex.",
                RuntimeWarning,
                stacklevel=2,
            )
            return results

        if max_extent <= _MAX_BATCH_BOX_EXTENT_A:
            try:
                scored = _score_batch_metal_non_cache(
                    vm,
                    valid_ligs,
                    initial_pose_vector_fn=initial_pose_vector_fn,
                    conf_independent_fn=conf_independent_fn,
                )
            except Exception as exc:  # noqa: BLE001
                warnings.warn(
                    f"VinaMetal GPU scoring failed for {rec_path}: {exc}. "
                    "Skipping Vina rescoring for this complex.",
                    RuntimeWarning,
                    stacklevel=2,
                )
                return results
            for idx, score in zip(valid_indices, scored, strict=True):
                results[idx] = score
        else:
            # Wildly scattered outlier poses: score per pose with tight 3x3x3 cell lists to cap memory.
            for idx, lig in zip(valid_indices, valid_ligs, strict=True):
                try:
                    score = _score_batch_metal_non_cache(
                        vm,
                        [lig],
                        initial_pose_vector_fn=initial_pose_vector_fn,
                        conf_independent_fn=conf_independent_fn,
                    )[0]
                except Exception as exc:  # noqa: BLE001
                    warnings.warn(
                        f"VinaMetal GPU scoring failed for pose {idx}: {exc}.",
                        RuntimeWarning,
                        stacklevel=2,
                    )
                    continue
                results[idx] = score

    return results


__all__ = [
    "VinaScore",
    "score_poses_vinametal",
]
