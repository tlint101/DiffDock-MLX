"""
End-to-end DiffDock-MLX inference API and ``diffdock-mlx`` CLI entry point.
"""

from __future__ import annotations

import argparse
import logging
import math
import sys
from collections.abc import Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import TYPE_CHECKING, Any

from diffdock_mlx.config import (
    POCKET_DEFAULT_INFERENCE_ARGS,
    VALID_DOCKING_TYPES,
    VALID_PB_FILTERS,
    VALID_PB_MODES,
    VALID_VINA_SCORING_FUNCTIONS,
    InferenceConfig,
    ModelConfig,
    _parse_pocket_center,
    load_inference_config,
)

if TYPE_CHECKING:
    from diffdock_mlx.io.sdf import PoseResult

logger = logging.getLogger(__name__)

_LIGAND_FILE_SUFFIXES: frozenset[str] = frozenset({".sdf", ".mol2", ".pdb", ".pdbqt"})
_REDOCK_PB_MODES: frozenset[str] = frozenset({"redock", "redock_fast"})


def _resolve_redock_ligand_file(ligand_input: str | Path) -> Path:
    """Resolve ``ligand_input`` to an existing 3D reference ligand file for ``redock`` modes.

    Safely catches ``OSError`` (e.g. ``ENAMETOOLONG`` on >255-character SMILES strings) so
    non-file SMILES inputs always fail fast with a clear :class:`ValueError`.
    """
    if isinstance(ligand_input, Path):
        candidate: Path | None = ligand_input
    else:
        raw = str(ligand_input).strip()
        candidate = Path(raw) if raw else None
    if candidate is not None:
        try:
            if candidate.is_file():
                return candidate
        except OSError:
            pass
    raise ValueError(
        "PoseBusters pb_mode='redock'/'redock_fast' requires a 3D co-crystal ligand file "
        "(.sdf, .mol2, .pdb, or .pdbqt) as ligand input, not a SMILES string. "
        "Use pb_mode='dock' or pb_mode='dock_fast' for SMILES inputs."
    )


@dataclass(frozen=True)
class _PreparedReceptor:
    """Cached receptor structures reused across batch ligands sharing one PDB/pocket."""

    receptor: Any
    full_rec_x: Any
    rec_graph: Any
    conf_rec_graph: Any
    rec_emb_cache: Any
    receptor_mol: Any | None = None


@dataclass(frozen=True)
class _FullReceptorData:
    """Cached full-length uncentered receptor, full-chain ESM-2, and optional PoseBusters Mol."""

    receptor: Any
    esm_embeddings: Any
    receptor_mol: Any | None = None


def _resolve_pocket_spec(
    eff_cfg: InferenceConfig,
    *,
    ref_ligand: Path | str | None = None,
    pocket_center: Sequence[float] | str | None = None,
) -> tuple[str | None, tuple[float, float, float] | None]:
    """
    Resolve effective ``(ref_ligand, pocket_center)`` with per-row/per-call precedence.

    When either ``ref_ligand`` or ``pocket_center`` is explicitly provided for a row or call,
    that specification overrides any shared pocket fields on ``eff_cfg`` rather than mixing a
    per-row ``ref_ligand`` with a shared ``pocket_center`` (or vice versa).

    :param eff_cfg: Resolved :class:`InferenceConfig`.
    :param ref_ligand: Optional per-row or per-call reference ligand file path.
    :param pocket_center: Optional per-row or per-call explicit 3D pocket center.
    :return: Tuple ``(eff_ref_ligand, eff_pocket_center)``.
    """
    if ref_ligand is not None or pocket_center is not None:
        raw_ref = str(ref_ligand).strip() if ref_ligand is not None else ""
        eff_ref = raw_ref if raw_ref else None
        eff_center = _parse_pocket_center(pocket_center) if pocket_center is not None else None
        return eff_ref, eff_center
    return eff_cfg.ref_ligand, eff_cfg.pocket_center


def _validate_pocket_spec(
    eff_ref: str | None,
    eff_center: tuple[float, float, float] | None,
    *,
    context: str | None = None,
) -> None:
    """
    Fail fast when pocket docking lacks both ``ref_ligand`` and ``pocket_center``.

    :param eff_ref: Resolved reference ligand file path, or ``None``.
    :param eff_center: Resolved explicit ``(x, y, z)`` pocket center, or ``None``.
    :param context: Optional molecule/complex label for error formatting.
    :raises ValueError: If both ``eff_ref`` and ``eff_center`` are ``None``.
    """
    if eff_ref is None and eff_center is None:
        prefix = f"for {context!r}: " if context else ""
        raise ValueError(
            f"Pocket docking (type='pocket') requires either ref_ligand (--ref_ligand) "
            f"or pocket_center (--pocket_center X,Y,Z) {prefix}"
            "supply a 3D reference ligand file (.sdf/.mol2/.pdb/.pdbqt) or explicit X,Y,Z center."
        )


def _build_static_rec_graphs(
    receptor: Any,
    *,
    score_cfg: ModelConfig,
    conf_cfg: ModelConfig | None,
) -> tuple[Any, Any]:
    """Build static intra-receptor graphs for score and optional confidence models."""
    from diffdock_mlx.featurization.graph import build_receptor_graph

    score_all_atoms = bool(score_cfg.all_atoms)
    atom_radius = (
        score_cfg.atom_radius
        if score_all_atoms
        else (conf_cfg.atom_radius if conf_cfg is not None else score_cfg.atom_radius)
    )
    atom_max_neighbors = (
        score_cfg.atom_max_neighbors
        if score_all_atoms
        else (
            conf_cfg.atom_max_neighbors
            if conf_cfg is not None
            else score_cfg.atom_max_neighbors
        )
    )
    rec_graph = build_receptor_graph(
        receptor,
        receptor_radius=score_cfg.receptor_radius,
        c_alpha_max_neighbors=score_cfg.c_alpha_max_neighbors,
        atom_radius=atom_radius,
        atom_max_neighbors=atom_max_neighbors,
        knn_only_graph=score_cfg.knn_only_graph,
    )
    if conf_cfg is not None and (
        conf_cfg.receptor_radius != score_cfg.receptor_radius
        or conf_cfg.c_alpha_max_neighbors != score_cfg.c_alpha_max_neighbors
        or conf_cfg.knn_only_graph != score_cfg.knn_only_graph
        or (score_all_atoms and conf_cfg.atom_max_neighbors != score_cfg.atom_max_neighbors)
    ):
        conf_rec_graph = build_receptor_graph(
            receptor,
            receptor_radius=conf_cfg.receptor_radius,
            c_alpha_max_neighbors=conf_cfg.c_alpha_max_neighbors,
            atom_radius=conf_cfg.atom_radius,
            atom_max_neighbors=conf_cfg.atom_max_neighbors,
            knn_only_graph=conf_cfg.knn_only_graph,
        )
    else:
        conf_rec_graph = rec_graph
    return rec_graph, conf_rec_graph


def _get_or_load_full_pocket_receptor(
    protein_pdb: Path | str,
    *,
    eff_cfg: InferenceConfig,
    receptor_cache: dict[Any, Any] | None = None,
) -> _FullReceptorData:
    """Parse full uncentered PDB, compute/load full-chain ESM-2, and load PoseBusters Mol once."""
    from diffdock_mlx.esm2.cache import compute_or_load_esm2_embeddings
    from diffdock_mlx.featurization.protein import parse_receptor_pdb
    from diffdock_mlx.nn.weights import resolve_esm2_model_dir

    resolved_pdb = Path(protein_pdb).expanduser().resolve()
    full_key = (
        "__full_pocket__",
        resolved_pdb,
        bool(eff_cfg.include_hetatm),
        bool(eff_cfg.posebusters),
    )
    if receptor_cache is not None:
        cached_full = receptor_cache.get(full_key)
        if isinstance(cached_full, _FullReceptorData):
            return cached_full

    full_rec = parse_receptor_pdb(
        protein_pdb,
        all_atoms=True,
        center=False,
        include_hetatm=eff_cfg.include_hetatm,
    )
    full_esm = compute_or_load_esm2_embeddings(
        chains=full_rec.chain_sequences,
        cache_dir=eff_cfg.esm2_cache_dir,
        model_dir=resolve_esm2_model_dir(eff_cfg),
    )
    receptor_mol: Any | None = None
    if eff_cfg.posebusters:
        from diffdock_mlx.io.posebusters import load_receptor_mol

        receptor_mol = load_receptor_mol(protein_pdb)

    entry = _FullReceptorData(
        receptor=full_rec,
        esm_embeddings=full_esm,
        receptor_mol=receptor_mol,
    )
    if receptor_cache is not None:
        receptor_cache[full_key] = entry
    return entry


def _prepare_receptor_context(
    protein_pdb: Path | str,
    *,
    eff_cfg: InferenceConfig,
    score_model: Any,
    score_cfg: ModelConfig,
    conf_cfg: ModelConfig | None,
    ref_ligand: Path | str | None = None,
    pocket_center: Sequence[float] | str | None = None,
    ligand_coords: Any | None = None,
    pocket_resolved: tuple[Any, float] | None = None,
    receptor_cache: dict[Any, Any] | None = None,
) -> _PreparedReceptor:
    """
    Parse receptor PDB, compute/load full-chain ESM-2, optionally crop pocket, and build graphs.

    In blind mode (``eff_cfg.type == "blind"``), preserves the exact DiffDock-L whole-protein
    parsing, centering, ESM-2, and receptor-embedding precomputation path. In pocket mode
    (``eff_cfg.type == "pocket"``), parses the full uncentered receptor and computes full-chain
    ESM-2 embeddings first (reusing full-chain SHA-256 caches across pockets), crops to
    ``pocket_radius + pocket_buffer`` around the resolved pocket center, and loads the
    PoseBusters receptor molecule against the full un-cropped ``protein_pdb``.

    :param protein_pdb: Path to input rigid receptor ``.pdb`` file.
    :param eff_cfg: Resolved :class:`InferenceConfig`.
    :param score_model: Loaded score model instance.
    :param score_cfg: Score :class:`ModelConfig`.
    :param conf_cfg: Optional confidence :class:`ModelConfig`.
    :param ref_ligand: Optional per-row/per-call reference ligand file override.
    :param pocket_center: Optional per-row/per-call explicit 3D pocket center override.
    :param ligand_coords: Optional ``(N_lig, 3)`` conformer coordinates used in Mode B when
        only an explicit ``pocket_center`` is supplied without ``ref_ligand``.
    :param pocket_resolved: Optional pre-computed ``(pocket_center_raw, pocket_radius)`` tuple.
    :param receptor_cache: Optional shared cache dict storing full-receptor entries for reuse
        across pockets on the same PDB.
    :return: Prepared :class:`_PreparedReceptor` context.
    :raises ValueError: If ``eff_cfg.type == "pocket"`` and neither ``ref_ligand`` nor
        ``pocket_center`` is provided.
    """
    import numpy as np

    need_all_atoms = bool(score_cfg.all_atoms) or (
        bool(conf_cfg.all_atoms) if conf_cfg is not None else False
    )

    if eff_cfg.type == "pocket":
        from diffdock_mlx.featurization.protein import (
            crop_receptor_to_pocket,
            resolve_pocket_center,
        )

        eff_ref, eff_center = _resolve_pocket_spec(
            eff_cfg,
            ref_ligand=ref_ligand,
            pocket_center=pocket_center,
        )
        _validate_pocket_spec(eff_ref, eff_center)

        full_data = _get_or_load_full_pocket_receptor(
            protein_pdb,
            eff_cfg=eff_cfg,
            receptor_cache=receptor_cache,
        )
        if pocket_resolved is not None:
            pocket_center_raw, pocket_radius = pocket_resolved
        else:
            pocket_center_raw, pocket_radius = resolve_pocket_center(
                ref_ligand=eff_ref,
                pocket_center=eff_center,
                receptor=full_data.receptor,
                pocket_cutoff=score_cfg.pocket_cutoff,
                ligand_coords=ligand_coords if eff_ref is None else None,
            )

        cropped_rec, cropped_esm = crop_receptor_to_pocket(
            full_data.receptor,
            full_data.esm_embeddings,
            pocket_center_raw,
            pocket_radius,
            pocket_buffer=eff_cfg.pocket_buffer,
        )
        rec_graph, conf_rec_graph = _build_static_rec_graphs(
            cropped_rec,
            score_cfg=score_cfg,
            conf_cfg=conf_cfg,
        )
        full_rec_x = np.concatenate(
            [
                cropped_rec.residue_features.astype(np.float32),
                cropped_esm.astype(np.float32),
            ],
            axis=1,
        )
        rec_emb_cache = (
            None
            if eff_cfg.no_model
            else score_model.maybe_precompute_receptor(
                full_rec_x,
                cropped_rec.ca_coords,
                rec_graph.rec_edge_index,
                bucket_pad=True,
            )
        )
        return _PreparedReceptor(
            receptor=cropped_rec,
            full_rec_x=full_rec_x,
            rec_graph=rec_graph,
            conf_rec_graph=conf_rec_graph,
            rec_emb_cache=rec_emb_cache,
            receptor_mol=full_data.receptor_mol,
        )

    from diffdock_mlx.esm2.cache import compute_or_load_esm2_embeddings
    from diffdock_mlx.featurization.protein import parse_receptor_pdb
    from diffdock_mlx.nn.weights import resolve_esm2_model_dir

    receptor = parse_receptor_pdb(protein_pdb, all_atoms=need_all_atoms, center=True)

    esm_embeddings = compute_or_load_esm2_embeddings(
        chains=receptor.chain_sequences,
        cache_dir=eff_cfg.esm2_cache_dir,
        model_dir=resolve_esm2_model_dir(eff_cfg),
    )

    rec_graph, conf_rec_graph = _build_static_rec_graphs(
        receptor,
        score_cfg=score_cfg,
        conf_cfg=conf_cfg,
    )

    full_rec_x = np.concatenate(
        [
            receptor.residue_features.astype(np.float32),
            esm_embeddings.astype(np.float32),
        ],
        axis=1,
    )
    rec_emb_cache = (
        None
        if eff_cfg.no_model
        else score_model.maybe_precompute_receptor(
            full_rec_x,
            receptor.ca_coords,
            rec_graph.rec_edge_index,
            bucket_pad=True,
        )
    )
    receptor_mol: Any | None = None
    if eff_cfg.posebusters:
        from diffdock_mlx.io.posebusters import load_receptor_mol

        receptor_mol = load_receptor_mol(protein_pdb)
    return _PreparedReceptor(
        receptor=receptor,
        full_rec_x=full_rec_x,
        rec_graph=rec_graph,
        conf_rec_graph=conf_rec_graph,
        rec_emb_cache=rec_emb_cache,
        receptor_mol=receptor_mol,
    )


def _get_or_prepare_receptor_context(
    protein_pdb: Path | str,
    *,
    eff_cfg: InferenceConfig,
    score_model: Any,
    score_cfg: ModelConfig,
    conf_cfg: ModelConfig | None,
    receptor_cache: dict[Any, Any] | None = None,
    ref_ligand: Path | str | None = None,
    pocket_center: Sequence[float] | str | None = None,
    ligand_coords: Any | None = None,
) -> _PreparedReceptor:
    """Look up or build a cached :class:`_PreparedReceptor` for blind or pocket docking."""
    resolved_pdb = Path(protein_pdb).expanduser().resolve()
    need_all_atoms = bool(score_cfg.all_atoms) or (
        bool(conf_cfg.all_atoms) if conf_cfg is not None else False
    )
    need_pb_rec = bool(eff_cfg.posebusters)

    if eff_cfg.type == "pocket":
        eff_ref, eff_center = _resolve_pocket_spec(
            eff_cfg,
            ref_ligand=ref_ligand,
            pocket_center=pocket_center,
        )
        _validate_pocket_spec(eff_ref, eff_center)

        pocket_resolved: tuple[Any, float] | None = None
        if eff_center is None:
            assert eff_ref is not None
            pocket_key: Any = ("ref_ligand", str(Path(eff_ref).expanduser().resolve()))
        else:
            from diffdock_mlx.featurization.protein import resolve_pocket_center

            pocket_center_raw, pocket_radius = resolve_pocket_center(
                ref_ligand=eff_ref,
                pocket_center=eff_center,
                receptor=None,
                pocket_cutoff=score_cfg.pocket_cutoff,
                ligand_coords=ligand_coords if eff_ref is None else None,
            )
            pocket_resolved = (pocket_center_raw, pocket_radius)
            pocket_key = (
                "center",
                round(float(eff_center[0]), 4),
                round(float(eff_center[1]), 4),
                round(float(eff_center[2]), 4),
                round(float(pocket_radius), 4),
            )

        cache_key: Any = (
            resolved_pdb,
            pocket_key,
            float(eff_cfg.pocket_buffer),
            bool(eff_cfg.include_hetatm),
            need_all_atoms,
            need_pb_rec,
        )
        if receptor_cache is not None:
            cached = receptor_cache.get(cache_key)
            if isinstance(cached, _PreparedReceptor):
                return cached

        prepared = _prepare_receptor_context(
            protein_pdb,
            eff_cfg=eff_cfg,
            score_model=score_model,
            score_cfg=score_cfg,
            conf_cfg=conf_cfg,
            ref_ligand=eff_ref,
            pocket_center=eff_center,
            ligand_coords=ligand_coords,
            pocket_resolved=pocket_resolved,
            receptor_cache=receptor_cache,
        )
        if receptor_cache is not None:
            receptor_cache[cache_key] = prepared
        return prepared

    cache_key = (resolved_pdb, need_all_atoms, need_pb_rec)
    if receptor_cache is not None:
        cached = receptor_cache.get(cache_key)
        if isinstance(cached, _PreparedReceptor):
            return cached

    prepared = _prepare_receptor_context(
        protein_pdb,
        eff_cfg=eff_cfg,
        score_model=score_model,
        score_cfg=score_cfg,
        conf_cfg=conf_cfg,
    )
    if receptor_cache is not None:
        receptor_cache[cache_key] = prepared
    return prepared


def _dock_complex_detailed(
    protein_pdb: Path | str,
    ligand_input: str | Path,
    sdf_path: Path | str,
    cfg: InferenceConfig | None = None,
    *,
    complex_id: str = "complex",
    seed: int | None = None,
    score_model: Any | None = None,
    score_cfg: ModelConfig | None = None,
    conf_model: Any | None = None,
    conf_cfg: ModelConfig | None = None,
    skip_confidence: bool = False,
    prepared_receptor: _PreparedReceptor | None = None,
    receptor_cache: dict[Any, Any] | None = None,
    ref_ligand: Path | str | None = None,
    pocket_center: Sequence[float] | str | None = None,
    sdf_writer: Any | None = None,
) -> list[PoseResult]:
    """Internal docking helper returning detailed ``PoseResult`` records."""
    from diffdock_mlx.io.sdf import validate_complex_name

    safe_id = validate_complex_name(complex_id)
    eff_cfg = cfg if cfg is not None else load_inference_config()
    eff_seed = seed if seed is not None else eff_cfg.seed
    eff_skip_conf = bool(skip_confidence or eff_cfg.skip_confidence)

    # Fail fast if redock/redock_fast is requested without an existing 3D reference ligand file
    redock_true_ligand: Path | None = (
        _resolve_redock_ligand_file(ligand_input)
        if (eff_cfg.posebusters and eff_cfg.pb_mode in _REDOCK_PB_MODES)
        else None
    )

    eff_ref_ligand: str | None = None
    eff_pocket_center: tuple[float, float, float] | None = None
    if eff_cfg.type == "pocket" and prepared_receptor is None:
        eff_ref_ligand, eff_pocket_center = _resolve_pocket_spec(
            eff_cfg,
            ref_ligand=ref_ligand,
            pocket_center=pocket_center,
        )
        _validate_pocket_spec(eff_ref_ligand, eff_pocket_center, context=safe_id)

    import mlx.core as mx
    import numpy as np

    from diffdock_mlx.diffusion.sampler import sample_poses
    from diffdock_mlx.featurization.graph import build_confidence_graph
    from diffdock_mlx.featurization.ligand import prepare_ligand_conformer
    from diffdock_mlx.io.sdf import (
        extract_primary_confidence,
        write_poses_sdf,
    )
    from diffdock_mlx.nn.confidence_model import (
        prepare_confidence_inputs_batch,
        prepare_confidence_inputs_from_graph,
    )
    from diffdock_mlx.nn.weights import load_score_and_confidence_models

    # 1. Resolve & load score + optional confidence models if not pre-loaded by caller
    if score_model is None or score_cfg is None or (
        not eff_skip_conf and (conf_model is None or conf_cfg is None)
    ):
        loaded_score, loaded_score_cfg, loaded_conf, loaded_conf_cfg = (
            load_score_and_confidence_models(
                eff_cfg,
                load_confidence=not eff_skip_conf,
            )
        )
        if score_model is None:
            score_model = loaded_score
        if score_cfg is None:
            score_cfg = loaded_score_cfg
        if not eff_skip_conf:
            if conf_model is None:
                conf_model = loaded_conf
            if conf_cfg is None:
                conf_cfg = loaded_conf_cfg

    s_cfg = score_cfg
    c_cfg = (
        conf_cfg
        if (not eff_skip_conf and conf_model is not None and conf_cfg is not None)
        else None
    )

    # 2. Prepare H-stripped RDKit ETKDGv3 + MMFF ligand conformer & rotatable bond masks
    #    (computed before pocket cropping so Mode B explicit pocket_center can derive circumradius)
    ligand = prepare_ligand_conformer(
        str(ligand_input),
        remove_hs=s_cfg.remove_hs,
        regenerate_conformer=True,
        seed=eff_seed,
    )

    # 3. Reuse cached receptor/pocket context or prepare it once for this protein/pocket
    rec_ctx = (
        prepared_receptor
        if prepared_receptor is not None
        else _get_or_prepare_receptor_context(
            protein_pdb,
            eff_cfg=eff_cfg,
            score_model=score_model,
            score_cfg=s_cfg,
            conf_cfg=c_cfg,
            receptor_cache=receptor_cache,
            ref_ligand=eff_ref_ligand,
            pocket_center=eff_pocket_center,
            ligand_coords=(
                ligand.pos
                if (eff_cfg.type == "pocket" and eff_ref_ligand is None)
                else None
            ),
        )
    )
    receptor = rec_ctx.receptor
    full_rec_x = rec_ctx.full_rec_x
    rec_graph = rec_ctx.rec_graph
    conf_rec_graph = rec_ctx.conf_rec_graph
    rec_emb_cache = rec_ctx.rec_emb_cache

    # 4-5. Initialize N poses and run reverse diffusion (blind CGModel or pocket AllAtomScoreModel)
    poses = sample_poses(
        score_model=score_model,
        score_cfg=s_cfg,
        ligand=ligand,
        receptor=receptor,
        rec_graph=rec_graph,
        full_rec_x=full_rec_x,
        cfg=eff_cfg,
        complex_id=safe_id,
        seed=eff_seed,
        rec_emb_cache=rec_emb_cache,
    )
    n_samples = len(poses)
    eff_batch = max(1, min(int(eff_cfg.batch_size), max(1, n_samples)))

    # 6. All-atom confidence scoring (at t=0 with dynamic_max_cross=20 Å)
    confidences: list[float] | None
    if not eff_skip_conf and conf_model is not None and c_cfg is not None:
        confidences = []
        for start in range(0, n_samples, eff_batch):
            chunk = range(start, min(start + eff_batch, n_samples))
            conf_graphs = [
                build_confidence_graph(
                    ligand=ligand,
                    receptor=receptor,
                    receptor_graph=conf_rec_graph,
                    lig_pos=poses[idx],
                    lig_max_radius=c_cfg.max_radius,
                    dynamic_max_cross=c_cfg.dynamic_max_cross,
                    cross_max_distance=c_cfg.cross_max_distance,
                    cross_cutoff_weight=c_cfg.cross_cutoff_weight,
                    cross_cutoff_bias=c_cfg.cross_cutoff_bias,
                    tr_sigma=0.0,
                    crop_beyond_cutoff=c_cfg.crop_beyond,
                )
                for idx in chunk
            ]
            if len(conf_graphs) == 1:
                conf_inputs = prepare_confidence_inputs_from_graph(
                    conf_graph=conf_graphs[0],
                    ligand=ligand,
                    t_tr=0.0,
                    full_rec_x=full_rec_x,
                    bucket_pad=True,
                )
            else:
                conf_inputs = prepare_confidence_inputs_batch(
                    conf_graphs=conf_graphs,
                    ligand=ligand,
                    t_tr=0.0,
                    full_rec_x=full_rec_x,
                    bucket_pad=True,
                )
            conf_logits = conf_model.compiled_forward(conf_inputs)
            mx.eval(conf_logits)
            conf_np = np.asarray(conf_logits)
            for j in range(len(chunk)):
                confidences.append(extract_primary_confidence(conf_np[j]))
    else:
        confidences = None

    # 7. Metal-accelerated VinaMetal in-place rescoring on full un-cropped PDB (0.0 Å movement)
    vina_scores = None
    if eff_cfg.vina_score or eff_cfg.rank_by == "vina":
        from diffdock_mlx.io.vina import score_poses_vinametal

        vina_scores = score_poses_vinametal(
            protein_pdb=protein_pdb,
            rdkit_mol=ligand.rdkit_mol,
            poses=poses,
            original_center=receptor.original_center,
            sf_name=eff_cfg.vina_sf,
            remove_hs=s_cfg.remove_hs,
        )

    # 7b. PoseBusters physical/chemical pose validation on full un-cropped PDB (0.0 Å movement)
    pb_results = None
    if eff_cfg.posebusters and poses:
        from diffdock_mlx.io.posebusters import evaluate_poses_posebusters
        from diffdock_mlx.io.sdf import build_uncentered_pose_mols

        pose_mols = build_uncentered_pose_mols(
            rdkit_mol=ligand.rdkit_mol,
            poses=poses,
            original_center=receptor.original_center,
            remove_hs=s_cfg.remove_hs,
        )
        pb_results = evaluate_poses_posebusters(
            pose_mols=pose_mols,
            protein_pdb=protein_pdb,
            mode=eff_cfg.pb_mode,
            receptor_mol=rec_ctx.receptor_mol,
            true_ligand=redock_true_ligand,
        )

    # 8. Score-only ranking fallback, uncenter (+ receptor.original_center), and write SDF
    eff_rank_by = eff_cfg.rank_by
    if confidences is None and eff_rank_by == "confidence" and vina_scores is not None:
        eff_rank_by = "vina"
        logger.info(
            "Confidence model unavailable; falling back from rank_by='confidence' "
            "to rank_by='vina'."
        )

    return write_poses_sdf(
        rdkit_mol=ligand.rdkit_mol,
        poses=poses,
        confidences=confidences,
        original_center=receptor.original_center,
        sdf_path=sdf_path,
        mol_name=safe_id,
        remove_hs=s_cfg.remove_hs,
        vina_scores=vina_scores,
        pb_results=pb_results,
        pb_filter=eff_cfg.pb_filter if pb_results is not None else "none",
        rank_by=eff_rank_by,
        writer=sdf_writer,
    )


def dock_complex(
    protein_pdb: Path | str,
    ligand_input: str | Path,
    out_dir: Path | str,
    cfg: InferenceConfig | None = None,
    *,
    complex_id: str = "complex",
    seed: int | None = None,
    ref_ligand: Path | str | None = None,
    pocket_center: tuple[float, float, float] | None = None,
    pocket_buffer: float | None = None,
    include_hetatm: bool | None = None,
    score_model: Any | None = None,
    score_cfg: ModelConfig | None = None,
    conf_model: Any | None = None,
    conf_cfg: ModelConfig | None = None,
    skip_confidence: bool = False,
) -> list[tuple[float, Path]]:
    """
    Run full blind or pocket-targeted molecular docking for a single protein-ligand complex.

    :param protein_pdb: Path to input rigid single- or multi-chain receptor ``.pdb`` file.
    :param ligand_input: Ligand SMILES string or path to ``.sdf`` / ``.mol2`` / ``.pdb`` file.
    :param out_dir: Output directory where the multi-pose ``<complex_id>.sdf`` file is written.
    :param cfg: Optional :class:`InferenceConfig` (defaults to bundled ``default_inference_args.yaml``).
    :param complex_id: Identifier for the output filename and deterministic per-sample RNG seeding.
    :param seed: Optional base integer seed (overrides ``cfg.seed`` when provided).
    :param ref_ligand: Optional 3D reference ligand file (``.sdf``/``.mol2``/``.pdb``/``.pdbqt``)
        defining the binding pocket when ``cfg.type == "pocket"`` (primary pocket input).
    :param pocket_center: Optional explicit 3D pocket center ``(x, y, z)`` in raw PDB Ångströms
        when ``cfg.type == "pocket"`` (secondary fallback).
    :param pocket_buffer: Optional spatial buffer override in Ångströms added to pocket radius.
    :param include_hetatm: Optional override to retain non-water ``HETATM``/cofactor heavy atoms
        within 10 Å of pocket C-alpha atoms during pocket cropping.
    :param score_model: Optional pre-loaded score model (reused across CSV batches).
    :param score_cfg: Optional pre-loaded score :class:`ModelConfig` / parameter mapping.
    :param conf_model: Optional pre-loaded ``DiffDockConfidenceModel``.
    :param conf_cfg: Optional pre-loaded confidence :class:`ModelConfig` / parameter mapping.
    :param skip_confidence: If ``True``, skips confidence scoring even if a confidence model
        is available.
    :return: List of ``(confidence_score, sdf_path)`` tuples in final rank order.
    """
    from diffdock_mlx.io.sdf import validate_complex_name

    safe_id = validate_complex_name(complex_id)
    target_sdf = Path(out_dir) / f"{safe_id}.sdf"
    eff_cfg = (
        _apply_runtime_overrides(
            cfg,
            out_dir=out_dir,
            ref_ligand=ref_ligand,
            pocket_center=pocket_center,
            pocket_buffer=pocket_buffer,
            include_hetatm=include_hetatm,
        )
        if any(
            v is not None
            for v in (ref_ligand, pocket_center, pocket_buffer, include_hetatm)
        )
        else cfg
    )
    pose_results = _dock_complex_detailed(
        protein_pdb=protein_pdb,
        ligand_input=ligand_input,
        sdf_path=target_sdf,
        cfg=eff_cfg,
        complex_id=safe_id,
        seed=seed,
        score_model=score_model,
        score_cfg=score_cfg,
        conf_model=conf_model,
        conf_cfg=conf_cfg,
        skip_confidence=skip_confidence,
    )
    return [
        (r.confidence if r.confidence is not None else float("nan"), r.sdf_path)
        for r in pose_results
    ]


def _default_single_complex_name(cfg: InferenceConfig) -> str:
    if cfg.complex_name is not None:
        return cfg.complex_name
    assert cfg.ligand is not None and cfg.protein_path is not None
    lig_path = Path(cfg.ligand)
    if lig_path.suffix.lower() in _LIGAND_FILE_SUFFIXES:
        return lig_path.stem
    return Path(cfg.protein_path).stem


def _load_batch_inputs(
    ligands: Any,
    *,
    default_protein_path: Path | str | None,
) -> tuple[list[Any], list[str]]:
    from diffdock_mlx.io.sdf import load_batch_csv, load_batch_dataframe

    if hasattr(ligands, "columns") and hasattr(ligands, "to_dict"):
        return load_batch_dataframe(ligands, default_protein_path=default_protein_path)
    if isinstance(ligands, (str, Path)):
        return load_batch_csv(ligands, default_protein_path=default_protein_path)
    raise TypeError(
        "ligands must be a DataFrame-like object (with 'columns' and 'to_dict') "
        f"or a CSV path (str | Path), got {ligands.__class__.__name__}"
    )


def _read_batch_results(csv_out_path: Path) -> Any:
    try:
        import pandas as pd
    except ImportError:
        import csv

        with csv_out_path.open("r", encoding="utf-8", newline="") as fh:
            return list(csv.DictReader(fh))
    return pd.read_csv(csv_out_path)


def _apply_runtime_overrides(
    cfg: InferenceConfig | None,
    *,
    out_dir: Path | str,
    protein_pdb: Path | str | None = None,
    poses: int | None = None,
    batch_size: int | None = None,
    sdf_mode: str | None = None,
    out_csv: Path | str | None = None,
    seed: int | None = None,
    vina_score: bool | None = None,
    vina_sf: str | None = None,
    rank_by: str | None = None,
    ref_ligand: Path | str | None = None,
    pocket_center: Sequence[float] | str | None = None,
    pocket_buffer: float | None = None,
    include_hetatm: bool | None = None,
) -> InferenceConfig:
    overrides: dict[str, Any] = {"out_dir": str(out_dir)}
    if protein_pdb is not None:
        overrides["protein_path"] = str(protein_pdb)
    if poses is not None:
        overrides["poses"] = int(poses)
    if batch_size is not None:
        overrides["batch_size"] = int(batch_size)
    if sdf_mode is not None:
        overrides["sdf_mode"] = sdf_mode
    if out_csv is not None:
        overrides["out_csv"] = str(out_csv)
    if seed is not None:
        overrides["seed"] = int(seed)
    if vina_score is not None:
        overrides["vina_score"] = bool(vina_score)
    if vina_sf is not None:
        overrides["vina_sf"] = vina_sf
    if rank_by is not None:
        overrides["rank_by"] = rank_by
        if str(rank_by).strip().lower() == "vina" and vina_score is None:
            overrides["vina_score"] = True
    if ref_ligand is not None and pocket_center is None:
        overrides["ref_ligand"] = str(ref_ligand)
        overrides["pocket_center"] = None
    elif pocket_center is not None and ref_ligand is None:
        overrides["pocket_center"] = _parse_pocket_center(pocket_center)
        overrides["ref_ligand"] = None
    elif ref_ligand is not None and pocket_center is not None:
        overrides["ref_ligand"] = str(ref_ligand)
        overrides["pocket_center"] = _parse_pocket_center(pocket_center)
    if pocket_buffer is not None:
        overrides["pocket_buffer"] = float(pocket_buffer)
    if include_hetatm is not None:
        overrides["include_hetatm"] = bool(include_hetatm)

    if cfg is None:
        return load_inference_config(cli_overrides=overrides)
    return replace(cfg, **overrides)


def _format_top_pose_log_metric(pose_results: Sequence[PoseResult]) -> str:
    """Format the primary ranking metric for concise per-complex completion logging."""
    top = pose_results[0]
    if top.confidence is not None:
        return f"top confidence={top.confidence:.2f} -> {top.sdf_path}"
    if top.vina_affinity is not None:
        return f"top vina={top.vina_affinity:.2f} kcal/mol -> {top.sdf_path}"
    return f"-> {top.sdf_path}"


def _run_batch_entries(
    entries: Sequence[Any],
    input_columns: Sequence[str],
    cfg: InferenceConfig,
    *,
    out_root: Path,
    csv_out_path: Path,
    score_model: Any | None = None,
    score_cfg: ModelConfig | None = None,
    conf_model: Any | None = None,
    conf_cfg: ModelConfig | None = None,
    skip_confidence: bool = False,
    receptor_cache: dict[Any, Any] | None = None,
) -> dict[str, list[tuple[float, Path]]]:
    """
    Execute batch docking over parsed ``ComplexInput`` entries with shared model and receptor cache.

    :param entries: Parsed sequence of :class:`ComplexInput` entries to dock.
    :param input_columns: Original input column names preserved in ``results.csv``.
    :param cfg: Resolved :class:`InferenceConfig`.
    :param out_root: Output directory for docked ``.sdf`` files.
    :param csv_out_path: Destination path for incremental ``results.csv`` output.
    :param score_model: Optional pre-loaded score model.
    :param score_cfg: Optional pre-loaded score :class:`ModelConfig`.
    :param conf_model: Optional pre-loaded ``DiffDockConfidenceModel``.
    :param conf_cfg: Optional pre-loaded confidence :class:`ModelConfig`.
    :param skip_confidence: If ``True``, skip confidence model loading and scoring.
    :param receptor_cache: Optional shared cache storing prepared receptor/pocket contexts.
    :return: Mapping of complex name to ranked ``(confidence, sdf_path)`` tuples.
    :raises ValueError: If ``cfg.type == "pocket"`` and any entry lacks both per-row and
        shared ``ref_ligand`` / ``pocket_center``.
    """
    from diffdock_mlx.io.sdf import BatchResultsCSVWriter, validate_complex_name

    eff_skip_conf = bool(skip_confidence or cfg.skip_confidence)

    if cfg.type == "pocket":
        for entry in entries:
            eff_ref, eff_center = _resolve_pocket_spec(
                cfg,
                ref_ligand=getattr(entry, "ref_ligand", None),
                pocket_center=getattr(entry, "pocket_center", None),
            )
            _validate_pocket_spec(eff_ref, eff_center, context=entry.complex_name)

    all_results: dict[str, list[tuple[float, Path]]] = {}
    with BatchResultsCSVWriter(csv_out_path, input_columns) as csv_writer:
        if not entries:
            return all_results

        if score_model is None or score_cfg is None or (
            not eff_skip_conf and (conf_model is None or conf_cfg is None)
        ):
            from diffdock_mlx.nn.weights import load_score_and_confidence_models

            loaded_score, loaded_score_cfg, loaded_conf, loaded_conf_cfg = (
                load_score_and_confidence_models(
                    cfg,
                    load_confidence=not eff_skip_conf,
                )
            )
            if score_model is None:
                score_model = loaded_score
            if score_cfg is None:
                score_cfg = loaded_score_cfg
            if not eff_skip_conf:
                if conf_model is None:
                    conf_model = loaded_conf
                if conf_cfg is None:
                    conf_cfg = loaded_conf_cfg

        row_skip_conf = bool(eff_skip_conf or conf_model is None or conf_cfg is None)
        active_cache: dict[Any, Any] = receptor_cache if receptor_cache is not None else {}

        shared_writer: Any | None = None
        combined_sdf = out_root / "docked_poses.sdf"
        if cfg.sdf_mode == "multiple":
            from rdkit import Chem

            out_root.mkdir(parents=True, exist_ok=True)
            shared_writer = Chem.SDWriter(str(combined_sdf))

        try:
            from tqdm.auto import tqdm
            from tqdm.contrib.logging import logging_redirect_tqdm

            with logging_redirect_tqdm(), tqdm(entries, desc="Docking", unit="mol") as pbar:
                for entry in pbar:
                    safe_name = validate_complex_name(entry.complex_name)
                    pbar.set_postfix_str(safe_name)
                    target_sdf = (
                        combined_sdf
                        if cfg.sdf_mode == "multiple"
                        else (out_root / f"{safe_name}.sdf")
                    )
                    try:
                        pose_results = _dock_complex_detailed(
                            protein_pdb=entry.protein_path,
                            ligand_input=entry.ligand,
                            sdf_path=target_sdf,
                            cfg=cfg,
                            complex_id=safe_name,
                            seed=cfg.seed,
                            score_model=score_model,
                            score_cfg=score_cfg,
                            conf_model=conf_model,
                            conf_cfg=conf_cfg,
                            skip_confidence=row_skip_conf,
                            receptor_cache=active_cache,
                            ref_ligand=getattr(entry, "ref_ligand", None),
                            pocket_center=getattr(entry, "pocket_center", None),
                            sdf_writer=shared_writer,
                        )
                    except Exception as exc:  # noqa: BLE001
                        logger.warning("Failed docking %s: %s", safe_name, exc)
                        csv_writer.write_error(entry.row_data, exc)
                        all_results[safe_name] = []
                        continue

                    if pose_results:
                        csv_writer.write_poses(entry.row_data, pose_results)
                    elif cfg.posebusters and cfg.pb_filter == "drop":
                        csv_writer.write_status_row(
                            entry.row_data,
                            f"ok (0/{cfg.poses} pb_valid)",
                        )
                    ranked = [
                        (
                            r.confidence if r.confidence is not None else float("nan"),
                            r.sdf_path,
                        )
                        for r in pose_results
                    ]
                    all_results[safe_name] = ranked
                    if pose_results:
                        logger.info(
                            "Docked %s: %d poses written (%s)",
                            safe_name,
                            len(pose_results),
                            _format_top_pose_log_metric(pose_results),
                        )
                    elif cfg.posebusters and cfg.pb_filter == "drop":
                        logger.info(
                            "Docked %s: 0/%d poses passed PoseBusters (%s); no SDF records written",
                            safe_name,
                            cfg.poses,
                            cfg.pb_mode,
                        )
        finally:
            if shared_writer is not None:
                shared_writer.close()

    return all_results


def dock_batch(
    protein_pdb: Path | str | None,
    ligands: Any,
    out_dir: Path | str = "results/user_inference",
    cfg: InferenceConfig | None = None,
    *,
    poses: int | None = None,
    batch_size: int | None = None,
    sdf_mode: str | None = None,
    out_csv: Path | str | None = None,
    seed: int | None = None,
    vina_score: bool | None = None,
    vina_sf: str | None = None,
    rank_by: str | None = None,
    ref_ligand: Path | str | None = None,
    pocket_center: tuple[float, float, float] | None = None,
    pocket_buffer: float | None = None,
    include_hetatm: bool | None = None,
    score_model: Any | None = None,
    score_cfg: ModelConfig | None = None,
    conf_model: Any | None = None,
    conf_cfg: ModelConfig | None = None,
) -> Any:
    """
    Dock a batch of ligands from a ``pandas.DataFrame`` or ``.csv`` file.

    Accepts either a duck-typed DataFrame (requiring case-insensitive ``name`` and
    ``smiles`` columns plus optional ``protein_path``, ``ref_ligand``,
    ``pocket_center_{x,y,z}``, and extra metadata columns) or a path to a batch CSV file.
    Writes multi-pose ``.sdf`` files (``<name>.sdf`` or combined ``docked_poses.sdf``) and
    ``results.csv`` (or ``out_csv``).

    :param protein_pdb: Shared receptor ``.pdb`` path (optional if every row specifies ``protein_path``).
    :param ligands: Duck-typed DataFrame (e.g. ``pandas.DataFrame``) or path to a batch ``.csv`` file.
    :param out_dir: Output directory for docked ``.sdf`` files and default ``results.csv``.
    :param cfg: Optional base :class:`InferenceConfig`.
    :param poses: Optional override for number of docked poses per molecule.
    :param batch_size: Optional override for GPU pose batch size.
    :param sdf_mode: Optional SDF layout override (``"single"`` or ``"multiple"``).
    :param out_csv: Optional custom output path for the summary ``results.csv``.
    :param seed: Optional base RNG seed for deterministic sampling.
    :param vina_score: Optional override to enable/disable Metal VinaMetal rescoring.
    :param vina_sf: Optional VinaMetal scoring function preset override: ``"vina"`` (alias
        ``"default"``), ``"vinardo"``, ``"ad4_scoring"``, ``"dkoes_scoring"``, or
        ``"dkoes_fast"``.
    :param rank_by: Optional pose ranking metric override (``"confidence"`` or ``"vina"``).
    :param ref_ligand: Optional shared 3D reference ligand file override for pocket docking
        (overridden per row when the CSV/DataFrame includes a ``ref_ligand`` column).
    :param pocket_center: Optional shared explicit ``(x, y, z)`` pocket center override for
        pocket docking (secondary fallback).
    :param pocket_buffer: Optional pocket cropping buffer override in Ångströms.
    :param include_hetatm: Optional override to retain non-water ``HETATM``/cofactor heavy atoms.
    :param score_model: Optional pre-loaded score model.
    :param score_cfg: Optional pre-loaded score :class:`ModelConfig`.
    :param conf_model: Optional pre-loaded ``DiffDockConfidenceModel``.
    :param conf_cfg: Optional pre-loaded confidence :class:`ModelConfig`.
    :return: ``pandas.DataFrame`` loaded from ``results.csv`` if ``pandas`` is installed,
        otherwise ``list[dict[str, str]]`` read via stdlib ``csv.DictReader``.
    :raises TypeError: If ``ligands`` is neither a DataFrame-like object nor a ``str`` / ``Path``.
    :raises ValueError: If required columns/values or configuration parameters are invalid.
    """
    eff_protein = (
        protein_pdb
        if protein_pdb is not None
        else (cfg.protein_path if cfg is not None else None)
    )
    eff_cfg = _apply_runtime_overrides(
        cfg,
        out_dir=out_dir,
        protein_pdb=eff_protein,
        poses=poses,
        batch_size=batch_size,
        sdf_mode=sdf_mode,
        out_csv=out_csv,
        seed=seed,
        vina_score=vina_score,
        vina_sf=vina_sf,
        rank_by=rank_by,
        ref_ligand=ref_ligand,
        pocket_center=pocket_center,
        pocket_buffer=pocket_buffer,
        include_hetatm=include_hetatm,
    )
    entries, input_columns = _load_batch_inputs(
        ligands, default_protein_path=eff_protein
    )
    out_root = Path(eff_cfg.out_dir)
    csv_out_path = (
        Path(eff_cfg.out_csv) if eff_cfg.out_csv is not None else (out_root / "results.csv")
    )
    _run_batch_entries(
        entries,
        input_columns,
        eff_cfg,
        out_root=out_root,
        csv_out_path=csv_out_path,
        score_model=score_model,
        score_cfg=score_cfg,
        conf_model=conf_model,
        conf_cfg=conf_cfg,
        skip_confidence=eff_cfg.skip_confidence,
    )
    return _read_batch_results(csv_out_path)


class DiffDock:
    """
    High-level unified DiffDock-MLX docking interface for blind and pocket-targeted docking.

    Loads score and optional confidence models once at initialization (auto-downloading from
    ``Tlint101/DiffDock-MLX`` into ``./models`` or ``download_dir`` if missing) and shares
    prepared receptor structures, full-chain ESM-2 embeddings, pocket crops, and receptor
    graphs across repeated :meth:`dock` and :meth:`batch_dock` calls.
    """

    def __init__(
        self,
        protein_pdb: Path | str | None = None,
        ligands: Any = None,
        *,
        type: str = "blind",
        ref_ligand: Path | str | None = None,
        pocket_center: tuple[float, float, float] | None = None,
        pocket_buffer: float = 10.0,
        include_hetatm: bool = False,
        poses: int = 10,
        batch_size: int = 10,
        sdf_mode: str = "single",
        vina_score: bool = True,
        vina_sf: str = "vina",
        rank_by: str = "confidence",
        posebusters: bool = True,
        pb_mode: str = "dock",
        pb_filter: str = "rank",
        seed: int | None = 42,
        inference_steps: int = 20,
        actual_steps: int | None = None,
        ode: bool = False,
        download_dir: Path | str | None = None,
        model_dir: Path | str | None = None,
        hf_repo_id: str | None = None,
        hf_revision: str | None = None,
        esm2_cache_dir: Path | str | None = None,
        skip_confidence: bool = False,
        cfg: InferenceConfig | None = None,
    ) -> None:
        """
        Initialize DiffDock-MLX, resolve/load model weights, and configure default docking options.

        :param protein_pdb: Default receptor ``.pdb`` path reused by :meth:`dock` and :meth:`batch_dock`.
        :param ligands: Optional default ligand (SMILES/path for :meth:`dock`, or DataFrame/CSV path
            for :meth:`batch_dock`).
        :param type: Docking workflow mode: ``"blind"`` (default, DiffDock-L whole-protein docking)
            or ``"pocket"`` (rigid pocket-targeted DiffDock-Pocket / RLDiff docking).
        :param ref_ligand: Default 3D reference ligand file (``.sdf``/``.mol2``/``.pdb``/``.pdbqt``)
            defining the binding pocket in ``type="pocket"`` mode (primary pocket input).
        :param pocket_center: Optional default explicit 3D pocket center ``(x, y, z)`` in raw PDB
            Ångströms for ``type="pocket"`` mode (secondary fallback when ``ref_ligand`` is absent).
        :param pocket_buffer: Spatial buffer in Ångströms added to pocket radius during pocket
            receptor cropping (default ``10.0``).
        :param include_hetatm: Retain non-water ``HETATM``/cofactor heavy atoms within 10 Å of
            pocket C-alpha atoms during pocket cropping (default ``False``).
        :param poses: Default number of docked poses generated per molecule (default ``10``).
        :param batch_size: Default GPU pose batch size (default ``10``).
        :param sdf_mode: Default batch SDF layout: ``"single"`` or ``"multiple"``.
        :param vina_score: Compute in-place Metal VinaMetal scores by default (default ``True``).
        :param vina_sf: VinaMetal scoring function preset: ``"vina"`` (default, alias
            ``"default"``), ``"vinardo"``, ``"ad4_scoring"``, ``"dkoes_scoring"``, or
            ``"dkoes_fast"``.
        :param rank_by: Pose ranking metric: ``"confidence"`` (default) or ``"vina"``.
        :param posebusters: Validate docked poses with PoseBusters by default (default ``True``).
        :param pb_mode: PoseBusters check preset: ``"dock"`` (default, 22 checks),
            ``"dock_fast"`` (21 checks, skips internal energy), ``"redock"`` (28 checks
            including ``RMSD <= 2 A`` against a 3D reference ligand file), or
            ``"redock_fast"`` (27 checks, skips internal energy).
        :param pb_filter: PoseBusters filtering/ranking policy: ``"rank"`` (default, promote
            ``pb_valid=True`` poses first), ``"none"`` (annotate only), or ``"drop"``
            (discard invalid poses).
        :param seed: Default RNG seed for reproducible sampling (default ``42``).
        :param inference_steps: Total diffusion schedule steps (default ``20``).
        :param actual_steps: Reverse diffusion steps executed (``None`` resolves to ``19`` for
            ``type="blind"`` and ``20`` for ``type="pocket"``, capped to ``inference_steps``).
        :param ode: If ``True``, run probability-flow ODE sampling instead of reverse SDE.
        :param download_dir: Directory to reuse or download MLX & ESM-2 weights (default ``./models``).
        :param model_dir: Optional explicit local model bundle directory.
        :param hf_repo_id: Optional Hugging Face Hub repository ID override.
        :param hf_revision: Optional Hugging Face Hub revision/tag/commit override.
        :param esm2_cache_dir: Optional directory for SHA-256 cached ESM-2 embeddings.
        :param skip_confidence: If ``True``, skip loading and running the confidence model.
        :param cfg: Optional base :class:`InferenceConfig` merged with explicit non-default options.
        :raises ValueError: If ``type``, pocket parameters, inference hyperparameters, or step
            counts are invalid.
        """
        from diffdock_mlx.nn.weights import load_score_and_confidence_models

        docking_type = str(type).strip().lower()
        if docking_type not in VALID_DOCKING_TYPES:
            raise ValueError(
                f"Unsupported type {type!r}; expected one of {VALID_DOCKING_TYPES}."
            )

        if cfg is None:
            overrides: dict[str, Any] = {
                "type": docking_type,
                "pocket_buffer": pocket_buffer,
                "include_hetatm": include_hetatm,
                "skip_confidence": skip_confidence,
                "poses": poses,
                "batch_size": batch_size,
                "sdf_mode": sdf_mode,
                "vina_score": vina_score,
                "vina_sf": vina_sf,
                "rank_by": rank_by,
                "posebusters": posebusters,
                "pb_mode": pb_mode,
                "pb_filter": pb_filter,
                "inference_steps": inference_steps,
                "ode": ode,
            }
            if ref_ligand is not None:
                overrides["ref_ligand"] = str(ref_ligand)
            if pocket_center is not None:
                overrides["pocket_center"] = pocket_center
            if seed is not None:
                overrides["seed"] = int(seed)
            if actual_steps is not None:
                overrides["actual_steps"] = int(actual_steps)
            elif docking_type == "pocket":
                overrides["actual_steps"] = int(inference_steps)
            else:
                overrides["actual_steps"] = min(19, int(inference_steps))
            if protein_pdb is not None:
                overrides["protein_path"] = str(protein_pdb)
            if download_dir is not None:
                overrides["download_dir"] = str(download_dir)
            if model_dir is not None:
                overrides["model_dir"] = str(model_dir)
            if hf_repo_id is not None:
                overrides["hf_repo_id"] = hf_repo_id
            if hf_revision is not None:
                overrides["hf_revision"] = hf_revision
            if esm2_cache_dir is not None:
                overrides["esm2_cache_dir"] = str(esm2_cache_dir)
            eff_cfg = load_inference_config(cli_overrides=overrides)
        else:
            patch: dict[str, Any] = {}
            if docking_type != "blind":
                patch["type"] = docking_type
            if protein_pdb is not None:
                patch["protein_path"] = str(protein_pdb)
            if ref_ligand is not None and pocket_center is None:
                patch["ref_ligand"] = str(ref_ligand)
                patch["pocket_center"] = None
            elif pocket_center is not None and ref_ligand is None:
                patch["pocket_center"] = _parse_pocket_center(pocket_center)
                patch["ref_ligand"] = None
            elif ref_ligand is not None and pocket_center is not None:
                patch["ref_ligand"] = str(ref_ligand)
                patch["pocket_center"] = _parse_pocket_center(pocket_center)
            if pocket_buffer != 10.0:
                patch["pocket_buffer"] = float(pocket_buffer)
            if include_hetatm is not False:
                patch["include_hetatm"] = bool(include_hetatm)
            if skip_confidence is not False:
                patch["skip_confidence"] = bool(skip_confidence)
            if download_dir is not None:
                patch["download_dir"] = str(download_dir)
            if model_dir is not None:
                patch["model_dir"] = str(model_dir)
            if hf_repo_id is not None:
                patch["hf_repo_id"] = hf_repo_id
            if hf_revision is not None:
                patch["hf_revision"] = hf_revision
            if esm2_cache_dir is not None:
                patch["esm2_cache_dir"] = str(esm2_cache_dir)
            if poses != 10:
                patch["poses"] = int(poses)
            if batch_size != 10:
                patch["batch_size"] = int(batch_size)
            if sdf_mode != "single":
                patch["sdf_mode"] = sdf_mode
            if vina_score is not True:
                patch["vina_score"] = bool(vina_score)
            if vina_sf != "vina":
                patch["vina_sf"] = vina_sf
            if rank_by != "confidence":
                patch["rank_by"] = rank_by
            if posebusters is not True:
                patch["posebusters"] = bool(posebusters)
            if pb_mode != "dock":
                patch["pb_mode"] = pb_mode
            if pb_filter != "rank":
                patch["pb_filter"] = pb_filter
            if seed != 42:
                patch["seed"] = seed
            if inference_steps != 20:
                patch["inference_steps"] = int(inference_steps)
            if actual_steps is not None:
                patch["actual_steps"] = int(actual_steps)
            if ode is not False:
                patch["ode"] = bool(ode)
            if docking_type == "pocket" and cfg.type != "pocket":
                from diffdock_mlx.config import load_bundled_default_inference_args

                bundled_blind = load_bundled_default_inference_args()
                for p_key, p_val in POCKET_DEFAULT_INFERENCE_ARGS.items():
                    if p_key not in patch and getattr(cfg, p_key, None) == bundled_blind.get(p_key):
                        patch[p_key] = p_val
            eff_cfg = replace(cfg, **patch)
            if eff_cfg.inference_steps <= 0:
                raise ValueError(
                    f"inference_steps must be positive, got {eff_cfg.inference_steps}"
                )
            if eff_cfg.effective_steps <= 0 or eff_cfg.effective_steps > eff_cfg.inference_steps:
                raise ValueError(
                    f"actual_steps ({eff_cfg.effective_steps}) must be in "
                    f"[1, inference_steps={eff_cfg.inference_steps}]"
                )

        eff_skip_conf = bool(skip_confidence or eff_cfg.skip_confidence)
        if eff_skip_conf != eff_cfg.skip_confidence:
            eff_cfg = replace(eff_cfg, skip_confidence=eff_skip_conf)

        score_model, score_cfg, conf_model, conf_cfg = load_score_and_confidence_models(
            eff_cfg,
            load_confidence=not eff_skip_conf,
        )

        self.cfg: InferenceConfig = eff_cfg
        self.type: str = eff_cfg.type
        self.protein_pdb: Path | str | None = protein_pdb
        self.ligands: Any = ligands
        self.skip_confidence: bool = eff_skip_conf
        self.score_model: Any = score_model
        self.score_cfg: ModelConfig = score_cfg
        self.conf_model: Any | None = conf_model
        self.conf_cfg: ModelConfig | None = conf_cfg
        self._receptor_cache: dict[Any, Any] = {}

    def dock(
        self,
        out_dir: Path | str = "results/user_inference",
        *,
        ligand: str | Path | None = None,
        protein_pdb: Path | str | None = None,
        complex_name: str | None = None,
        poses: int | None = None,
        batch_size: int | None = None,
        vina_score: bool | None = None,
        vina_sf: str | None = None,
        rank_by: str | None = None,
        seed: int | None = None,
        ref_ligand: Path | str | None = None,
        pocket_center: tuple[float, float, float] | None = None,
        pocket_buffer: float | None = None,
        include_hetatm: bool | None = None,
    ) -> list[tuple[float, Path]]:
        """
        Dock a single ligand using pre-loaded weights and the shared receptor/pocket cache.

        :param out_dir: Output directory where ``<complex_name>.sdf`` is written.
        :param ligand: SMILES string or ligand file path (defaults to ``self.ligands``).
        :param protein_pdb: Receptor ``.pdb`` path (defaults to ``self.protein_pdb``).
        :param complex_name: Optional molecule/output filename stem (inferred from ligand/protein if omitted).
        :param poses: Optional override for number of docked poses.
        :param batch_size: Optional override for GPU pose batch size.
        :param vina_score: Optional override to enable/disable Metal VinaMetal rescoring.
        :param vina_sf: Optional VinaMetal scoring function preset override: ``"vina"`` (alias
            ``"default"``), ``"vinardo"``, ``"ad4_scoring"``, ``"dkoes_scoring"``, or
            ``"dkoes_fast"``.
        :param rank_by: Optional pose ranking metric override (``"confidence"`` or ``"vina"``).
        :param seed: Optional RNG seed override.
        :param ref_ligand: Optional per-call 3D reference ligand file override for pocket docking.
        :param pocket_center: Optional per-call explicit ``(x, y, z)`` pocket center override.
        :param pocket_buffer: Optional per-call pocket cropping buffer override in Ångströms.
        :param include_hetatm: Optional per-call override to retain non-water ``HETATM`` atoms.
        :return: List of ``(confidence_score, sdf_path)`` tuples in final rank order.
        :raises ValueError: If ``protein_pdb``, ``ligand``, or pocket specification is missing,
            or ``complex_name`` is unsafe.
        :raises TypeError: If ``ligand`` is not a ``str`` or ``Path`` (e.g. a DataFrame).
        """
        from diffdock_mlx.io.sdf import validate_complex_name

        eff_protein = (
            protein_pdb
            if protein_pdb is not None
            else (self.protein_pdb if self.protein_pdb is not None else self.cfg.protein_path)
        )
        if eff_protein is None:
            raise ValueError(
                "protein_pdb must be provided either to DiffDock(...) or dd.dock(...)."
            )

        eff_ligand = ligand if ligand is not None else self.ligands
        if eff_ligand is None:
            raise ValueError(
                "ligand must be provided either to DiffDock(...) or dd.dock(...)."
            )
        if not isinstance(eff_ligand, (str, Path)):
            raise TypeError(
                "dd.dock() expects a SMILES string or ligand file path (str | Path), "
                f"got {eff_ligand.__class__.__name__}. Use dd.batch_dock() for DataFrames."
            )

        eff_cfg = _apply_runtime_overrides(
            self.cfg,
            out_dir=out_dir,
            protein_pdb=eff_protein,
            poses=poses,
            batch_size=batch_size,
            seed=seed,
            vina_score=vina_score,
            vina_sf=vina_sf,
            rank_by=rank_by,
            ref_ligand=ref_ligand,
            pocket_center=pocket_center,
            pocket_buffer=pocket_buffer,
            include_hetatm=include_hetatm,
        )
        raw_name = (
            complex_name
            if complex_name is not None
            else _default_single_complex_name(
                replace(eff_cfg, ligand=str(eff_ligand), protein_path=str(eff_protein))
            )
        )
        safe_name = validate_complex_name(raw_name)
        target_sdf = Path(out_dir) / f"{safe_name}.sdf"
        prot_path = Path(eff_protein)

        pose_results = _dock_complex_detailed(
            protein_pdb=prot_path,
            ligand_input=eff_ligand,
            sdf_path=target_sdf,
            cfg=eff_cfg,
            complex_id=safe_name,
            seed=eff_cfg.seed,
            score_model=self.score_model,
            score_cfg=self.score_cfg,
            conf_model=self.conf_model,
            conf_cfg=self.conf_cfg,
            skip_confidence=bool(self.skip_confidence or self.conf_model is None),
            receptor_cache=self._receptor_cache,
        )
        return [
            (r.confidence if r.confidence is not None else float("nan"), r.sdf_path)
            for r in pose_results
        ]

    def batch_dock(
        self,
        out_dir: Path | str = "results/user_inference",
        *,
        ligands: Any = None,
        protein_pdb: Path | str | None = None,
        poses: int | None = None,
        batch_size: int | None = None,
        sdf_mode: str | None = None,
        out_csv: Path | str | None = None,
        vina_score: bool | None = None,
        vina_sf: str | None = None,
        rank_by: str | None = None,
        seed: int | None = None,
        ref_ligand: Path | str | None = None,
        pocket_center: tuple[float, float, float] | None = None,
        pocket_buffer: float | None = None,
        include_hetatm: bool | None = None,
    ) -> Any:
        """
        Dock a batch of ligands from a DataFrame or CSV path, sharing cached models and receptors.

        :param out_dir: Output directory for docked ``.sdf`` files and default ``results.csv``.
        :param ligands: Duck-typed DataFrame or ``.csv`` path (defaults to ``self.ligands``).
        :param protein_pdb: Shared receptor ``.pdb`` path (defaults to ``self.protein_pdb``).
        :param poses: Optional override for number of docked poses per molecule.
        :param batch_size: Optional override for GPU pose batch size.
        :param sdf_mode: Optional SDF layout override (``"single"`` or ``"multiple"``).
        :param out_csv: Optional custom output path for the summary ``results.csv``.
        :param vina_score: Optional override to enable/disable Metal VinaMetal rescoring.
        :param vina_sf: Optional VinaMetal scoring function preset override: ``"vina"`` (alias
            ``"default"``), ``"vinardo"``, ``"ad4_scoring"``, ``"dkoes_scoring"``, or
            ``"dkoes_fast"``.
        :param rank_by: Optional pose ranking metric override (``"confidence"`` or ``"vina"``).
        :param seed: Optional RNG seed override.
        :param ref_ligand: Optional shared 3D reference ligand file override for pocket docking
            (overridden per row when the CSV/DataFrame includes a ``ref_ligand`` column).
        :param pocket_center: Optional shared explicit ``(x, y, z)`` pocket center override.
        :param pocket_buffer: Optional per-call pocket cropping buffer override in Ångströms.
        :param include_hetatm: Optional per-call override to retain non-water ``HETATM`` atoms.
        :return: ``pandas.DataFrame`` loaded from ``results.csv`` if ``pandas`` is installed,
            otherwise ``list[dict[str, str]]`` read via stdlib ``csv.DictReader``.
        :raises ValueError: If ``ligands`` is missing or input rows/configuration are invalid.
        :raises TypeError: If ``ligands`` is neither a DataFrame-like object nor a ``str`` / ``Path``.
        """
        eff_protein = (
            protein_pdb
            if protein_pdb is not None
            else (self.protein_pdb if self.protein_pdb is not None else self.cfg.protein_path)
        )
        eff_ligands = ligands if ligands is not None else self.ligands
        if eff_ligands is None:
            raise ValueError(
                "ligands (DataFrame or CSV path) must be provided either to "
                "DiffDock(...) or dd.batch_dock(...)."
            )

        eff_cfg = _apply_runtime_overrides(
            self.cfg,
            out_dir=out_dir,
            protein_pdb=eff_protein,
            poses=poses,
            batch_size=batch_size,
            sdf_mode=sdf_mode,
            out_csv=out_csv,
            seed=seed,
            vina_score=vina_score,
            vina_sf=vina_sf,
            rank_by=rank_by,
            ref_ligand=ref_ligand,
            pocket_center=pocket_center,
            pocket_buffer=pocket_buffer,
            include_hetatm=include_hetatm,
        )
        entries, input_columns = _load_batch_inputs(
            eff_ligands, default_protein_path=eff_protein
        )
        out_root = Path(eff_cfg.out_dir)
        csv_out_path = (
            Path(eff_cfg.out_csv) if eff_cfg.out_csv is not None else (out_root / "results.csv")
        )
        _run_batch_entries(
            entries,
            input_columns,
            eff_cfg,
            out_root=out_root,
            csv_out_path=csv_out_path,
            score_model=self.score_model,
            score_cfg=self.score_cfg,
            conf_model=self.conf_model,
            conf_cfg=self.conf_cfg,
            skip_confidence=bool(self.skip_confidence or self.conf_model is None),
            receptor_cache=self._receptor_cache,
        )
        return _read_batch_results(csv_out_path)

    @staticmethod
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
        Filter docked ``.sdf`` poses post-hoc without loading diffusion or scoring models.

        Delegates to :func:`diffdock_mlx.io.sdf.pose_filter`, preserving exact coordinates,
        ``_Name``, original ``POSE_RANK``, and all embedded SDF tags verbatim.

        :param sdf_path: Path to a single ``.sdf`` file or a directory of ``*.sdf`` files.
        :param out_sdf: Optional output ``.sdf`` path for surviving poses (overwritten cleanly;
            0-byte file if zero poses survive).
        :param pb_valid: Optional required ``PB_VALID`` boolean (``True`` or ``False``).
        :param conf_cutoff: Optional minimum ``DIFFDOCK_CONFIDENCE`` threshold (``>=``).
        :param vina_cutoff: Optional maximum ``VINA_AFFINITY`` threshold in kcal/mol (``<=``).
        :param top_k: Optional maximum surviving poses retained per ``MOL_NAME`` (must be ``> 0``).
        :param in_csv: Optional input ``results.csv`` filtered in lockstep by ``(name, pose_rank)``.
        :param out_csv: Optional output ``.csv`` path for filtered rows or summary records.
        :return: ``pandas.DataFrame`` of surviving poses (or ``list[dict[str, Any]]`` if ``pandas``
            is not installed).
        :raises FileNotFoundError: If ``sdf_path`` or ``in_csv`` does not exist.
        :raises ValueError: If ``top_k <= 0``, cutoffs are non-finite, or ``in_csv`` lacks required
            columns.
        :raises TypeError: If ``pb_valid`` is not a ``bool`` or ``None``.
        """
        from diffdock_mlx.io.sdf import pose_filter as _pose_filter

        return _pose_filter(
            sdf_path=sdf_path,
            out_sdf=out_sdf,
            pb_valid=pb_valid,
            conf_cutoff=conf_cutoff,
            vina_cutoff=vina_cutoff,
            top_k=top_k,
            in_csv=in_csv,
            out_csv=out_csv,
        )


def run_inference(cfg: InferenceConfig) -> dict[str, list[tuple[float, Path]]]:
    """
    Execute single-complex or batch-CSV docking from a resolved ``InferenceConfig``.

    Loads score and optional confidence models once, caches prepared receptors/pockets per
    unique PDB (and pocket specification), writes multi-pose ``.sdf`` outputs (``<name>.sdf``
    in ``single`` mode or combined ``docked_poses.sdf`` in ``multiple`` mode), and streams a
    ``results.csv`` summary for CSV batches.

    :param cfg: Resolved :class:`InferenceConfig` controlling inputs, diffusion, scoring, and I/O.
    :return: Dictionary mapping each molecule/complex name to ranked ``(confidence, sdf_path)`` tuples.
    :raises ValueError: If required input paths/ligands/pocket parameters are missing or
        ``protein_sequence`` is supplied without ``protein_path``.
    """
    from diffdock_mlx.io.sdf import load_batch_csv, validate_complex_name

    out_root = Path(cfg.out_dir)

    if cfg.ligand_csv is not None:
        entries, input_columns = load_batch_csv(
            cfg.ligand_csv,
            default_protein_path=cfg.protein_path,
        )
        csv_out_path = (
            Path(cfg.out_csv) if cfg.out_csv is not None else (out_root / "results.csv")
        )
        return _run_batch_entries(
            entries,
            input_columns,
            cfg,
            out_root=out_root,
            csv_out_path=csv_out_path,
            skip_confidence=cfg.skip_confidence,
        )

    # Single-complex mode
    if cfg.protein_path is None:
        if cfg.protein_sequence is not None:
            raise ValueError(
                "'protein_sequence' was provided without 'protein_path'. "
                "ESMFold structure prediction is out of scope for DiffDock-MLX; "
                "please supply a receptor PDB file via --protein_path."
            )
        raise ValueError(
            "Must provide either --ligand_csv or --protein_path and "
            "--ligand (or set them inside --config config.yaml)."
        )
    if cfg.ligand is None:
        raise ValueError(
            "Must provide --ligand (SMILES or .sdf/.mol2 path) when docking a single complex."
        )

    complex_id = validate_complex_name(_default_single_complex_name(cfg))
    if cfg.type == "pocket":
        _validate_pocket_spec(cfg.ref_ligand, cfg.pocket_center, context=complex_id)

    from diffdock_mlx.nn.weights import load_score_and_confidence_models

    score_model, score_cfg, conf_model, conf_cfg = load_score_and_confidence_models(
        cfg,
        load_confidence=not cfg.skip_confidence,
    )
    target_sdf = (
        out_root / "docked_poses.sdf"
        if cfg.sdf_mode == "multiple"
        else (out_root / f"{complex_id}.sdf")
    )
    pose_results = _dock_complex_detailed(
        protein_pdb=Path(cfg.protein_path),
        ligand_input=cfg.ligand,
        sdf_path=target_sdf,
        cfg=cfg,
        complex_id=complex_id,
        seed=cfg.seed,
        score_model=score_model,
        score_cfg=score_cfg,
        conf_model=conf_model,
        conf_cfg=conf_cfg,
        skip_confidence=bool(cfg.skip_confidence or conf_model is None),
    )
    ranked = [
        (r.confidence if r.confidence is not None else float("nan"), r.sdf_path)
        for r in pose_results
    ]
    if pose_results:
        logger.info(
            "Docked %s: %d poses written (%s)",
            complex_id,
            len(pose_results),
            _format_top_pose_log_metric(pose_results),
        )
    return {complex_id: ranked}


def _parse_cli_bool(value: str) -> bool:
    low = value.strip().lower()
    if low in ("true", "1", "yes"):
        return True
    if low in ("false", "0", "no"):
        return False
    raise argparse.ArgumentTypeError(
        f"Invalid boolean value {value!r}; expected true or false."
    )


def _parse_cli_pocket_center(value: str) -> tuple[float, float, float]:
    """Parse ``--pocket_center X,Y,Z`` into a validated finite ``(x, y, z)`` float tuple."""
    raw = value.strip()
    parts = [p.strip() for p in raw.split(",")]
    if len(parts) != 3 or any(not p for p in parts):
        raise argparse.ArgumentTypeError(
            f"Invalid --pocket_center {value!r}; expected 3 comma-separated floats 'X,Y,Z'."
        )
    try:
        coords = (float(parts[0]), float(parts[1]), float(parts[2]))
    except ValueError as exc:
        raise argparse.ArgumentTypeError(
            f"Invalid --pocket_center {value!r}; expected 3 comma-separated floats 'X,Y,Z'."
        ) from exc
    if not all(math.isfinite(c) for c in coords):
        raise argparse.ArgumentTypeError(
            f"--pocket_center coordinates must be finite numbers, got {coords!r}."
        )
    return coords


class _DiffDockArgumentParser(argparse.ArgumentParser):
    """ArgumentParser subclass allowing negative X values in ``--pocket_center -X,Y,Z``."""

    def parse_known_args(
        self,
        args: Sequence[str] | None = None,
        namespace: argparse.Namespace | None = None,
    ) -> tuple[argparse.Namespace, list[str]]:
        raw = list(sys.argv[1:] if args is None else args)
        normalized: list[str] = []
        idx = 0
        while idx < len(raw):
            token = raw[idx]
            if (
                token == "--pocket_center"
                and idx + 1 < len(raw)
                and raw[idx + 1].startswith("-")
                and not raw[idx + 1].startswith("--")
                and "," in raw[idx + 1]
            ):
                normalized.append(f"--pocket_center={raw[idx + 1]}")
                idx += 2
                continue
            normalized.append(token)
            idx += 1
        return super().parse_known_args(normalized, namespace)


def build_arg_parser() -> argparse.ArgumentParser:
    """Build the ``diffdock-mlx`` CLI parser with ``None``-defaulted overrides.

    Every override option defaults to ``None`` so omitted CLI flags never clobber
    keys loaded from ``--config config.yaml`` (strict 3-tier precedence: bundled
    ``default_inference_args.yaml`` < ``--config`` YAML < explicit CLI flags).
    """
    parser = _DiffDockArgumentParser(
        prog="diffdock-mlx",
        description=(
            "Pure-MLX blind (DiffDock-L v1.1.3) and pocket-targeted "
            "(DiffDock-Pocket / RLDiff) molecular docking on Apple Silicon."
        ),
    )
    parser.add_argument(
        "--config",
        type=str,
        default=None,
        help="Path to YAML inference config (overrides bundled defaults; overridden by explicit CLI flags).",
    )
    parser.add_argument(
        "--type",
        type=str,
        choices=VALID_DOCKING_TYPES,
        default=None,
        help=(
            "Docking workflow: 'blind' (default, DiffDock-L whole-protein docking) or "
            "'pocket' (rigid pocket-targeted DiffDock-Pocket / RLDiff docking)."
        ),
    )

    # Complex inputs, pocket specification & output
    parser.add_argument(
        "--protein_path",
        type=str,
        default=None,
        help="Path to rigid single- or multi-chain receptor PDB file.",
    )
    parser.add_argument(
        "--protein_sequence",
        type=str,
        default=None,
        help="Unsupported without --protein_path (ESMFold is out of scope; fails fast with a clear message).",
    )
    parser.add_argument(
        "--ligand",
        dest="ligand",
        type=str,
        default=None,
        help="Ligand SMILES string or path to .sdf / .mol2 / .pdb file.",
    )
    parser.add_argument(
        "--ligand_csv",
        dest="ligand_csv",
        type=str,
        default=None,
        help=(
            "Path to batch CSV (name,smiles plus optional extra columns, protein_path, "
            "ref_ligand, and pocket_center_{x,y,z})."
        ),
    )
    parser.add_argument(
        "--ref_ligand",
        type=str,
        default=None,
        metavar="PATH",
        help=(
            "Path to 3D reference ligand file (.sdf/.mol2/.pdb/.pdbqt) defining the binding "
            "pocket for --type pocket (primary pocket input; shared default for --ligand_csv)."
        ),
    )
    parser.add_argument(
        "--pocket_center",
        type=_parse_cli_pocket_center,
        default=None,
        metavar="X,Y,Z",
        help=(
            "Explicit 3D binding-pocket center coordinates 'X,Y,Z' in raw PDB Ångströms "
            "for --type pocket (secondary fallback when --ref_ligand is not provided)."
        ),
    )
    parser.add_argument(
        "--pocket_buffer",
        type=float,
        default=None,
        metavar="FLOAT",
        help=(
            "Spatial buffer in Ångströms added to pocket radius when cropping receptor residues "
            "in --type pocket mode (default: 10.0)."
        ),
    )
    parser.add_argument(
        "--include_hetatm",
        type=_parse_cli_bool,
        default=None,
        metavar="{true,false}",
        help=(
            "Retain non-water HETATM/cofactor heavy atoms within 10 Å of pocket C-alpha atoms "
            "in --type pocket mode (default: false)."
        ),
    )
    parser.add_argument(
        "--skip_confidence",
        nargs="?",
        const=True,
        type=_parse_cli_bool,
        default=None,
        metavar="{true,false}",
        help=(
            "Skip confidence model loading and scoring (falls back to Vina/PoseBusters ranking). "
            "Accepts bare --skip_confidence or --skip_confidence {true,false}."
        ),
    )
    parser.add_argument(
        "--complex_name",
        type=str,
        default=None,
        help="Optional molecule/complex name for output filename (<name>.sdf) and deterministic RNG seeding.",
    )
    parser.add_argument(
        "--out_dir",
        type=str,
        default=None,
        help="Output directory for docked .sdf poses and batch results.csv (default: results/user_inference).",
    )
    parser.add_argument(
        "--sdf_mode",
        type=str,
        choices=("single", "multiple"),
        default=None,
        help=(
            "SDF output layout: 'single' (default, one multi-pose <name>.sdf per molecule) "
            "or 'multiple' (one combined docked_poses.sdf for the batch)."
        ),
    )
    parser.add_argument(
        "--out_csv",
        type=str,
        default=None,
        help="Output path for batch docking results CSV (default: <out_dir>/results.csv).",
    )

    # Model checkpoint resolution
    parser.add_argument(
        "--model_dir",
        type=str,
        default=None,
        help="Local bundle directory containing score_model/ and confidence_model/ MLX weights.",
    )
    parser.add_argument(
        "--score_model_dir",
        type=str,
        default=None,
        help="Explicit local directory containing score model.safetensors + model_parameters.yml.",
    )
    parser.add_argument(
        "--confidence_model_dir",
        type=str,
        default=None,
        help="Explicit local directory containing confidence model.safetensors + model_parameters.yml.",
    )
    parser.add_argument(
        "--hf_repo_id",
        type=str,
        default=None,
        help="Hugging Face Hub model repo ID for auto-downloading MLX checkpoints.",
    )
    parser.add_argument(
        "--hf_revision",
        type=str,
        default=None,
        help="Pinned Hugging Face Hub commit SHA or tag.",
    )
    parser.add_argument(
        "--download_dir",
        type=str,
        default=None,
        help=(
            "Directory to download (or reuse) DiffDock and ESM-2 model weights "
            "(defaults to ./models when omitted)."
        ),
    )
    parser.add_argument(
        "--esm2_cache_dir",
        type=str,
        default=None,
        help="Directory for SHA-256 cached ESM-2 embeddings (default: ~/.cache/diffdock-mlx/esm2).",
    )

    # Sampling & diffusion hyperparameters
    parser.add_argument(
        "--poses",
        type=int,
        default=None,
        help="Number of docked poses to generate per molecule (default: 10).",
    )
    parser.add_argument(
        "--batch_size",
        type=int,
        default=None,
        help="Number of poses evaluated in parallel on GPU per step (default: 10).",
    )
    parser.add_argument(
        "--inference_steps",
        type=int,
        default=None,
        help="Total schedule steps (default: 20).",
    )
    parser.add_argument(
        "--actual_steps",
        type=int,
        default=None,
        help="Number of reverse diffusion steps executed (default: 19).",
    )
    parser.add_argument(
        "--sigma_schedule",
        type=str,
        default=None,
        help="Diffusion time schedule name (default: expbeta).",
    )
    parser.add_argument(
        "--inf_sched_alpha",
        type=float,
        default=None,
        help="Beta schedule alpha parameter (default: 1.0).",
    )
    parser.add_argument(
        "--inf_sched_beta",
        type=float,
        default=None,
        help="Beta schedule beta parameter (default: 1.0).",
    )
    parser.add_argument(
        "--initial_noise_std_proportion",
        type=float,
        default=None,
        help="Initial translation prior scale relative to receptor radius of gyration.",
    )
    parser.add_argument(
        "--ode",
        action="store_true",
        default=None,
        help="Use deterministic probability-flow ODE instead of reverse SDE.",
    )
    parser.add_argument(
        "--no_ode",
        dest="ode",
        action="store_false",
        help="Use stochastic reverse SDE (default).",
    )
    parser.add_argument(
        "--no_final_step_noise",
        action="store_true",
        default=None,
        help="Disable stochastic noise on the final reverse diffusion step (default).",
    )
    parser.add_argument(
        "--final_step_noise",
        dest="no_final_step_noise",
        action="store_false",
        help="Enable stochastic noise on the final reverse diffusion step.",
    )
    parser.add_argument(
        "--no_random",
        action="store_true",
        default=None,
        help="Disable random prior translation and diffusion noise.",
    )
    parser.add_argument(
        "--no_model",
        action="store_true",
        default=None,
        help="Skip score model evaluation (debug / prior sampling only).",
    )
    parser.add_argument(
        "--choose_residue",
        action="store_true",
        default=None,
        help="Initialize poses near a randomly chosen receptor CA residue.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="Optional deterministic base random seed.",
    )

    # Low-temperature sampling parameters
    for comp in ("tr", "rot", "tor"):
        parser.add_argument(
            f"--temp_sampling_{comp}",
            type=float,
            default=None,
            help=f"Low-temperature sampling lambda parameter for {comp}.",
        )
        parser.add_argument(
            f"--temp_psi_{comp}",
            type=float,
            default=None,
            help=f"Low-temperature sampling psi parameter for {comp}.",
        )
        parser.add_argument(
            f"--temp_sigma_data_{comp}",
            type=float,
            default=None,
            help=f"Low-temperature sampling sigma_data interpolation weight for {comp}.",
        )

    # Metal-accelerated VinaMetal in-place rescoring (enabled by default)
    parser.add_argument(
        "--vina_score",
        type=_parse_cli_bool,
        default=None,
        metavar="{true,false}",
        help="Compute in-place AutoDock Vina/Vinardo scores on Apple Silicon GPU via vina-metal (default: true).",
    )
    parser.add_argument(
        "--vina_sf",
        type=str,
        choices=VALID_VINA_SCORING_FUNCTIONS,
        default=None,
        help=(
            "Scoring function preset for vina-metal rescoring: 'vina' (default, alias "
            "'default'), 'vinardo', 'ad4_scoring', 'dkoes_scoring', or 'dkoes_fast'."
        ),
    )
    parser.add_argument(
        "--rank_by",
        type=str,
        choices=("confidence", "vina"),
        default=None,
        help="Pose ranking metric: 'confidence' (default) or 'vina'.",
    )

    # PoseBusters physical/chemical pose validation (enabled by default)
    parser.add_argument(
        "--posebusters",
        type=_parse_cli_bool,
        default=None,
        metavar="{true,false}",
        help="Validate docked poses with PoseBusters (default: true).",
    )
    parser.add_argument(
        "--pb_mode",
        type=str,
        choices=VALID_PB_MODES,
        default=None,
        help=(
            "PoseBusters check preset: 'dock' (default, 22 checks), 'dock_fast' (21 checks, "
            "skips internal energy), 'redock' (28 checks incl. RMSD <= 2 A vs 3D reference "
            "ligand file), or 'redock_fast' (27 checks, skips internal energy)."
        ),
    )
    parser.add_argument(
        "--pb_filter",
        type=str,
        choices=VALID_PB_FILTERS,
        default=None,
        help=(
            "PoseBusters filtering/ranking policy: 'rank' (default, promote valid poses first), "
            "'none' (annotate only), or 'drop' (discard invalid poses)."
        ),
    )

    return parser


def build_pose_filter_arg_parser() -> argparse.ArgumentParser:
    """
    Build the ``diffdock-mlx pose_filter`` CLI argument parser.

    :return: Configured :class:`argparse.ArgumentParser` for post-hoc SDF/CSV pose filtering.
    """
    parser = argparse.ArgumentParser(
        prog="diffdock-mlx pose_filter",
        description=(
            "Post-hoc filter docked DiffDock-MLX SDF poses (and optional results CSV) "
            "by PoseBusters validity, confidence, Vina affinity, and per-molecule top_k."
        ),
    )
    parser.add_argument(
        "--sdf",
        type=str,
        required=True,
        help="Path to a docked .sdf file or a directory of *.sdf files.",
    )
    parser.add_argument(
        "--out_sdf",
        type=str,
        default=None,
        help="Destination .sdf file for surviving poses (overwritten cleanly; 0 bytes if 0 survive).",
    )
    parser.add_argument(
        "--pb_valid",
        type=_parse_cli_bool,
        default=None,
        metavar="{true,false}",
        help="Require PB_VALID to match true or false (poses missing PB_VALID fail).",
    )
    parser.add_argument(
        "--conf_cutoff",
        type=float,
        default=None,
        help="Minimum DIFFDOCK_CONFIDENCE score (inclusive >=).",
    )
    parser.add_argument(
        "--vina_cutoff",
        type=float,
        default=None,
        help="Maximum VINA_AFFINITY energy in kcal/mol (inclusive <=; more negative is better).",
    )
    parser.add_argument(
        "--top_k",
        type=int,
        default=None,
        help="Keep at most the first top_k surviving poses per molecule (MOL_NAME).",
    )
    parser.add_argument(
        "--in_csv",
        type=str,
        default=None,
        help="Optional input results.csv to filter in lockstep by (name, pose_rank).",
    )
    parser.add_argument(
        "--out_csv",
        type=str,
        default=None,
        help="Optional destination .csv path for filtered results or summary records.",
    )
    return parser


def _run_pose_filter_cli(argv: Sequence[str]) -> int:
    """Execute ``diffdock-mlx pose_filter`` and emit a single crisp 1-line summary."""
    parser = build_pose_filter_arg_parser()
    args = parser.parse_args(list(argv))

    from diffdock_mlx.io.sdf import _pose_filter_detailed

    _, kept_poses, total_poses, kept_mols = _pose_filter_detailed(
        sdf_path=args.sdf,
        out_sdf=args.out_sdf,
        pb_valid=args.pb_valid,
        conf_cutoff=args.conf_cutoff,
        vina_cutoff=args.vina_cutoff,
        top_k=args.top_k,
        in_csv=args.in_csv,
        out_csv=args.out_csv,
        _build_table=False,
    )
    targets = [t for t in (args.out_sdf, args.out_csv) if t is not None]
    if len(targets) == 1:
        dest_suffix = f" -> {targets[0]}"
    elif len(targets) == 2:
        dest_suffix = f" -> {targets[0]} ({targets[1]})"
    else:
        dest_suffix = ""
    print(f"Kept {kept_poses} / {total_poses} poses across {kept_mols} molecules{dest_suffix}")
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    """
    Console entry point for ``diffdock-mlx`` (and ``diffdock-mlx pose_filter``).

    :param argv: Optional argument list (defaults to ``sys.argv[1:]``).
    :return: Process exit status code (``0`` on success).
    """
    raw_argv = list(argv) if argv is not None else sys.argv[1:]
    if raw_argv and raw_argv[0] == "pose_filter":
        return _run_pose_filter_cli(raw_argv[1:])

    logging.basicConfig(
        level=logging.INFO,
        format="%(levelname)s %(name)s: %(message)s",
    )
    parser = build_arg_parser()
    args = parser.parse_args(raw_argv)
    cli_overrides = {
        k: v for k, v in vars(args).items() if k != "config" and v is not None
    }
    cfg = load_inference_config(config_path=args.config, cli_overrides=cli_overrides)
    run_inference(cfg)
    return 0


__all__ = [
    "DiffDock",
    "build_arg_parser",
    "build_pose_filter_arg_parser",
    "dock_batch",
    "dock_complex",
    "main",
    "run_inference",
]
