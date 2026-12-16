"""DiffDock-L coarse-grained SE(3)-equivariant score model (``old_score_model: false``).

MLX port of upstream ``DiffDock`` ``models/cg_model.py:CGModel`` matching official
``v1.1.3`` weights (``best_ema_inference_epoch_model.pt``) and arbitrary user-trained
``model_parameters.yml`` configurations.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import mlx.core as mx
import numpy as np
from e3nn_mlx import o3
from mlx import nn

from diffdock_mlx.featurization.graph import PaddedEdges, ScoreStepGraph, pad_diffdock_edges
from diffdock_mlx.featurization.ligand import LigandData
from diffdock_mlx.nn._mixins import (
    _CompiledModelMixin,
    _edge_bucket_size,
    _EdgeTensors,
    _pack_edges,
    _prepare_torsion_edges,
    _resolve_rec_x,
    _ScoreReadoutMixin,
    _unpack_edges,
)
from diffdock_mlx.nn.equivariant import (
    IN_LIG_EDGE_FEATURES,
    LIG_FEATURE_DIMS,
    REC_RESIDUE_FEATURE_DIMS,
    AtomEncoder,
    GaussianSmearing,
    TensorProductConvLayer,
    get_irrep_seq,
    get_timestep_embedding,
    make_fc_block,
    resolve_lm_config,
    validate_lig_batch,
)


@dataclass
class ReceptorEmbeddingCache:
    """Cached timestep-independent full-receptor embeddings from ``rec_emb_layers``.

    Reusing this cache is numerically exact **only when** ``all_residues_kept`` is
    ``True`` (i.e. ``crop_beyond`` removed zero residues). Whenever any residue is
    cropped, boundary ``rec-rec`` edges are deleted and ``rec_emb_layers`` must run
    fresh on the cropped subgraph.
    """

    rec_node_attr: mx.array
    rec_edge_attr: mx.array
    rec_edge_sh: mx.array
    rec_edges: PaddedEdges
    num_residues: int


@dataclass
class ScoreModelInputs:
    """Pure-MLX bucket-padded inputs for a single ``DiffDockScoreModel`` step."""

    lig_x: mx.array
    lig_pos: mx.array
    rec_x: mx.array
    rec_pos: mx.array
    lig_edges: PaddedEdges
    rec_edges: PaddedEdges
    lr_edges: PaddedEdges
    rl_edges: PaddedEdges
    tor_bonds: mx.array
    tor_edges: PaddedEdges | None
    t_tr: float
    t_rot: float
    t_tor: float
    tr_sigma: float
    so3_score_norm: float
    torus_score_norm: float
    all_residues_kept: bool = False
    rec_cache: ReceptorEmbeddingCache | None = None
    num_graphs: int = 1
    lig_batch: mx.array | None = None


def _resolve_score_norms(
    rot_sigma: float,
    tor_sigma: float,
    so3_score_norm: float | None,
    torus_score_norm: float | None,
) -> tuple[float, float]:
    if so3_score_norm is None:
        from diffdock_mlx.diffusion import so3

        so3_sn = float(np.asarray(so3.score_norm(float(rot_sigma))).reshape(-1)[0])
    else:
        so3_sn = float(so3_score_norm)

    if torus_score_norm is None:
        from diffdock_mlx.diffusion import torus

        torus_sn = float(np.asarray(torus.score_norm(float(tor_sigma))).reshape(-1)[0])
    else:
        torus_sn = float(torus_score_norm)
    return so3_sn, torus_sn


def prepare_score_inputs(
    *,
    lig_x: np.ndarray,
    lig_pos: np.ndarray,
    rec_x: np.ndarray | None,
    rec_pos: np.ndarray,
    lig_edge_index: np.ndarray,
    lig_edge_attr: np.ndarray,
    rec_edge_index: np.ndarray,
    lr_edge_index: np.ndarray,
    tor_bonds: np.ndarray,
    tor_edge_index: np.ndarray,
    tor_bond_pos: np.ndarray | None = None,
    t_tr: float,
    t_rot: float,
    t_tor: float,
    tr_sigma: float,
    rot_sigma: float | None = None,
    tor_sigma: float | None = None,
    so3_score_norm: float | None = None,
    torus_score_norm: float | None = None,
    all_residues_kept: bool = False,
    rec_cache: ReceptorEmbeddingCache | None = None,
    bucket_pad: bool = True,
    num_graphs: int = 1,
    lig_batch: mx.array | None = None,
) -> ScoreModelInputs:
    """
    Eagerly convert raw NumPy graph arrays into bucket-padded ``ScoreModelInputs``.

    All bucket sizing happens here on CPU strictly outside ``mx.compile``.
    When ``all_residues_kept`` is ``True`` and a matching ``rec_cache`` is supplied,
    ``rec_x`` is replaced with a ``(0, 0)`` dummy array to avoid uploading ignored
    ``(N_rec, 1280)`` ESM-2 features to Metal on every diffusion step.

    :param lig_x: Ligand node features ``(N_lig, F_lig)``.
    :param lig_pos: Ligand 3D coordinates ``(N_lig, 3)``.
    :param rec_x: Receptor node features ``(N_rec, F_rec)``, or ``None`` when ``rec_cache`` is active.
    :param rec_pos: Receptor C-alpha coordinates ``(N_rec, 3)``.
    :param lig_edge_index: Intra-ligand edge indices ``(2, E_lig)``.
    :param lig_edge_attr: Intra-ligand edge attributes ``(E_lig, F_edge)``.
    :param rec_edge_index: Intra-receptor edge indices ``(2, E_rec)``.
    :param lr_edge_index: Cross-molecular ``[lig_dst, rec_src]`` edge indices ``(2, E_lr)``.
    :param tor_bonds: Rotatable bond atom pairs ``(2, K)``.
    :param tor_edge_index: Torsion readout ``[bond_dst, lig_src]`` edge indices ``(2, E_tor)``.
    :param tor_bond_pos: Optional precomputed rotatable-bond midpoint coordinates ``(K, 3)``;
        computed from ``lig_pos`` and ``tor_bonds`` when ``None``.
    :param t_tr: Translation diffusion time in ``[0, 1]``.
    :param t_rot: Rotation diffusion time in ``[0, 1]``.
    :param t_tor: Torsion diffusion time in ``[0, 1]``.
    :param tr_sigma: Translation noise level ``sigma_tr``.
    :param rot_sigma: Optional rotation noise level used to compute ``so3_score_norm`` if omitted.
    :param tor_sigma: Optional torsion noise level used to compute ``torus_score_norm`` if omitted.
    :param so3_score_norm: Optional precomputed IGSO(3) score normalization scalar.
    :param torus_score_norm: Optional precomputed wrapped-normal torus score normalization scalar.
    :param all_residues_kept: ``True`` when receptor cropping removed zero residues.
    :param rec_cache: Optional precomputed full-receptor ``ReceptorEmbeddingCache``.
    :param bucket_pad: When ``True``, pad edge arrays to fixed power-of-two/step buckets.
    :param num_graphs: Number of disjoint poses packed in the super-graph.
    :param lig_batch: Optional ``(N_lig,)`` int32 pose-index mapping when ``num_graphs > 1``.
    :return: Populated ``ScoreModelInputs`` ready for ``DiffDockScoreModel``.
    :raises ValueError: If ``num_graphs <= 0``, ``rec_x`` is missing when cache is inactive,
        or ``tor_bond_pos`` has an invalid shape.
    """
    n_graphs = int(num_graphs)
    if n_graphs <= 0:
        raise ValueError(f"num_graphs must be positive, got {num_graphs}")

    lig_pos_np = np.asarray(lig_pos, dtype=np.float32)
    rec_pos_np = np.asarray(rec_pos, dtype=np.float32)
    lig_ei = np.asarray(lig_edge_index, dtype=np.int64)
    lig_ea = np.asarray(lig_edge_attr, dtype=np.float32)
    rec_ei = np.asarray(rec_edge_index, dtype=np.int64)
    lr_ei = np.asarray(lr_edge_index, dtype=np.int64)
    rl_ei = np.flip(lr_ei, axis=0)

    lig_edges = pad_diffdock_edges(
        lig_ei,
        pos_receiver=lig_pos_np,
        pos_sender=lig_pos_np,
        edge_attr=lig_ea,
        bucket_size=_edge_bucket_size(int(lig_ei.shape[1]), bucket_pad),
        as_mlx=True,
    )

    use_cache = (
        all_residues_kept
        and rec_cache is not None
        and rec_cache.num_residues * n_graphs == int(rec_pos_np.shape[0])
    )
    if use_cache:
        assert rec_cache is not None
        rec_edges = (
            rec_cache.rec_edges
            if n_graphs == 1
            else pad_diffdock_edges(
                rec_ei,
                pos_receiver=rec_pos_np,
                pos_sender=rec_pos_np,
                bucket_size=_edge_bucket_size(int(rec_ei.shape[1]), bucket_pad),
                as_mlx=True,
            )
        )
        rec_x_mx = mx.zeros((0, 0), dtype=mx.float32)
    else:
        if rec_x is None:
            raise ValueError("rec_x is required when receptor cache is not active")
        rec_edges = pad_diffdock_edges(
            rec_ei,
            pos_receiver=rec_pos_np,
            pos_sender=rec_pos_np,
            bucket_size=_edge_bucket_size(int(rec_ei.shape[1]), bucket_pad),
            as_mlx=True,
        )
        rec_x_mx = mx.array(np.asarray(rec_x, dtype=np.float32))

    lr_bucket = _edge_bucket_size(int(lr_ei.shape[1]), bucket_pad)
    lr_edges = pad_diffdock_edges(
        lr_ei,
        pos_receiver=lig_pos_np,
        pos_sender=rec_pos_np,
        bucket_size=lr_bucket,
        as_mlx=True,
    )
    # Reversed rl edges: sender=lig, receiver=rec -> edge_vec = lig_pos - rec_pos = -lr_edge_vec
    rl_edges = pad_diffdock_edges(
        rl_ei,
        pos_receiver=rec_pos_np,
        pos_sender=lig_pos_np,
        bucket_size=lr_bucket,
        as_mlx=True,
    )

    tor_b, tor_edges = _prepare_torsion_edges(
        lig_pos_np,
        tor_bonds,
        tor_edge_index,
        tor_bond_pos,
        bucket_pad=bucket_pad,
    )

    so3_sn, torus_sn = _resolve_score_norms(
        rot_sigma=float(rot_sigma if rot_sigma is not None else 1.0),
        tor_sigma=float(tor_sigma if tor_sigma is not None else 1.0),
        so3_score_norm=so3_score_norm,
        torus_score_norm=torus_score_norm,
    )

    return ScoreModelInputs(
        lig_x=mx.array(np.asarray(lig_x, dtype=np.float32)),
        lig_pos=mx.array(lig_pos_np),
        rec_x=rec_x_mx,
        rec_pos=mx.array(rec_pos_np),
        lig_edges=lig_edges,
        rec_edges=rec_edges,
        lr_edges=lr_edges,
        rl_edges=rl_edges,
        tor_bonds=mx.array(tor_b),
        tor_edges=tor_edges,
        t_tr=float(t_tr),
        t_rot=float(t_rot),
        t_tor=float(t_tor),
        tr_sigma=float(tr_sigma),
        so3_score_norm=so3_sn,
        torus_score_norm=torus_sn,
        all_residues_kept=bool(all_residues_kept),
        rec_cache=rec_cache,
        num_graphs=n_graphs,
        lig_batch=lig_batch,
    )


def prepare_score_inputs_from_graph(
    step_graph: ScoreStepGraph,
    ligand: LigandData,
    esm_embeddings: np.ndarray | None = None,
    *,
    t_tr: float,
    t_rot: float,
    t_tor: float,
    tr_sigma: float,
    rot_sigma: float,
    tor_sigma: float,
    so3_score_norm: float | None = None,
    torus_score_norm: float | None = None,
    rec_cache: ReceptorEmbeddingCache | None = None,
    full_rec_x: np.ndarray | None = None,
    bucket_pad: bool = True,
) -> ScoreModelInputs:
    """
    Build ``ScoreModelInputs`` directly from a ``ScoreStepGraph`` and ``LigandData``.

    :param step_graph: Eagerly constructed ``ScoreStepGraph`` for one pose and diffusion step.
    :param ligand: Featurized ``LigandData`` providing ligand node features.
    :param esm_embeddings: Optional full-receptor ESM-2 embeddings ``(N_rec_full, 1280)``.
    :param t_tr: Translation diffusion time in ``[0, 1]``.
    :param t_rot: Rotation diffusion time in ``[0, 1]``.
    :param t_tor: Torsion diffusion time in ``[0, 1]``.
    :param tr_sigma: Translation noise level ``sigma_tr``.
    :param rot_sigma: Rotation noise level ``sigma_rot``.
    :param tor_sigma: Torsion noise level ``sigma_tor``.
    :param so3_score_norm: Optional precomputed IGSO(3) score norm.
    :param torus_score_norm: Optional precomputed torus score norm.
    :param rec_cache: Optional precomputed full-receptor ``ReceptorEmbeddingCache``.
    :param full_rec_x: Optional pre-concatenated ``[residue_features, esm_embeddings]`` array.
    :param bucket_pad: When ``True``, pad edge arrays to fixed buckets for ``mx.compile``.
    :return: Bucket-padded ``ScoreModelInputs`` for a single pose.
    :raises ValueError: If neither ``esm_embeddings`` nor ``full_rec_x`` is supplied when
        ``rec_cache`` is inactive.
    """
    use_cache = (
        step_graph.all_residues_kept
        and rec_cache is not None
        and rec_cache.num_residues == int(step_graph.rec_pos.shape[0])
    )
    if use_cache:
        rec_x: np.ndarray | None = None
    else:
        rec_x = _resolve_rec_x(
            step_graph,
            full_rec_x=full_rec_x,
            esm_embeddings=esm_embeddings,
            error_message=(
                "Either esm_embeddings or full_rec_x is required when receptor cache is not active"
            ),
        )
    return prepare_score_inputs(
        lig_x=ligand.atom_features,
        lig_pos=step_graph.lig_pos,
        rec_x=rec_x,
        rec_pos=step_graph.rec_pos,
        lig_edge_index=step_graph.lig_edge_index,
        lig_edge_attr=step_graph.lig_edge_attr,
        rec_edge_index=step_graph.rec_edge_index,
        lr_edge_index=step_graph.lr_edge_index,
        tor_bonds=step_graph.tor_bonds,
        tor_edge_index=step_graph.tor_edge_index,
        tor_bond_pos=step_graph.tor_bond_pos,
        t_tr=t_tr,
        t_rot=t_rot,
        t_tor=t_tor,
        tr_sigma=tr_sigma,
        rot_sigma=rot_sigma,
        tor_sigma=tor_sigma,
        so3_score_norm=so3_score_norm,
        torus_score_norm=torus_score_norm,
        all_residues_kept=step_graph.all_residues_kept,
        rec_cache=rec_cache,
        bucket_pad=bucket_pad,
    )


def prepare_score_inputs_batch(
    step_graphs: Sequence[ScoreStepGraph],
    ligand: LigandData,
    esm_embeddings: np.ndarray | None = None,
    *,
    t_tr: float,
    t_rot: float,
    t_tor: float,
    tr_sigma: float,
    rot_sigma: float,
    tor_sigma: float,
    so3_score_norm: float | None = None,
    torus_score_norm: float | None = None,
    rec_cache: ReceptorEmbeddingCache | None = None,
    full_rec_x: np.ndarray | None = None,
    bucket_pad: bool = True,
) -> ScoreModelInputs:
    """
    Build disjoint batched ``ScoreModelInputs`` for ``B`` poses evaluated in parallel.

    :param step_graphs: Non-empty sequence of ``ScoreStepGraph`` objects sharing the same ligand.
    :param ligand: Featurized ``LigandData`` providing ligand node features.
    :param esm_embeddings: Optional full-receptor ESM-2 embeddings ``(N_rec_full, 1280)``.
    :param t_tr: Translation diffusion time in ``[0, 1]``.
    :param t_rot: Rotation diffusion time in ``[0, 1]``.
    :param t_tor: Torsion diffusion time in ``[0, 1]``.
    :param tr_sigma: Translation noise level ``sigma_tr``.
    :param rot_sigma: Rotation noise level ``sigma_rot``.
    :param tor_sigma: Torsion noise level ``sigma_tor``.
    :param so3_score_norm: Optional precomputed IGSO(3) score norm.
    :param torus_score_norm: Optional precomputed torus score norm.
    :param rec_cache: Optional precomputed full-receptor ``ReceptorEmbeddingCache``.
    :param full_rec_x: Optional pre-concatenated ``[residue_features, esm_embeddings]`` array.
    :param bucket_pad: When ``True``, pad batched edge arrays once to fixed buckets.
    :return: Batched ``ScoreModelInputs`` with ``num_graphs = len(step_graphs)``.
    :raises ValueError: If ``step_graphs`` is empty, atom/torsion counts or ``tor_bond_pos``
        shapes differ across poses, or receptor features are missing when ``rec_cache`` is inactive.
    """
    num_graphs = len(step_graphs)
    if num_graphs == 0:
        raise ValueError("step_graphs must be non-empty")
    if num_graphs == 1:
        return prepare_score_inputs_from_graph(
            step_graphs[0],
            ligand,
            esm_embeddings,
            t_tr=t_tr,
            t_rot=t_rot,
            t_tor=t_tor,
            tr_sigma=tr_sigma,
            rot_sigma=rot_sigma,
            tor_sigma=tor_sigma,
            so3_score_norm=so3_score_norm,
            torus_score_norm=torus_score_norm,
            rec_cache=rec_cache,
            full_rec_x=full_rec_x,
            bucket_pad=bucket_pad,
        )

    lig_x_single = np.asarray(ligand.atom_features, dtype=np.float32)
    n_lig_single = int(lig_x_single.shape[0])
    k_rot = int(step_graphs[0].tor_bonds.shape[1])

    all_kept = all(g.all_residues_kept for g in step_graphs)
    use_cache = (
        all_kept
        and rec_cache is not None
        and all(int(g.rec_pos.shape[0]) == rec_cache.num_residues for g in step_graphs)
    )

    lig_pos_parts: list[np.ndarray] = []
    rec_pos_parts: list[np.ndarray] = []
    rec_x_parts: list[np.ndarray] = []
    lig_ei_parts: list[np.ndarray] = []
    lig_ea_parts: list[np.ndarray] = []
    rec_ei_parts: list[np.ndarray] = []
    lr_ei_parts: list[np.ndarray] = []
    tor_b_parts: list[np.ndarray] = []
    tor_bond_pos_parts: list[np.ndarray] = []
    tor_ei_parts: list[np.ndarray] = []
    has_tor_bond_pos = True

    esm_np = np.asarray(esm_embeddings, dtype=np.float32) if esm_embeddings is not None else None
    rec_off = 0

    for b, g in enumerate(step_graphs):
        g_lig_pos = np.asarray(g.lig_pos, dtype=np.float32)
        if int(g_lig_pos.shape[0]) != n_lig_single:
            raise ValueError(
                f"Expected {n_lig_single} ligand atoms for pose {b}, got {g_lig_pos.shape[0]}"
            )
        if int(g.tor_bonds.shape[1]) != k_rot:
            raise ValueError(
                f"Expected {k_rot} rotatable bonds for pose {b}, got {g.tor_bonds.shape[1]}"
            )
        lig_off = b * n_lig_single
        g_rec_pos = np.asarray(g.rec_pos, dtype=np.float32)
        n_rec_g = int(g_rec_pos.shape[0])

        lig_pos_parts.append(g_lig_pos)
        rec_pos_parts.append(g_rec_pos)

        lig_ei_g = np.asarray(g.lig_edge_index, dtype=np.int64).reshape(2, -1)
        lig_ei_parts.append(lig_ei_g + lig_off)
        lig_ea_parts.append(np.asarray(g.lig_edge_attr, dtype=np.float32))

        lr_ei_g = np.asarray(g.lr_edge_index, dtype=np.int64).reshape(2, -1)
        lr_ei_parts.append(np.stack([lr_ei_g[0] + lig_off, lr_ei_g[1] + rec_off], axis=0))

        if not use_cache:
            rec_x_parts.append(
                _resolve_rec_x(
                    g,
                    full_rec_x=full_rec_x,
                    esm_embeddings=esm_np,
                    error_message=(
                        "Either esm_embeddings or full_rec_x is required "
                        "when receptor cache is not active"
                    ),
                )
            )
            rec_ei_g = np.asarray(g.rec_edge_index, dtype=np.int64).reshape(2, -1)
            rec_ei_parts.append(rec_ei_g + rec_off)

        if k_rot > 0:
            tor_off = b * k_rot
            tor_b_g = np.asarray(g.tor_bonds, dtype=np.int32).reshape(2, -1)
            tor_b_parts.append(tor_b_g + lig_off)
            if has_tor_bond_pos:
                g_tor_bond_pos = getattr(g, "tor_bond_pos", None)
                if g_tor_bond_pos is None:
                    has_tor_bond_pos = False
                else:
                    g_tor_bond_pos_np = np.asarray(g_tor_bond_pos, dtype=np.float32)
                    if g_tor_bond_pos_np.shape != (k_rot, 3):
                        raise ValueError(
                            f"Expected tor_bond_pos of shape ({k_rot}, 3) for pose {b}, "
                            f"got {g_tor_bond_pos_np.shape}"
                        )
                    tor_bond_pos_parts.append(g_tor_bond_pos_np)
            tor_ei_g = np.asarray(g.tor_edge_index, dtype=np.int64).reshape(2, -1)
            tor_ei_parts.append(
                np.stack([tor_ei_g[0] + tor_off, tor_ei_g[1] + lig_off], axis=0)
            )

        rec_off += n_rec_g

    if use_cache:
        assert rec_cache is not None
        base_rec_ei = np.asarray(step_graphs[0].rec_edge_index, dtype=np.int64).reshape(2, -1)
        rec_offsets = (
            np.arange(num_graphs, dtype=np.int64) * rec_cache.num_residues
        )[:, None, None]
        rec_ei_all = (base_rec_ei[None, :, :] + rec_offsets).transpose(1, 0, 2).reshape(2, -1)
        rec_x_all: np.ndarray | None = None
    else:
        rec_ei_all = np.concatenate(rec_ei_parts, axis=1)
        rec_x_all = np.concatenate(rec_x_parts, axis=0)

    if k_rot > 0:
        tor_bonds_all = np.concatenate(tor_b_parts, axis=1)
        tor_bond_pos_all: np.ndarray | None = (
            np.concatenate(tor_bond_pos_parts, axis=0) if has_tor_bond_pos else None
        )
        tor_ei_all = np.concatenate(tor_ei_parts, axis=1)
    else:
        tor_bonds_all = np.zeros((2, 0), dtype=np.int32)
        tor_bond_pos_all = None
        tor_ei_all = np.zeros((2, 0), dtype=np.int64)

    lig_batch = mx.array(np.repeat(np.arange(num_graphs, dtype=np.int32), n_lig_single))
    return prepare_score_inputs(
        lig_x=np.tile(lig_x_single, (num_graphs, 1)),
        lig_pos=np.concatenate(lig_pos_parts, axis=0),
        rec_x=rec_x_all,
        rec_pos=np.concatenate(rec_pos_parts, axis=0),
        lig_edge_index=np.concatenate(lig_ei_parts, axis=1),
        lig_edge_attr=np.concatenate(lig_ea_parts, axis=0),
        rec_edge_index=rec_ei_all,
        lr_edge_index=np.concatenate(lr_ei_parts, axis=1),
        tor_bonds=tor_bonds_all,
        tor_edge_index=tor_ei_all,
        tor_bond_pos=tor_bond_pos_all,
        t_tr=t_tr,
        t_rot=t_rot,
        t_tor=t_tor,
        tr_sigma=tr_sigma,
        rot_sigma=rot_sigma,
        tor_sigma=tor_sigma,
        so3_score_norm=so3_score_norm,
        torus_score_norm=torus_score_norm,
        all_residues_kept=all_kept,
        rec_cache=rec_cache if use_cache else None,
        bucket_pad=bucket_pad,
        num_graphs=num_graphs,
        lig_batch=lig_batch,
    )


class DiffDockScoreModel(_ScoreReadoutMixin, _CompiledModelMixin, nn.Module):
    """Pure-MLX DiffDock-L coarse-grained score model (``CGModel``, ``old_score_model: false``)."""

    def __init__(
        self,
        *,
        ns: int = 48,
        nv: int = 10,
        num_conv_layers: int = 11,
        num_prot_emb_layers: int = 3,
        sh_lmax: int = 2,
        in_lig_edge_features: int = IN_LIG_EDGE_FEATURES,
        sigma_embed_dim: int = 64,
        distance_embed_dim: int = 64,
        cross_distance_embed_dim: int = 64,
        lig_max_radius: float = 5.0,
        rec_max_radius: float = 30.0,
        cross_max_distance: float = 80.0,
        center_max_distance: float = 30.0,
        embedding_type: str = "sinusoidal",
        embedding_scale: float = 1000.0,
        lm_embedding_dim: int = 1280,
        no_torsion: bool = False,
        scale_by_sigma: bool = True,
        norm_by_sigma: bool = False,
        use_second_order_repr: bool = False,
        batch_norm: bool = True,
        dynamic_max_cross: bool = True,
        dropout: float = 0.1,
        smooth_edges: bool = False,
        odd_parity: bool = False,
        separate_noise_schedule: bool = False,
        asyncronous_noise_schedule: bool = False,
        fixed_center_conv: bool = True,
        no_aminoacid_identities: bool = False,
        differentiate_convolutions: bool = True,
        tp_weights_layers: int = 2,
        reduce_pseudoscalars: bool = True,
        embed_also_ligand: bool = True,
        use_custom_kernel: bool = True,
    ) -> None:
        """
        Initialize a coarse-grained ``DiffDockScoreModel``.

        :param ns: Scalar hidden channel width (default ``48``).
        :param nv: Higher-order vector/tensor channel width (default ``10``).
        :param num_conv_layers: Number of unified ligand-receptor interaction layers
            (must be ``>= 1``).
        :param num_prot_emb_layers: Number of pre-interaction receptor (and ligand)
            embedding layers.
        :param sh_lmax: Maximum spherical harmonic degree (default ``2``).
        :param in_lig_edge_features: Ligand covalent edge feature width (default ``4``).
        :param sigma_embed_dim: Sinusoidal diffusion timestep embedding width (default ``64``).
        :param distance_embed_dim: Intra-graph distance RBF width (default ``64``).
        :param cross_distance_embed_dim: Cross-graph distance RBF width (default ``64``).
        :param lig_max_radius: Intra-ligand RBF maximum radius in Ångströms (default ``5.0``).
        :param rec_max_radius: Intra-receptor RBF maximum radius in Ångströms (default ``30.0``).
        :param cross_max_distance: Cross-edge RBF maximum radius in Ångströms (default ``80.0``).
        :param center_max_distance: Center-of-mass readout RBF maximum radius in Ångströms.
        :param embedding_type: Timestep embedding type (``"sinusoidal"``).
        :param embedding_scale: Sinusoidal timestep multiplier (default ``1000.0``).
        :param lm_embedding_dim: Language-model residue embedding width (default ``1280``).
        :param no_torsion: Disable the rotatable-bond torsion readout head when ``True``.
        :param scale_by_sigma: Scale translation, rotation, and torsion outputs by noise norms.
        :param norm_by_sigma: Reserved upstream flag (signature compat; must be ``False``).
        :param use_second_order_repr: Include ``l = 2`` node irreps when ``True``.
        :param batch_norm: Enable ``EquivariantBatchNorm`` in conv layers (default ``True``).
        :param dynamic_max_cross: Reserved upstream flag for dynamic cross-cutoff graphs.
        :param dropout: Dropout probability inside edge, conv, and final readout MLPs.
        :param smooth_edges: Unsupported upstream flag (raises ``NotImplementedError`` if ``True``).
        :param odd_parity: Include odd-parity terms in the final center-of-mass readout.
        :param separate_noise_schedule: Unsupported upstream flag (raises ``NotImplementedError``
            when ``True``).
        :param asyncronous_noise_schedule: Reserved upstream flag (must be ``False`` in
            ``from_config``).
        :param fixed_center_conv: Concatenate center-to-atom scalars into ``center_edge_embedding``.
        :param no_aminoacid_identities: Zero out receptor residue inputs when ``True``.
        :param differentiate_convolutions: Use per-edge-group weight MLPs in ``conv_layers``.
        :param tp_weights_layers: Number of linear layers in each conv ``fc`` weight MLP.
        :param reduce_pseudoscalars: Use ``nv`` instead of ``ns`` for ``0o`` pseudoscalar irreps.
        :param embed_also_ligand: Run a parallel ``lig_emb_layers`` stack matching
            ``num_prot_emb_layers``.
        :param use_custom_kernel: Enable custom Metal tensor-product kernels in ``e3nn-mlx``.
        :raises NotImplementedError: If ``smooth_edges`` or ``separate_noise_schedule`` is ``True``.
        :raises ValueError: If ``num_conv_layers < 1``.
        """
        super().__init__()
        if smooth_edges:
            raise NotImplementedError("smooth_edges=True is not used by DiffDock-L v1.1")
        if separate_noise_schedule:
            raise NotImplementedError(
                "separate_noise_schedule=True is not supported by DiffDockScoreModel"
            )
        if int(num_conv_layers) < 1:
            raise ValueError(f"num_conv_layers must be >= 1, got {num_conv_layers}")

        self.ns = int(ns)
        self.nv = int(nv)
        self.num_conv_layers = int(num_conv_layers)
        self.num_prot_emb_layers = int(num_prot_emb_layers)
        self.sh_lmax = int(sh_lmax)
        self.sh_irreps = o3.Irreps.spherical_harmonics(self.sh_lmax)
        self.in_lig_edge_features = int(in_lig_edge_features)
        self.base_sigma_embed_dim = int(sigma_embed_dim)
        self.sigma_embed_dim = self.base_sigma_embed_dim
        self.distance_embed_dim = int(distance_embed_dim)
        self.cross_distance_embed_dim = int(cross_distance_embed_dim)
        self.lig_max_radius = float(lig_max_radius)
        self.rec_max_radius = float(rec_max_radius)
        self.cross_max_distance = float(cross_max_distance)
        self.center_max_distance = float(center_max_distance)
        self.embedding_type = str(embedding_type)
        self.embedding_scale = float(embedding_scale)
        self.lm_embedding_dim = int(lm_embedding_dim)
        self.no_torsion = bool(no_torsion)
        self.scale_by_sigma = bool(scale_by_sigma)
        self.use_second_order_repr = bool(use_second_order_repr)
        self.batch_norm = bool(batch_norm)
        self.dropout = float(dropout)
        self.odd_parity = bool(odd_parity)
        self.fixed_center_conv = bool(fixed_center_conv)
        self.no_aminoacid_identities = bool(no_aminoacid_identities)
        self.differentiate_convolutions = bool(differentiate_convolutions)
        self.tp_weights_layers = int(tp_weights_layers)
        self.reduce_pseudoscalars = bool(reduce_pseudoscalars)
        self.embed_also_ligand = bool(embed_also_ligand)

        self.timestep_emb_func = get_timestep_embedding(
            self.embedding_type, self.base_sigma_embed_dim, self.embedding_scale
        )

        # Node & edge embeddings (exact PyTorch CGModel attribute names)
        self.lig_node_embedding = AtomEncoder(
            emb_dim=self.ns,
            feature_dims=LIG_FEATURE_DIMS,
            sigma_embed_dim=self.sigma_embed_dim,
        )
        self.lig_edge_embedding = make_fc_block(
            self.in_lig_edge_features + self.sigma_embed_dim + self.distance_embed_dim,
            self.ns,
            self.ns,
            layers=2,
            dropout=self.dropout,
        )

        self.rec_node_embedding = AtomEncoder(
            emb_dim=self.ns,
            feature_dims=REC_RESIDUE_FEATURE_DIMS,
            sigma_embed_dim=0,
            lm_embedding_dim=self.lm_embedding_dim,
        )
        self.rec_edge_embedding = make_fc_block(
            self.distance_embed_dim,
            self.ns,
            self.ns,
            layers=2,
            dropout=self.dropout,
        )
        self.rec_sigma_embedding = make_fc_block(
            self.sigma_embed_dim,
            self.ns,
            self.ns,
            layers=2,
            dropout=self.dropout,
        )
        self.cross_edge_embedding = make_fc_block(
            self.sigma_embed_dim + self.cross_distance_embed_dim,
            self.ns,
            self.ns,
            layers=2,
            dropout=self.dropout,
        )

        self.lig_distance_expansion = GaussianSmearing(
            0.0, self.lig_max_radius, self.distance_embed_dim
        )
        self.rec_distance_expansion = GaussianSmearing(
            0.0, self.rec_max_radius, self.distance_embed_dim
        )
        self.cross_distance_expansion = GaussianSmearing(
            0.0, self.cross_max_distance, self.cross_distance_embed_dim
        )

        irrep_seq = get_irrep_seq(
            self.ns, self.nv, self.use_second_order_repr, self.reduce_pseudoscalars
        )

        self.rec_emb_layers = [
            TensorProductConvLayer(
                in_irreps=irrep_seq[min(i, len(irrep_seq) - 1)],
                sh_irreps=self.sh_irreps,
                out_irreps=irrep_seq[min(i + 1, len(irrep_seq) - 1)],
                n_edge_features=3 * self.ns,
                hidden_features=3 * self.ns,
                residual=True,
                batch_norm=self.batch_norm,
                dropout=self.dropout,
                edge_groups=1,
                tp_weights_layers=self.tp_weights_layers,
                use_custom_kernel=use_custom_kernel,
            )
            for i in range(self.num_prot_emb_layers)
        ]

        if self.embed_also_ligand:
            self.lig_emb_layers = [
                TensorProductConvLayer(
                    in_irreps=irrep_seq[min(i, len(irrep_seq) - 1)],
                    sh_irreps=self.sh_irreps,
                    out_irreps=irrep_seq[min(i + 1, len(irrep_seq) - 1)],
                    n_edge_features=3 * self.ns,
                    hidden_features=3 * self.ns,
                    residual=True,
                    batch_norm=self.batch_norm,
                    dropout=self.dropout,
                    edge_groups=1,
                    tp_weights_layers=self.tp_weights_layers,
                    use_custom_kernel=use_custom_kernel,
                )
                for i in range(self.num_prot_emb_layers)
            ]

        self.conv_layers = []
        total_layers = self.num_prot_emb_layers + self.num_conv_layers
        for i in range(self.num_prot_emb_layers, total_layers):
            in_ir = irrep_seq[min(i, len(irrep_seq) - 1)]
            out_ir = irrep_seq[min(i + 1, len(irrep_seq) - 1)]
            if not self.differentiate_convolutions:
                n_groups = 1
            elif i == total_layers - 1:
                n_groups = 2
            else:
                n_groups = 4
            self.conv_layers.append(
                TensorProductConvLayer(
                    in_irreps=in_ir,
                    sh_irreps=self.sh_irreps,
                    out_irreps=out_ir,
                    n_edge_features=3 * self.ns,
                    hidden_features=3 * self.ns,
                    residual=True,
                    batch_norm=self.batch_norm,
                    dropout=self.dropout,
                    edge_groups=n_groups,
                    tp_weights_layers=self.tp_weights_layers,
                    use_custom_kernel=use_custom_kernel,
                )
            )

        # Center-of-mass translation/rotation and torsion readout heads on self
        self._init_score_readout_heads(
            conv_cls=TensorProductConvLayer,
            final_conv_faster=False,
            use_custom_kernel=use_custom_kernel,
        )

    @classmethod
    def from_config(
        cls, params: Mapping[str, Any], *, use_custom_kernel: bool = True
    ) -> DiffDockScoreModel:
        """
        Instantiate dynamically from upstream ``score_model/model_parameters.yml``.

        :param params: Mapping or ``ModelConfig`` loaded from ``model_parameters.yml``.
        :param use_custom_kernel: Enable custom Metal tensor-product kernels in ``e3nn-mlx``.
        :return: Initialized ``DiffDockScoreModel`` instance.
        :raises NotImplementedError: If unsupported training-only or unused architecture flags
            are enabled in ``params``.
        """
        if bool(params.get("depthwise_convolution", False)):
            raise NotImplementedError(
                "depthwise_convolution=True is not supported by DiffDockScoreModel"
            )
        if bool(params.get("include_miscellaneous_atoms", False)):
            raise NotImplementedError(
                "include_miscellaneous_atoms=True is not supported by DiffDockScoreModel"
            )
        if bool(params.get("sidechain_loss_weight", 0)) or bool(
            params.get("backbone_loss_weight", 0)
        ):
            raise NotImplementedError(
                "sidechain_pred is not used by DiffDock-L v1.1 inference"
            )
        for unsupported_flag in (
            "norm_by_sigma",
            "asyncronous_noise_schedule",
            "separate_noise_schedule",
        ):
            if bool(params.get(unsupported_flag, False)):
                raise NotImplementedError(
                    f"{unsupported_flag}=True is not supported by DiffDockScoreModel"
                )

        _, lm_dim = resolve_lm_config(params)

        return cls(
            ns=int(params["ns"]),
            nv=int(params["nv"]),
            num_conv_layers=int(params["num_conv_layers"]),
            num_prot_emb_layers=int(params.get("num_prot_emb_layers", 0)),
            sh_lmax=int(params.get("sh_lmax", 2)),
            in_lig_edge_features=int(params.get("in_lig_edge_features", IN_LIG_EDGE_FEATURES)),
            sigma_embed_dim=int(params["sigma_embed_dim"]),
            distance_embed_dim=int(params["distance_embed_dim"]),
            cross_distance_embed_dim=int(params["cross_distance_embed_dim"]),
            lig_max_radius=float(params.get("max_radius", 5.0)),
            # Upstream get_model() does not pass rec_max_radius/center_max_distance -> hardcoded 30.0
            rec_max_radius=float(params.get("rec_max_radius", 30.0)),
            cross_max_distance=float(params.get("cross_max_distance", 80.0)),
            center_max_distance=float(params.get("center_max_distance", 30.0)),
            embedding_type=str(params.get("embedding_type", "sinusoidal")),
            embedding_scale=float(params.get("embedding_scale", 1000.0)),
            lm_embedding_dim=lm_dim,
            no_torsion=bool(params.get("no_torsion", False)),
            scale_by_sigma=bool(params.get("scale_by_sigma", True)),
            norm_by_sigma=bool(params.get("norm_by_sigma", False)),
            use_second_order_repr=bool(params.get("use_second_order_repr", False)),
            batch_norm=not bool(params.get("no_batch_norm", False)),
            dynamic_max_cross=bool(params.get("dynamic_max_cross", True)),
            dropout=float(params.get("dropout", 0.0)),
            smooth_edges=bool(params.get("smooth_edges", False)),
            odd_parity=bool(params.get("odd_parity", False)),
            separate_noise_schedule=bool(params.get("separate_noise_schedule", False)),
            asyncronous_noise_schedule=bool(params.get("asyncronous_noise_schedule", False)),
            fixed_center_conv=not bool(params.get("not_fixed_center_conv", False)),
            no_aminoacid_identities=bool(params.get("no_aminoacid_identities", False)),
            differentiate_convolutions=not bool(
                params.get("no_differentiate_convolutions", False)
            ),
            tp_weights_layers=int(params.get("tp_weights_layers", 2)),
            reduce_pseudoscalars=bool(params.get("reduce_pseudoscalars", False)),
            embed_also_ligand=bool(params.get("embed_also_ligand", False)),
            use_custom_kernel=use_custom_kernel,
        )

    def _embed_receptor_static(
        self,
        rec_x: mx.array,
        rec_src: mx.array,
        rec_dst: mx.array,
        rec_dst_gather: mx.array,
        rec_vec: mx.array,
        rec_dist: mx.array,
        rec_mask: mx.array,
        n_rec: int,
    ) -> tuple[mx.array, mx.array, mx.array, mx.array]:
        """Run timestep-independent receptor embedding stack (``rec_emb_layers``)."""
        if self.no_aminoacid_identities:
            rec_x = rec_x * 0.0
        rec_node_embedded = self.rec_node_embedding(rec_x)
        rec_edge_attr = self.rec_edge_embedding(self.rec_distance_expansion(rec_dist))
        rec_edge_sh = o3.spherical_harmonics(
            self.sh_irreps, rec_vec, normalize=True, normalization="component"
        )
        rec_node_attr = rec_node_embedded
        for layer in self.rec_emb_layers:
            edge_attr_ = mx.concatenate(
                [
                    rec_edge_attr,
                    rec_node_attr[rec_dst_gather, : self.ns],
                    rec_node_attr[rec_src, : self.ns],
                ],
                axis=1,
            )
            rec_node_attr = layer.forward_single(
                rec_node_attr,
                rec_src,
                rec_dst,
                edge_attr_,
                rec_edge_sh,
                out_nodes=n_rec,
                edge_mask=rec_mask,
                receiver_attr=rec_node_attr,
            )
        return rec_node_attr, rec_edge_attr, rec_edge_sh, rec_node_embedded

    def maybe_precompute_receptor(
        self,
        rec_x: np.ndarray | mx.array,
        rec_pos: np.ndarray,
        rec_edge_index: np.ndarray,
        *,
        bucket_pad: bool = True,
    ) -> ReceptorEmbeddingCache:
        """
        Precompute timestep-independent full-receptor embeddings once per protein.

        Safe to reuse across diffusion steps only when ``all_residues_kept=True``
        (enforced automatically inside ``__call__`` and ``compiled_forward``).

        :param rec_x: Full receptor residue features concatenated with ESM-2 embeddings.
        :param rec_pos: Receptor C-alpha coordinates ``(N_rec, 3)``.
        :param rec_edge_index: Static intra-receptor edge indices ``(2, E_rec)``.
        :param bucket_pad: When ``True``, bucket-pad the cached receptor edges.
        :return: Evaluated ``ReceptorEmbeddingCache`` for reuse across steps and poses.
        """
        rec_pos_np = np.asarray(rec_pos, dtype=np.float32)
        rec_ei = np.asarray(rec_edge_index, dtype=np.int64)
        bsize = _edge_bucket_size(int(rec_ei.shape[1]), bucket_pad)
        rec_edges = pad_diffdock_edges(
            rec_ei,
            pos_receiver=rec_pos_np,
            pos_sender=rec_pos_np,
            bucket_size=bsize,
            as_mlx=True,
        )
        rec_x_mx = (
            rec_x
            if isinstance(rec_x, mx.array)
            else mx.array(np.asarray(rec_x, dtype=np.float32))
        )
        n_rec = int(rec_pos_np.shape[0])
        rec_node_attr, rec_edge_attr, rec_edge_sh, _ = self._embed_receptor_static(
            rec_x_mx,
            rec_edges.edge_src,
            rec_edges.edge_dst,
            rec_edges.edge_dst_gather,
            rec_edges.edge_vec,
            rec_edges.edge_dist,
            rec_edges.edge_mask,
            n_rec,
        )
        mx.eval(rec_node_attr, rec_edge_attr, rec_edge_sh)
        return ReceptorEmbeddingCache(
            rec_node_attr=rec_node_attr,
            rec_edge_attr=rec_edge_attr,
            rec_edge_sh=rec_edge_sh,
            rec_edges=rec_edges,
            num_residues=n_rec,
        )

    def _forward_core(
        self,
        lig_x: mx.array,
        lig_pos: mx.array,
        rec_x: mx.array,
        lig_edges: _EdgeTensors,
        rec_edges: _EdgeTensors,
        lr_edges: _EdgeTensors,
        rl_edges: _EdgeTensors,
        t_tr: mx.array,
        tr_sigma: mx.array,
        so3_score_norm: mx.array,
        torus_score_norm: mx.array,
        *,
        n_lig: int,
        n_rec: int,
        use_rec_cache: bool,
        num_graphs: int = 1,
        lig_batch: mx.array | None = None,
        cached_rec_node: mx.array | None = None,
        cached_rec_edge: mx.array | None = None,
        cached_rec_sh: mx.array | None = None,
        has_torsion: bool = False,
        tor_bonds: mx.array | None = None,
        tor_edges: _EdgeTensors | None = None,
        n_rot_bonds: int = 0,
        capture_intermediates: bool = False,
    ) -> tuple[mx.array, mx.array, mx.array] | tuple[mx.array, mx.array, mx.array, dict[str, mx.array]]:
        assert lig_edges.dist is not None and lig_edges.attr is not None
        assert rec_edges.dist is not None
        assert lr_edges.dist is not None
        intermediates: dict[str, mx.array] = {}

        # 1. Receptor embedding stack (reused strictly when uncropped & cached)
        if use_rec_cache:
            assert cached_rec_node is not None
            if num_graphs == 1:
                assert cached_rec_edge is not None
                assert cached_rec_sh is not None
                rec_node_base = cached_rec_node
                rec_edge_base = cached_rec_edge
                rec_edge_sh = cached_rec_sh
            else:
                rec_node_base = mx.tile(cached_rec_node, (num_graphs, 1))
                rec_edge_base = self.rec_edge_embedding(
                    self.rec_distance_expansion(rec_edges.dist)
                )
                rec_edge_sh = o3.spherical_harmonics(
                    self.sh_irreps, rec_edges.vec, normalize=True, normalization="component"
                )
        else:
            rec_node_base, rec_edge_base, rec_edge_sh, rec_node_embedded = (
                self._embed_receptor_static(
                    rec_x,
                    rec_edges.src,
                    rec_edges.dst,
                    rec_edges.dst_gather,
                    rec_edges.vec,
                    rec_edges.dist,
                    rec_edges.mask,
                    n_rec,
                )
            )
            if capture_intermediates:
                intermediates["rec_node_embedded"] = rec_node_embedded

        if capture_intermediates:
            intermediates["rec_post_emb_layers"] = rec_node_base

        # Timestep injection into receptor (strictly AFTER rec_emb_layers)
        graph_sigma_emb = self.timestep_emb_func(t_tr)  # (1, sigma_dim)
        rec_sigma_emb = self.rec_sigma_embedding(graph_sigma_emb)  # (1, ns)
        rec_node_attr = mx.concatenate(
            [rec_node_base[:, : self.ns] + rec_sigma_emb, rec_node_base[:, self.ns :]],
            axis=1,
        )
        rec_edge_attr = rec_edge_base + rec_sigma_emb

        # 2. Ligand embedding stack
        lig_node_sigma_emb = mx.broadcast_to(
            graph_sigma_emb, (n_lig, self.sigma_embed_dim)
        )
        lig_node_embedded = self.lig_node_embedding(
            mx.concatenate([lig_x, lig_node_sigma_emb], axis=1)
        )
        if capture_intermediates:
            intermediates["lig_node_embedded"] = lig_node_embedded

        lig_edge_sigma = mx.broadcast_to(
            graph_sigma_emb, (lig_edges.src.shape[0], self.sigma_embed_dim)
        )
        lig_edge_len_emb = self.lig_distance_expansion(lig_edges.dist)
        lig_edge_attr = self.lig_edge_embedding(
            mx.concatenate([lig_edges.attr, lig_edge_sigma, lig_edge_len_emb], axis=1)
        )
        lig_edge_sh = o3.spherical_harmonics(
            self.sh_irreps, lig_edges.vec, normalize=True, normalization="component"
        )

        lig_node_attr = lig_node_embedded
        if self.embed_also_ligand:
            for layer in self.lig_emb_layers:
                edge_attr_ = mx.concatenate(
                    [
                        lig_edge_attr,
                        lig_node_attr[lig_edges.dst_gather, : self.ns],
                        lig_node_attr[lig_edges.src, : self.ns],
                    ],
                    axis=1,
                )
                lig_node_attr = layer.forward_single(
                    lig_node_attr,
                    lig_edges.src,
                    lig_edges.dst,
                    edge_attr_,
                    lig_edge_sh,
                    out_nodes=n_lig,
                    edge_mask=lig_edges.mask,
                    receiver_attr=lig_node_attr,
                )

        if capture_intermediates:
            intermediates["lig_post_emb_layers"] = lig_node_attr

        # 3. Cross-molecular edges & unified graph interaction layers
        lr_edge_sigma = mx.broadcast_to(
            graph_sigma_emb, (lr_edges.src.shape[0], self.sigma_embed_dim)
        )
        lr_edge_attr = self.cross_edge_embedding(
            mx.concatenate(
                [lr_edge_sigma, self.cross_distance_expansion(lr_edges.dist)], axis=1
            )
        )
        lr_edge_sh = o3.spherical_harmonics(
            self.sh_irreps, lr_edges.vec, normalize=True, normalization="component"
        )
        # Reversed rl_vec is already -(rec_pos - lig_pos)
        rl_edge_sh = o3.spherical_harmonics(
            self.sh_irreps, rl_edges.vec, normalize=True, normalization="component"
        )

        n_total = n_lig + n_rec
        node_attr = mx.concatenate([lig_node_attr, rec_node_attr], axis=0)

        # Map all 4 edge groups into unified [0 .. n_total) node indexing with sink = n_total
        lig_dst_u = mx.where(lig_edges.mask > 0.5, lig_edges.dst, n_total)
        lr_src_u = lr_edges.src + n_lig
        lr_dst_u = mx.where(lr_edges.mask > 0.5, lr_edges.dst, n_total)
        rec_src_u = rec_edges.src + n_lig
        rec_dst_u = mx.where(rec_edges.mask > 0.5, rec_edges.dst + n_lig, n_total)
        rec_dst_g_u = rec_edges.dst_gather + n_lig
        rl_dst_u = mx.where(rl_edges.mask > 0.5, rl_edges.dst + n_lig, n_total)
        rl_dst_g_u = rl_edges.dst_gather + n_lig

        num_conv = len(self.conv_layers)
        for l_idx, layer in enumerate(self.conv_layers):
            g0_attr = mx.concatenate(
                [
                    lig_edge_attr,
                    node_attr[lig_edges.dst_gather, : self.ns],
                    node_attr[lig_edges.src, : self.ns],
                ],
                axis=1,
            )
            g1_attr = mx.concatenate(
                [
                    lr_edge_attr,
                    node_attr[lr_edges.dst_gather, : self.ns],
                    node_attr[lr_src_u, : self.ns],
                ],
                axis=1,
            )
            if l_idx < num_conv - 1:
                g2_attr = mx.concatenate(
                    [
                        rec_edge_attr,
                        node_attr[rec_dst_g_u, : self.ns],
                        node_attr[rec_src_u, : self.ns],
                    ],
                    axis=1,
                )
                g3_attr = mx.concatenate(
                    [
                        lr_edge_attr,
                        node_attr[rl_dst_g_u, : self.ns],
                        node_attr[rl_edges.src, : self.ns],
                    ],
                    axis=1,
                )
                if self.differentiate_convolutions:
                    node_attr = layer.forward_multigroup(
                        node_attr,
                        [
                            (lig_edges.src, lig_dst_u, g0_attr, lig_edge_sh, lig_edges.mask),
                            (lr_src_u, lr_dst_u, g1_attr, lr_edge_sh, lr_edges.mask),
                            (rec_src_u, rec_dst_u, g2_attr, rec_edge_sh, rec_edges.mask),
                            (rl_edges.src, rl_dst_u, g3_attr, rl_edge_sh, rl_edges.mask),
                        ],
                        out_nodes=n_total,
                    )
                else:
                    all_src = mx.concatenate(
                        [lig_edges.src, lr_src_u, rec_src_u, rl_edges.src], axis=0
                    )
                    all_dst = mx.concatenate(
                        [lig_dst_u, lr_dst_u, rec_dst_u, rl_dst_u], axis=0
                    )
                    all_attr = mx.concatenate([g0_attr, g1_attr, g2_attr, g3_attr], axis=0)
                    all_sh = mx.concatenate(
                        [lig_edge_sh, lr_edge_sh, rec_edge_sh, rl_edge_sh], axis=0
                    )
                    all_mask = mx.concatenate(
                        [lig_edges.mask, lr_edges.mask, rec_edges.mask, rl_edges.mask], axis=0
                    )
                    node_attr = layer.forward_single(
                        node_attr,
                        all_src,
                        all_dst,
                        all_attr,
                        all_sh,
                        out_nodes=n_total,
                        edge_mask=all_mask,
                    )
            else:
                if self.differentiate_convolutions:
                    node_attr = layer.forward_multigroup(
                        node_attr,
                        [
                            (lig_edges.src, lig_dst_u, g0_attr, lig_edge_sh, lig_edges.mask),
                            (lr_src_u, lr_dst_u, g1_attr, lr_edge_sh, lr_edges.mask),
                        ],
                        out_nodes=n_total,
                    )
                else:
                    all_src = mx.concatenate([lig_edges.src, lr_src_u], axis=0)
                    all_dst = mx.concatenate([lig_dst_u, lr_dst_u], axis=0)
                    all_attr = mx.concatenate([g0_attr, g1_attr], axis=0)
                    all_sh = mx.concatenate([lig_edge_sh, lr_edge_sh], axis=0)
                    all_mask = mx.concatenate([lig_edges.mask, lr_edges.mask], axis=0)
                    node_attr = layer.forward_single(
                        node_attr,
                        all_src,
                        all_dst,
                        all_attr,
                        all_sh,
                        out_nodes=n_total,
                        edge_mask=all_mask,
                    )

            if capture_intermediates:
                if l_idx == 0:
                    intermediates["node_post_conv_0"] = node_attr
                if l_idx == num_conv - 1:
                    intermediates["node_post_conv_last"] = node_attr

        lig_node_attr = node_attr[:n_lig]

        # 4 & 5. Translation, rotation & torsion score readouts
        tr_pred, rot_pred, tor_pred = self._run_score_readout(
            lig_node_attr,
            lig_pos,
            lig_node_sigma_emb,
            graph_sigma_emb,
            tr_sigma,
            so3_score_norm,
            torus_score_norm,
            n_lig=n_lig,
            num_graphs=num_graphs,
            lig_batch=lig_batch,
            has_torsion=has_torsion,
            tor_bonds=tor_bonds,
            tor_edges=tor_edges,
            n_rot_bonds=n_rot_bonds,
            intermediates=intermediates if capture_intermediates else None,
        )

        if capture_intermediates:
            return tr_pred, rot_pred, tor_pred, intermediates
        return tr_pred, rot_pred, tor_pred

    def _unpack_inputs(
        self, inputs: ScoreModelInputs
    ) -> tuple[tuple[mx.array, ...], tuple[int, int, int, int, bool, bool]]:
        num_graphs = int(inputs.num_graphs)
        if num_graphs < 1:
            raise ValueError(f"num_graphs must be >= 1, got {num_graphs}")
        n_lig = int(inputs.lig_pos.shape[0])
        n_rec = int(inputs.rec_pos.shape[0])
        n_rot_bonds = int(inputs.tor_bonds.shape[1])
        use_rec_cache = bool(
            inputs.all_residues_kept
            and inputs.rec_cache is not None
            and inputs.rec_cache.num_residues * num_graphs == n_rec
        )
        has_torsion = (
            (not self.no_torsion)
            and (n_rot_bonds > 0)
            and (inputs.tor_edges is not None)
        )

        base_tensors: list[mx.array] = [inputs.lig_x, inputs.lig_pos, inputs.rec_x]
        base_tensors.extend(_pack_edges(inputs.lig_edges, include_attr=True))
        base_tensors.extend(_pack_edges(inputs.rec_edges))
        base_tensors.extend(_pack_edges(inputs.lr_edges))
        base_tensors.extend(_pack_edges(inputs.rl_edges, include_dist=False))
        base_tensors.extend(
            [
                mx.array([inputs.t_tr], dtype=mx.float32),
                mx.array(inputs.tr_sigma, dtype=mx.float32),
                mx.array(inputs.so3_score_norm, dtype=mx.float32),
                mx.array(inputs.torus_score_norm, dtype=mx.float32),
            ]
        )
        if use_rec_cache:
            assert inputs.rec_cache is not None
            if num_graphs == 1:
                base_tensors.extend(
                    [
                        inputs.rec_cache.rec_node_attr,
                        inputs.rec_cache.rec_edge_attr,
                        inputs.rec_cache.rec_edge_sh,
                    ]
                )
            else:
                base_tensors.append(inputs.rec_cache.rec_node_attr)
        if has_torsion:
            assert inputs.tor_edges is not None
            base_tensors.append(inputs.tor_bonds)
            base_tensors.extend(_pack_edges(inputs.tor_edges))
        if num_graphs > 1:
            base_tensors.append(
                validate_lig_batch(inputs.lig_batch, num_graphs=num_graphs, n_lig=n_lig)
            )
        return tuple(base_tensors), (
            num_graphs,
            n_lig,
            n_rec,
            n_rot_bonds,
            use_rec_cache,
            has_torsion,
        )

    def _dispatch_flat(
        self,
        flat_args: tuple[mx.array, ...],
        meta: tuple[int, int, int, int, bool, bool],
        *,
        capture_intermediates: bool = False,
    ):
        num_graphs, n_lig, n_rec, n_rot_bonds, use_rec_cache, has_torsion = meta
        lig_x, lig_pos, rec_x = flat_args[0], flat_args[1], flat_args[2]
        lig_edges, cursor = _unpack_edges(flat_args, 3, include_attr=True)
        rec_edges, cursor = _unpack_edges(flat_args, cursor)
        lr_edges, cursor = _unpack_edges(flat_args, cursor)
        rl_edges, cursor = _unpack_edges(flat_args, cursor, include_dist=False)
        t_tr, tr_sigma, so3_score_norm, torus_score_norm = flat_args[cursor : cursor + 4]
        cursor += 4

        if use_rec_cache:
            if num_graphs == 1:
                cached_rec_node, cached_rec_edge, cached_rec_sh = flat_args[
                    cursor : cursor + 3
                ]
                cursor += 3
            else:
                cached_rec_node = flat_args[cursor]
                cached_rec_edge = cached_rec_sh = None
                cursor += 1
        else:
            cached_rec_node = cached_rec_edge = cached_rec_sh = None

        if has_torsion:
            tor_bonds: mx.array | None = flat_args[cursor]
            tor_edges: _EdgeTensors | None
            tor_edges, cursor = _unpack_edges(flat_args, cursor + 1)
        else:
            tor_bonds = None
            tor_edges = None

        lig_batch = flat_args[cursor] if num_graphs > 1 else None

        return self._forward_core(
            lig_x,
            lig_pos,
            rec_x,
            lig_edges,
            rec_edges,
            lr_edges,
            rl_edges,
            t_tr,
            tr_sigma,
            so3_score_norm,
            torus_score_norm,
            n_lig=n_lig,
            n_rec=n_rec,
            use_rec_cache=use_rec_cache,
            num_graphs=num_graphs,
            lig_batch=lig_batch,
            cached_rec_node=cached_rec_node,
            cached_rec_edge=cached_rec_edge,
            cached_rec_sh=cached_rec_sh,
            has_torsion=has_torsion,
            tor_bonds=tor_bonds,
            tor_edges=tor_edges,
            n_rot_bonds=n_rot_bonds,
            capture_intermediates=capture_intermediates,
        )

    def __call__(
        self, inputs: ScoreModelInputs, *, return_intermediates: bool = False
    ):
        """
        Run an eager forward pass returning ``(tr_score, rot_score, tor_score)``.

        :param inputs: Bucket-padded ``ScoreModelInputs`` for ``B >= 1`` poses.
        :param return_intermediates: When ``True``, append a dict of intermediate tensors.
        :return: Tuple ``(tr_score, rot_score, tor_score)`` of shapes ``(B, 3)``, ``(B, 3)``,
            and ``(B * K,)`` (or 4-tuple including intermediates when requested).
        """
        flat_args, meta = self._unpack_inputs(inputs)
        return self._dispatch_flat(
            flat_args, meta, capture_intermediates=return_intermediates
        )

    def compiled_forward(
        self, inputs: ScoreModelInputs
    ) -> tuple[mx.array, mx.array, mx.array]:
        """
        Run an ``mx.compile``-accelerated forward pass on bucket-padded ``ScoreModelInputs``.

        Falls back to eager :meth:`__call__` when ``self.training`` is ``True`` so
        BatchNorm running statistics and Dropout RNG state execute accurately.

        :param inputs: Bucket-padded ``ScoreModelInputs`` for ``B >= 1`` poses.
        :return: Tuple ``(tr_score, rot_score, tor_score)`` of shapes ``(B, 3)``, ``(B, 3)``,
            and ``(B * K,)`` (or ``(0,)`` when rigid).
        """
        if self.training:
            return self(inputs)
        flat_args, meta = self._unpack_inputs(inputs)
        return self._run_compiled_forward(flat_args, meta)


__all__ = [
    "DiffDockScoreModel",
    "ReceptorEmbeddingCache",
    "ScoreModelInputs",
    "prepare_score_inputs",
    "prepare_score_inputs_batch",
    "prepare_score_inputs_from_graph",
]
