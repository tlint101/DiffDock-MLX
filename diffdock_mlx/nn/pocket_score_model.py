"""DiffDock-Pocket / RLDiff all-atom SE(3)-equivariant score model.

Pure-MLX port of ``.ref/DiffDock-Pocket/models/all_atom_score_model.py:TensorProductScoreModel``
for rigid pocket-targeted docking (e.g. OPIG ``DD_Pocket_RL_score_model.pt`` with
``ns=60, nv=10, num_conv_layers=6, sh_lmax=1, use_old_atom_encoder=False``) and
legacy ``OldAtomEncoder`` checkpoints.

Runtime zero-PyTorch guarantee: this module never imports ``torch`` or ``torch_geometric``.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import mlx.core as mx
import numpy as np
from e3nn_mlx import o3
from mlx import nn

from diffdock_mlx.featurization.graph import AllAtomScoreStepGraph, PaddedEdges
from diffdock_mlx.featurization.ligand import LigandData
from diffdock_mlx.nn._mixins import (
    _AllAtomBackboneMixin,
    _collate_all_atom_graphs,
    _CompiledModelMixin,
    _EdgeTensors,
    _pack_all_atom_edges,
    _pack_edges,
    _pad_all_atom_edges,
    _prepare_torsion_edges,
    _resolve_rec_x,
    _ScoreReadoutMixin,
    _unpack_all_atom_edges,
    _unpack_edges,
)
from diffdock_mlx.nn.equivariant import (
    IN_LIG_EDGE_FEATURES,
    OldTensorProductConvLayer,
    get_timestep_embedding,
    resolve_lm_config,
    validate_lig_batch,
)

ScoreNormOverride = (
    tuple[float | None, float | None] | Mapping[str, float | None] | float | None
)


@dataclass
class AllAtomScoreModelInputs:
    """
    Pure-MLX bucket-padded inputs for a single ``DiffDockAllAtomScoreModel`` step.

    :ivar lig_x: Ligand categorical node features of shape ``(N_lig, F_lig)``.
    :ivar lig_pos: Ligand heavy-atom 3D coordinates of shape ``(N_lig, 3)``.
    :ivar rec_x: Receptor residue features concatenated with ESM-2 embeddings of shape
        ``(N_rec, F_rec)``.
    :ivar atom_x: Receptor heavy-atom (and kept HETATM) categorical features of shape
        ``(N_atom, 4)``.
    :ivar lig_edges: Bucket-padded intra-ligand edges (covalent + dynamic radius).
    :ivar rec_edges: Bucket-padded intra-receptor C-alpha edges.
    :ivar atom_edges: Bucket-padded intra-receptor heavy-atom k-NN edges.
    :ivar lr_edges: Bucket-padded ligand-to-receptor cross edges ``[lig_dst, rec_src]``.
    :ivar la_edges: Bucket-padded ligand-to-atom cross edges ``[lig_dst, atom_src]``
        (may contain zero real edges at high noise).
    :ivar ar_edges: Bucket-padded atom-to-residue edges ``[atom_dst, rec_src]``.
    :ivar tor_bonds: Directed rotatable ligand bond atom pairs of shape ``(2, K)``.
    :ivar tor_edges: Bucket-padded torsion readout edges ``[bond_dst, lig_src]``, or
        ``None`` for rigid ligands (``K == 0``).
    :ivar t_tr: Translation diffusion time in ``[0, 1]``.
    :ivar tr_sigma: Translation noise level ``sigma_tr``.
    :ivar so3_score_norm: Precomputed Pocket IGSO(3) expected score norm for ``rot_sigma``.
    :ivar torus_score_norm: Precomputed wrapped-normal torus expected score norm for ``tor_sigma``.
    :ivar num_graphs: Number of disjoint poses packed in the super-graph (``B >= 1``).
    :ivar lig_batch: Optional ``(N_lig,)`` int32 pose-index mapping when ``num_graphs > 1``.
    """

    lig_x: mx.array
    lig_pos: mx.array
    rec_x: mx.array
    atom_x: mx.array
    lig_edges: PaddedEdges
    rec_edges: PaddedEdges
    atom_edges: PaddedEdges
    lr_edges: PaddedEdges
    la_edges: PaddedEdges
    ar_edges: PaddedEdges
    tor_bonds: mx.array
    tor_edges: PaddedEdges | None
    t_tr: float
    tr_sigma: float
    so3_score_norm: float
    torus_score_norm: float
    num_graphs: int = 1
    lig_batch: mx.array | None = None


def _parse_score_norm_override(
    override_score_norm: ScoreNormOverride,
) -> tuple[float | None, float | None]:
    """
    Parse an optional ``override_score_norm`` into ``(so3_override, torus_override)``.

    :param override_score_norm: ``None``, a scalar float overriding ``so3_score_norm``,
        a 2-element sequence ``(so3_norm, torus_norm)``, or a mapping with keys
        ``"so3"``/``"so3_score_norm"``/``"rot"`` and/or ``"torus"``/``"torus_score_norm"``/``"tor"``.
    :return: Pair ``(so3_override, torus_override)`` of optional floats.
    :raises ValueError: If a sequence override does not have length 2 or mapping keys are unknown.
    :raises TypeError: If ``override_score_norm`` has an unsupported type.
    """
    if override_score_norm is None:
        return None, None
    if isinstance(override_score_norm, (int, float, np.floating, np.integer)) and not isinstance(
        override_score_norm, bool
    ):
        return float(override_score_norm), None
    if isinstance(override_score_norm, Mapping):
        valid_so3_keys = ("so3", "so3_score_norm", "rot")
        valid_tor_keys = ("torus", "torus_score_norm", "tor")
        unknown = set(override_score_norm.keys()) - set(valid_so3_keys) - set(valid_tor_keys)
        if unknown:
            raise ValueError(
                f"Unknown keys in override_score_norm: {sorted(unknown)!r}"
            )
        so3_ov: float | None = None
        for k in valid_so3_keys:
            if override_score_norm.get(k) is not None:
                so3_ov = float(override_score_norm[k])  # type: ignore[arg-type]
                break
        tor_ov: float | None = None
        for k in valid_tor_keys:
            if override_score_norm.get(k) is not None:
                tor_ov = float(override_score_norm[k])  # type: ignore[arg-type]
                break
        return so3_ov, tor_ov
    if isinstance(override_score_norm, Sequence) and not isinstance(
        override_score_norm, (str, bytes)
    ):
        if len(override_score_norm) != 2:
            raise ValueError(
                "Sequence override_score_norm must have length 2: (so3_score_norm, torus_score_norm)"
            )
        raw_so3, raw_tor = override_score_norm[0], override_score_norm[1]
        return (
            None if raw_so3 is None else float(raw_so3),
            None if raw_tor is None else float(raw_tor),
        )
    raise TypeError(
        f"Unsupported override_score_norm type: {type(override_score_norm).__name__}"
    )


def _resolve_pocket_score_norms(
    rot_sigma: float,
    tor_sigma: float,
    so3_score_norm: float | None,
    torus_score_norm: float | None,
    override_score_norm: ScoreNormOverride = None,
) -> tuple[float, float]:
    """
    Resolve Pocket IGSO(3) and wrapped-normal torus score norms with override support.

    Uses :func:`diffdock_mlx.diffusion.so3.pocket_so3_score_norm` (``exp(-l*(l+1)*eps**2)``,
    no ``0.5`` factor) rather than the blind DiffDock-L table.

    :param rot_sigma: Rotation noise level ``sigma_rot``.
    :param tor_sigma: Torsion noise level ``sigma_tor``.
    :param so3_score_norm: Optional precomputed Pocket IGSO(3) expected score norm.
    :param torus_score_norm: Optional precomputed torus expected score norm.
    :param override_score_norm: Optional explicit override (takes precedence over both
        lookup tables and positional ``so3_score_norm`` / ``torus_score_norm``).
    :return: Tuple ``(so3_score_norm, torus_score_norm)`` as Python floats.
    """
    ov_so3, ov_tor = _parse_score_norm_override(override_score_norm)
    eff_so3 = ov_so3 if ov_so3 is not None else so3_score_norm
    eff_tor = ov_tor if ov_tor is not None else torus_score_norm

    if eff_so3 is None:
        from diffdock_mlx.diffusion.so3 import pocket_so3_score_norm

        so3_sn = float(np.asarray(pocket_so3_score_norm(float(rot_sigma))).reshape(-1)[0])
    else:
        so3_sn = float(eff_so3)

    if eff_tor is None:
        from diffdock_mlx.diffusion import torus

        torus_sn = float(np.asarray(torus.score_norm(float(tor_sigma))).reshape(-1)[0])
    else:
        torus_sn = float(eff_tor)

    return so3_sn, torus_sn


def prepare_all_atom_score_inputs(
    *,
    lig_x: np.ndarray,
    lig_pos: np.ndarray,
    rec_x: np.ndarray,
    rec_pos: np.ndarray,
    atom_x: np.ndarray,
    atom_pos: np.ndarray,
    lig_edge_index: np.ndarray,
    lig_edge_attr: np.ndarray,
    rec_edge_index: np.ndarray,
    atom_edge_index: np.ndarray,
    lr_edge_index: np.ndarray,
    la_edge_index: np.ndarray,
    ar_edge_index: np.ndarray,
    tor_bonds: np.ndarray,
    tor_edge_index: np.ndarray,
    tor_bond_pos: np.ndarray | None = None,
    t_tr: float,
    t_rot: float = 0.0,
    t_tor: float = 0.0,
    tr_sigma: float,
    rot_sigma: float | None = None,
    tor_sigma: float | None = None,
    so3_score_norm: float | None = None,
    torus_score_norm: float | None = None,
    override_score_norm: ScoreNormOverride = None,
    bucket_pad: bool = True,
    num_graphs: int = 1,
    lig_batch: mx.array | None = None,
) -> AllAtomScoreModelInputs:
    """
    Eagerly convert raw NumPy all-atom graph arrays into bucket-padded ``AllAtomScoreModelInputs``.

    All bucket sizing and neighbor edge padding occur on CPU strictly outside ``mx.compile``.
    When ``so3_score_norm`` is omitted, uses the dedicated DiffDock-Pocket IGSO(3) lookup
    table (:func:`diffdock_mlx.diffusion.so3.pocket_so3_score_norm`).

    :param lig_x: Ligand node features ``(N_lig, F_lig)``.
    :param lig_pos: Ligand 3D coordinates ``(N_lig, 3)``.
    :param rec_x: Receptor residue features concatenated with ESM-2 embeddings ``(N_rec, F_rec)``.
    :param rec_pos: Receptor C-alpha coordinates ``(N_rec, 3)``.
    :param atom_x: Receptor heavy-atom (and kept HETATM) features ``(N_atom, 4)``.
    :param atom_pos: Receptor heavy-atom coordinates ``(N_atom, 3)``.
    :param lig_edge_index: Intra-ligand edge indices ``(2, E_lig)``.
    :param lig_edge_attr: Intra-ligand edge attributes ``(E_lig, F_edge)``.
    :param rec_edge_index: Intra-receptor C-alpha edge indices ``(2, E_rec)``.
    :param atom_edge_index: Intra-receptor heavy-atom k-NN edge indices ``(2, E_atom)``.
    :param lr_edge_index: Ligand-to-receptor ``[lig_dst, rec_src]`` edge indices ``(2, E_lr)``.
    :param la_edge_index: Ligand-to-atom ``[lig_dst, atom_src]`` edge indices ``(2, E_la)``.
    :param ar_edge_index: Atom-to-residue ``[atom_dst, rec_src]`` edge indices ``(2, E_ar)``.
    :param tor_bonds: Rotatable ligand bond atom pairs ``(2, K)``.
    :param tor_edge_index: Torsion readout ``[bond_dst, lig_src]`` edge indices ``(2, E_tor)``.
    :param tor_bond_pos: Optional precomputed rotatable-bond midpoint coordinates ``(K, 3)``;
        computed from ``lig_pos`` and ``tor_bonds`` when ``None``.
    :param t_tr: Translation diffusion time in ``[0, 1]``.
    :param t_rot: Ignored signature-parity parameter (only ``t_tr`` is embedded).
    :param t_tor: Ignored signature-parity parameter (only ``t_tr`` is embedded).
    :param tr_sigma: Translation noise level ``sigma_tr``.
    :param rot_sigma: Optional rotation noise level used to compute ``pocket_so3_score_norm``
        if ``so3_score_norm`` and ``override_score_norm`` are omitted.
    :param tor_sigma: Optional torsion noise level used to compute ``torus.score_norm``
        if ``torus_score_norm`` and ``override_score_norm`` are omitted.
    :param so3_score_norm: Optional precomputed Pocket IGSO(3) expected score norm.
    :param torus_score_norm: Optional precomputed wrapped-normal torus expected score norm.
    :param override_score_norm: Optional deterministic override (scalar SO(3) norm,
        ``(so3_norm, torus_norm)`` tuple, or ``{"so3": ..., "torus": ...}`` mapping).
    :param bucket_pad: When ``True``, pad edge arrays to fixed buckets for ``mx.compile``.
    :param num_graphs: Number of disjoint poses packed in the super-graph.
    :param lig_batch: Optional ``(N_lig,)`` int32 pose-index mapping when ``num_graphs > 1``.
    :return: Populated :class:`AllAtomScoreModelInputs` ready for :class:`DiffDockAllAtomScoreModel`.
    :raises ValueError: If ``num_graphs <= 0`` or ``tor_bond_pos`` has an invalid shape.
    """
    del t_rot, t_tor
    n_graphs = int(num_graphs)
    if n_graphs <= 0:
        raise ValueError(f"num_graphs must be positive, got {num_graphs}")

    lig_pos_np = np.asarray(lig_pos, dtype=np.float32)
    rec_pos_np = np.asarray(rec_pos, dtype=np.float32)
    atom_pos_np = np.asarray(atom_pos, dtype=np.float32)

    tor_b, tor_edges = _prepare_torsion_edges(
        lig_pos_np,
        tor_bonds,
        tor_edge_index,
        tor_bond_pos,
        bucket_pad=bucket_pad,
    )
    lig_edges, rec_edges, atom_edges, lr_edges, la_edges, ar_edges = _pad_all_atom_edges(
        lig_pos_np=lig_pos_np,
        rec_pos_np=rec_pos_np,
        atom_pos_np=atom_pos_np,
        lig_edge_index=lig_edge_index,
        lig_edge_attr=lig_edge_attr,
        rec_edge_index=rec_edge_index,
        atom_edge_index=atom_edge_index,
        lr_edge_index=lr_edge_index,
        la_edge_index=la_edge_index,
        ar_edge_index=ar_edge_index,
        bucket_pad=bucket_pad,
    )

    so3_sn, torus_sn = _resolve_pocket_score_norms(
        rot_sigma=float(rot_sigma if rot_sigma is not None else 1.0),
        tor_sigma=float(tor_sigma if tor_sigma is not None else 1.0),
        so3_score_norm=so3_score_norm,
        torus_score_norm=torus_score_norm,
        override_score_norm=override_score_norm,
    )

    return AllAtomScoreModelInputs(
        lig_x=mx.array(np.asarray(lig_x, dtype=np.float32)),
        lig_pos=mx.array(lig_pos_np),
        rec_x=mx.array(np.asarray(rec_x, dtype=np.float32)),
        atom_x=mx.array(np.asarray(atom_x, dtype=np.float32)),
        lig_edges=lig_edges,
        rec_edges=rec_edges,
        atom_edges=atom_edges,
        lr_edges=lr_edges,
        la_edges=la_edges,
        ar_edges=ar_edges,
        tor_bonds=mx.array(tor_b),
        tor_edges=tor_edges,
        t_tr=float(t_tr),
        tr_sigma=float(tr_sigma),
        so3_score_norm=so3_sn,
        torus_score_norm=torus_sn,
        num_graphs=n_graphs,
        lig_batch=lig_batch,
    )


def prepare_all_atom_score_inputs_from_graph(
    step_graph: AllAtomScoreStepGraph,
    ligand: LigandData,
    esm_embeddings: np.ndarray | None = None,
    *,
    t_tr: float,
    t_rot: float = 0.0,
    t_tor: float = 0.0,
    tr_sigma: float,
    rot_sigma: float,
    tor_sigma: float,
    so3_score_norm: float | None = None,
    torus_score_norm: float | None = None,
    override_score_norm: ScoreNormOverride = None,
    full_rec_x: np.ndarray | None = None,
    bucket_pad: bool = True,
) -> AllAtomScoreModelInputs:
    """
    Build ``AllAtomScoreModelInputs`` directly from an ``AllAtomScoreStepGraph`` and ``LigandData``.

    :param step_graph: Eagerly constructed :class:`AllAtomScoreStepGraph` for one pose.
    :param ligand: Featurized ``LigandData`` providing ligand node features.
    :param esm_embeddings: Optional pocket/receptor ESM-2 embeddings ``(N_rec, 1280)``.
    :param t_tr: Translation diffusion time in ``[0, 1]``.
    :param t_rot: Ignored signature-parity parameter (only ``t_tr`` is embedded).
    :param t_tor: Ignored signature-parity parameter (only ``t_tr`` is embedded).
    :param tr_sigma: Translation noise level ``sigma_tr``.
    :param rot_sigma: Rotation noise level ``sigma_rot``.
    :param tor_sigma: Torsion noise level ``sigma_tor``.
    :param so3_score_norm: Optional precomputed Pocket IGSO(3) score norm.
    :param torus_score_norm: Optional precomputed torus score norm.
    :param override_score_norm: Optional explicit override for deterministic testing.
    :param full_rec_x: Optional pre-concatenated ``[residue_features, esm_embeddings]`` array.
    :param bucket_pad: When ``True``, pad edge arrays to fixed buckets for ``mx.compile``.
    :return: Bucket-padded :class:`AllAtomScoreModelInputs` for a single pose.
    :raises ValueError: If neither ``esm_embeddings`` nor ``full_rec_x`` is provided.
    """
    del t_rot, t_tor
    rec_x = _resolve_rec_x(
        step_graph, full_rec_x=full_rec_x, esm_embeddings=esm_embeddings
    )
    return prepare_all_atom_score_inputs(
        lig_x=ligand.atom_features,
        lig_pos=step_graph.lig_pos,
        rec_x=rec_x,
        rec_pos=step_graph.rec_pos,
        atom_x=step_graph.atom_features,
        atom_pos=step_graph.atom_pos,
        lig_edge_index=step_graph.lig_edge_index,
        lig_edge_attr=step_graph.lig_edge_attr,
        rec_edge_index=step_graph.rec_edge_index,
        atom_edge_index=step_graph.atom_edge_index,
        lr_edge_index=step_graph.lr_edge_index,
        la_edge_index=step_graph.la_edge_index,
        ar_edge_index=step_graph.ar_edge_index,
        tor_bonds=step_graph.tor_bonds,
        tor_edge_index=step_graph.tor_edge_index,
        tor_bond_pos=step_graph.tor_bond_pos,
        t_tr=t_tr,
        tr_sigma=tr_sigma,
        rot_sigma=rot_sigma,
        tor_sigma=tor_sigma,
        so3_score_norm=so3_score_norm,
        torus_score_norm=torus_score_norm,
        override_score_norm=override_score_norm,
        bucket_pad=bucket_pad,
    )


def prepare_all_atom_score_inputs_batch(
    step_graphs: Sequence[AllAtomScoreStepGraph],
    ligand: LigandData,
    esm_embeddings: np.ndarray | None = None,
    *,
    t_tr: float,
    t_rot: float = 0.0,
    t_tor: float = 0.0,
    tr_sigma: float,
    rot_sigma: float,
    tor_sigma: float,
    so3_score_norm: float | None = None,
    torus_score_norm: float | None = None,
    override_score_norm: ScoreNormOverride = None,
    full_rec_x: np.ndarray | None = None,
    bucket_pad: bool = True,
) -> AllAtomScoreModelInputs:
    """
    Build disjoint batched ``AllAtomScoreModelInputs`` for ``B`` poses evaluated in parallel.

    :param step_graphs: Non-empty sequence of :class:`AllAtomScoreStepGraph` objects
        sharing the same ligand.
    :param ligand: Featurized ``LigandData`` providing ligand node features.
    :param esm_embeddings: Optional pocket/receptor ESM-2 embeddings ``(N_rec, 1280)``.
    :param t_tr: Translation diffusion time in ``[0, 1]``.
    :param t_rot: Ignored signature-parity parameter (only ``t_tr`` is embedded).
    :param t_tor: Ignored signature-parity parameter (only ``t_tr`` is embedded).
    :param tr_sigma: Translation noise level ``sigma_tr``.
    :param rot_sigma: Rotation noise level ``sigma_rot``.
    :param tor_sigma: Torsion noise level ``sigma_tor``.
    :param so3_score_norm: Optional precomputed Pocket IGSO(3) score norm.
    :param torus_score_norm: Optional precomputed torus score norm.
    :param override_score_norm: Optional explicit override for deterministic testing.
    :param full_rec_x: Optional pre-concatenated ``[residue_features, esm_embeddings]`` array.
    :param bucket_pad: When ``True``, pad batched edge arrays once to fixed buckets.
    :return: Batched :class:`AllAtomScoreModelInputs` with ``num_graphs = len(step_graphs)``.
    :raises ValueError: If ``step_graphs`` is empty, atom/torsion counts or ``tor_bond_pos``
        shapes differ across poses, or neither ``esm_embeddings`` nor ``full_rec_x`` is provided.
    """
    del t_rot, t_tor
    num_graphs = len(step_graphs)
    if num_graphs == 0:
        raise ValueError("step_graphs must be non-empty")
    if num_graphs == 1:
        return prepare_all_atom_score_inputs_from_graph(
            step_graphs[0],
            ligand,
            esm_embeddings,
            t_tr=t_tr,
            tr_sigma=tr_sigma,
            rot_sigma=rot_sigma,
            tor_sigma=tor_sigma,
            so3_score_norm=so3_score_norm,
            torus_score_norm=torus_score_norm,
            override_score_norm=override_score_norm,
            full_rec_x=full_rec_x,
            bucket_pad=bucket_pad,
        )

    batch = _collate_all_atom_graphs(
        step_graphs,
        ligand,
        esm_embeddings=esm_embeddings,
        full_rec_x=full_rec_x,
        include_torsion=True,
    )
    assert batch.tor_bonds is not None and batch.tor_edge_index is not None
    return prepare_all_atom_score_inputs(
        lig_x=batch.lig_x,
        lig_pos=batch.lig_pos,
        rec_x=batch.rec_x,
        rec_pos=batch.rec_pos,
        atom_x=batch.atom_x,
        atom_pos=batch.atom_pos,
        lig_edge_index=batch.lig_edge_index,
        lig_edge_attr=batch.lig_edge_attr,
        rec_edge_index=batch.rec_edge_index,
        atom_edge_index=batch.atom_edge_index,
        lr_edge_index=batch.lr_edge_index,
        la_edge_index=batch.la_edge_index,
        ar_edge_index=batch.ar_edge_index,
        tor_bonds=batch.tor_bonds,
        tor_edge_index=batch.tor_edge_index,
        tor_bond_pos=batch.tor_bond_pos,
        t_tr=t_tr,
        tr_sigma=tr_sigma,
        rot_sigma=rot_sigma,
        tor_sigma=tor_sigma,
        so3_score_norm=so3_score_norm,
        torus_score_norm=torus_score_norm,
        override_score_norm=override_score_norm,
        bucket_pad=bucket_pad,
        num_graphs=num_graphs,
        lig_batch=batch.lig_batch,
    )


class DiffDockAllAtomScoreModel(
    _AllAtomBackboneMixin, _ScoreReadoutMixin, _CompiledModelMixin, nn.Module
):
    """Pure-MLX DiffDock-Pocket / RLDiff all-atom rigid score model.

    Exact pure-MLX port of ``DiffDock-Pocket/models/all_atom_score_model.py`` for rigid
    pocket docking (zero PyTorch imports). Instantiates all ``9 * num_conv_layers``
    heterogeneous message-passing layers for ``strict=True`` weight loading while
    skipping unused receptor/atom convolutions on the final layer and omitting dead
    flexible-sidechain readout modules (``517`` rigid learned tensors for
    ``DD_Pocket_RL_score_model.pt``).

    :ivar ns: Scalar hidden channel width (``0e`` and ``0o`` multiplicities).
    :ivar nv: Vector hidden channel width (``1o`` and ``1e`` multiplicities).
    :ivar num_conv_layers: Number of heterogeneous 9-way message-passing blocks.
    :ivar sh_lmax: Maximum spherical harmonic degree (``1`` enables ``FasterTensorProduct``).
    :ivar faster: Whether ``FasterTensorProduct`` is active in ``conv_layers`` and ``final_conv``.
    :ivar flexible_sidechains: Always ``False`` (rigid pocket scope).
    """

    def __init__(
        self,
        *,
        ns: int = 60,
        nv: int = 10,
        num_conv_layers: int = 6,
        sh_lmax: int = 1,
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
        lm_embedding_type: str | None = "esm",
        lm_embedding_dim: int = 1280,
        use_old_atom_encoder: bool = False,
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
        flexible_sidechains: bool = False,
        use_custom_kernel: bool = True,
    ) -> None:
        """
        Initialize a rigid ``DiffDockAllAtomScoreModel``.

        :param ns: Scalar hidden channel width (default ``60`` for OPIG RLDiff).
        :param nv: Vector hidden channel width (default ``10`` for OPIG RLDiff).
        :param num_conv_layers: Number of 9-way message-passing blocks (default ``6``).
        :param sh_lmax: Maximum spherical harmonic degree (default ``1``).
        :param in_lig_edge_features: Ligand covalent bond feature dimension (default ``4``).
        :param sigma_embed_dim: Sinusoidal timestep embedding width (default ``64``).
        :param distance_embed_dim: Intra-graph distance RBF width (default ``64``).
        :param cross_distance_embed_dim: Cross-graph distance RBF width (default ``64``).
        :param lig_max_radius: Ligand / atom RBF maximum distance in Ångströms (default ``5.0``).
        :param rec_max_radius: Receptor / atom-residue RBF maximum distance in Ångströms
            (default ``30.0``; corresponds to ``ModelConfig.rec_distance_expansion_max``).
        :param cross_max_distance: Cross-edge RBF maximum distance in Ångströms (default ``80.0``).
        :param center_max_distance: Center readout RBF maximum distance in Ångströms (default ``30.0``).
        :param embedding_type: Timestep embedding type (``"sinusoidal"``).
        :param embedding_scale: Sinusoidal timestep scale multiplier (default ``1000.0``).
        :param lm_embedding_type: Language-model embedding mode (``"esm"``, ``"precomputed"``, or ``None``).
        :param lm_embedding_dim: Language-model embedding width (default ``1280``).
        :param use_old_atom_encoder: Use legacy :class:`OldAtomEncoder` when ``True``, or
            :class:`AtomEncoder` when ``False`` (default ``False`` for OPIG RLDiff).
        :param no_torsion: Disable torsion readout head when ``True``.
        :param scale_by_sigma: Scale translation, rotation, and torsion scores by diffusion
            noise schedules / score norms (default ``True``).
        :param norm_by_sigma: Unsupported legacy normalization flag (must be ``False``).
        :param use_second_order_repr: Include ``l = 2`` node irreps when ``True``.
        :param batch_norm: Enable ``EquivariantBatchNorm`` in conv layers (default ``True``).
        :param dynamic_max_cross: Accepted for config-signature parity (ignored here;
            applied during graph construction).
        :param dropout: Dropout probability inside MLPs.
        :param smooth_edges: Unsupported smooth edge weighting flag (must be ``False``).
        :param odd_parity: Restrict readout heads to odd parity when ``True``.
        :param separate_noise_schedule: Unsupported separate schedule flag (must be ``False``).
        :param asyncronous_noise_schedule: Unsupported asynchronous schedule flag (must be ``False``).
        :param fixed_center_conv: Use receiver ligand atom scalars in ``final_conv`` edge MLP
            (default ``True`` matching ``not_fixed_center_conv: false``).
        :param no_aminoacid_identities: Zero out receptor residue inputs when ``True``.
        :param flexible_sidechains: Flexible sidechain diffusion is unsupported at runtime;
            passing ``True`` raises ``NotImplementedError``.
        :param use_custom_kernel: Enable custom Metal tensor-product kernels in ``e3nn-mlx``
            for ``o3.TensorProduct`` layers (e.g. ``tor_bond_conv`` and ``final_tp_tor``).
        :raises NotImplementedError: If ``flexible_sidechains``, ``smooth_edges``,
            ``norm_by_sigma``, ``separate_noise_schedule``, or ``asyncronous_noise_schedule``
            is ``True``.
        """
        super().__init__()
        if flexible_sidechains:
            raise NotImplementedError(
                "flexible_sidechains=True is not supported by DiffDockAllAtomScoreModel "
                "(rigid pocket docking only)."
            )
        if smooth_edges:
            raise NotImplementedError(
                "smooth_edges=True is not supported by DiffDockAllAtomScoreModel."
            )
        if norm_by_sigma:
            raise NotImplementedError(
                "norm_by_sigma=True is not supported by DiffDockAllAtomScoreModel."
            )
        if separate_noise_schedule:
            raise NotImplementedError(
                "separate_noise_schedule=True is not supported by DiffDockAllAtomScoreModel."
            )
        if asyncronous_noise_schedule:
            raise NotImplementedError(
                "asyncronous_noise_schedule=True is not supported by DiffDockAllAtomScoreModel."
            )
        if int(num_conv_layers) < 1:
            raise ValueError(f"num_conv_layers must be >= 1, got {num_conv_layers}")

        self.ns = int(ns)
        self.nv = int(nv)
        self.num_conv_layers = int(num_conv_layers)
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
        self.no_aminoacid_identities = bool(no_aminoacid_identities)
        self.lm_embedding_type = (
            None
            if (self.no_aminoacid_identities or lm_embedding_type is False)
            else lm_embedding_type
        )
        self.lm_embedding_dim = (
            int(lm_embedding_dim) if self.lm_embedding_type is not None else 0
        )
        self.use_old_atom_encoder = bool(use_old_atom_encoder)
        self.no_torsion = bool(no_torsion)
        self.scale_by_sigma = bool(scale_by_sigma)
        self.use_second_order_repr = bool(use_second_order_repr)
        self.batch_norm = bool(batch_norm)
        self.dropout = float(dropout)
        self.odd_parity = bool(odd_parity)
        self.fixed_center_conv = bool(fixed_center_conv)
        self.flexible_sidechains = False
        self.faster = self.sh_lmax == 1 and not self.use_second_order_repr

        self.timestep_emb_func = get_timestep_embedding(
            self.embedding_type, self.base_sigma_embed_dim, self.embedding_scale
        )

        # All-atom node/edge encoders, RBFs, and 9 * num_conv_layers convs directly on self
        self._init_all_atom_backbone(
            use_custom_kernel=use_custom_kernel,
            skip_bn_if_empty=True,
        )

        # Translation/rotation and ligand torsion readout heads directly on self
        self._init_score_readout_heads(
            conv_cls=OldTensorProductConvLayer,
            final_conv_faster=self.faster,
            use_custom_kernel=use_custom_kernel,
        )

    @classmethod
    def from_config(
        cls,
        params: Mapping[str, Any],
        *,
        use_custom_kernel: bool = True,
        flexible_sidechains: bool | None = None,
        allow_rigid_load: bool = False,
    ) -> DiffDockAllAtomScoreModel:
        """
        Instantiate dynamically from a DiffDock-Pocket / RLDiff ``model_parameters.yml``.

        :param params: Mapping or ``ModelConfig`` loaded from ``model_parameters.yml``.
        :param use_custom_kernel: Enable custom Metal tensor-product kernels in ``e3nn-mlx``.
        :param flexible_sidechains: Optional override hook. Passing ``True`` raises
            ``NotImplementedError`` (flexible sidechain execution is unsupported); passing
            ``False`` permits loading rigid weights even if ``params`` sets
            ``flexible_sidechains=True``. Defaults to ``None`` (honor ``params``).
        :param allow_rigid_load: When ``True`` (and ``flexible_sidechains is not True``),
            permits loading rigid weights from a checkpoint whose YAML sets
            ``flexible_sidechains=True``.
        :return: Initialized :class:`DiffDockAllAtomScoreModel` instance.
        :raises NotImplementedError: If flexible sidechains or other unsupported training
            flags (``norm_by_sigma``, ``asyncronous_noise_schedule``,
            ``separate_noise_schedule``, ``smooth_edges``, ``parallel != 1``) are enabled.
        """
        if flexible_sidechains is True:
            raise NotImplementedError(
                "flexible_sidechains=True runtime execution is not supported by "
                "DiffDockAllAtomScoreModel (rigid pocket docking only)."
            )
        if (
            bool(params.get("flexible_sidechains", False))
            and flexible_sidechains is not False
            and not allow_rigid_load
        ):
            raise NotImplementedError(
                "Checkpoint config specifies flexible_sidechains=True, which is not "
                "supported for runtime execution by DiffDockAllAtomScoreModel. "
                "Pass flexible_sidechains=False or allow_rigid_load=True to load rigid weights."
            )
        if int(params.get("parallel", 1)) != 1:
            raise NotImplementedError(
                "parallel > 1 is not supported by DiffDockAllAtomScoreModel."
            )
        for unsupported_flag in (
            "norm_by_sigma",
            "asyncronous_noise_schedule",
            "separate_noise_schedule",
            "smooth_edges",
        ):
            if bool(params.get(unsupported_flag, False)):
                raise NotImplementedError(
                    f"{unsupported_flag}=True is not supported by DiffDockAllAtomScoreModel"
                )

        raw_use_old = params.get("use_old_atom_encoder")
        use_old_atom_encoder = True if raw_use_old is None else bool(raw_use_old)
        lm_type, lm_dim = resolve_lm_config(params)
        rec_max_radius = float(
            params["rec_distance_expansion_max"]
            if params.get("rec_distance_expansion_max") is not None
            else params.get("rec_max_radius", 30.0)
        )

        return cls(
            ns=int(params["ns"]),
            nv=int(params["nv"]),
            num_conv_layers=int(params["num_conv_layers"]),
            sh_lmax=int(params.get("sh_lmax", 1)),
            in_lig_edge_features=int(params.get("in_lig_edge_features", IN_LIG_EDGE_FEATURES)),
            sigma_embed_dim=int(params["sigma_embed_dim"]),
            distance_embed_dim=int(params["distance_embed_dim"]),
            cross_distance_embed_dim=int(params["cross_distance_embed_dim"]),
            lig_max_radius=float(params.get("max_radius", 5.0)),
            rec_max_radius=rec_max_radius,
            cross_max_distance=float(params.get("cross_max_distance", 80.0)),
            center_max_distance=float(params.get("center_max_distance", 30.0)),
            embedding_type=str(params.get("embedding_type", "sinusoidal")),
            embedding_scale=float(params.get("embedding_scale", 1000.0)),
            lm_embedding_type=lm_type,
            lm_embedding_dim=lm_dim,
            use_old_atom_encoder=use_old_atom_encoder,
            no_torsion=bool(params.get("no_torsion", False)),
            scale_by_sigma=bool(params.get("scale_by_sigma", True)),
            norm_by_sigma=False,
            use_second_order_repr=bool(params.get("use_second_order_repr", False)),
            batch_norm=not bool(params.get("no_batch_norm", False)),
            dynamic_max_cross=bool(params.get("dynamic_max_cross", True)),
            dropout=float(params.get("dropout", 0.0)),
            smooth_edges=False,
            odd_parity=bool(params.get("odd_parity", False)),
            separate_noise_schedule=False,
            asyncronous_noise_schedule=False,
            fixed_center_conv=not bool(params.get("not_fixed_center_conv", False)),
            no_aminoacid_identities=bool(params.get("no_aminoacid_identities", False)),
            flexible_sidechains=False,
            use_custom_kernel=use_custom_kernel,
        )

    def maybe_precompute_receptor(
        self,
        rec_x: np.ndarray | mx.array | None = None,
        rec_pos: np.ndarray | None = None,
        rec_edge_index: np.ndarray | None = None,
        *,
        bucket_pad: bool = True,
    ) -> None:
        """
        No-op receptor cache hook for API parity with ``DiffDockScoreModel``.

        Unlike coarse-grained ``CGModel``, ``DiffDockAllAtomScoreModel`` injects
        diffusion timestep embeddings directly into receptor and atom node/edge
        encoders at every diffusion step, so no timestep-independent receptor
        embedding cache exists.

        :param rec_x: Ignored (accepted for duck-typed caller compatibility).
        :param rec_pos: Ignored (accepted for duck-typed caller compatibility).
        :param rec_edge_index: Ignored (accepted for duck-typed caller compatibility).
        :param bucket_pad: Ignored (accepted for duck-typed caller compatibility).
        :return: Always ``None``.
        """
        del rec_x, rec_pos, rec_edge_index, bucket_pad

    def _forward_core(
        self,
        lig_x: mx.array,
        lig_pos: mx.array,
        rec_x: mx.array,
        atom_x: mx.array,
        lig_edges: _EdgeTensors,
        rec_edges: _EdgeTensors,
        atom_edges: _EdgeTensors,
        lr_edges: _EdgeTensors,
        la_edges: _EdgeTensors,
        ar_edges: _EdgeTensors,
        t_tr: mx.array,
        tr_sigma: mx.array,
        so3_score_norm: mx.array,
        torus_score_norm: mx.array,
        *,
        n_lig: int,
        n_rec: int,
        n_atom: int,
        num_graphs: int = 1,
        lig_batch: mx.array | None = None,
        has_torsion: bool = False,
        tor_bonds: mx.array | None = None,
        tor_edges: _EdgeTensors | None = None,
        n_rot_bonds: int = 0,
        capture_intermediates: bool = False,
    ) -> (
        tuple[mx.array, mx.array, mx.array]
        | tuple[mx.array, mx.array, mx.array, dict[str, mx.array]]
    ):
        graph_sigma_emb = self.timestep_emb_func(t_tr)  # (1, sigma_embed_dim)
        lig_node_attr, lig_node_sigma_emb, intermediates = self._run_all_atom_backbone(
            lig_x,
            rec_x,
            atom_x,
            lig_edges,
            rec_edges,
            atom_edges,
            lr_edges,
            la_edges,
            ar_edges,
            graph_sigma_emb,
            n_lig=n_lig,
            n_rec=n_rec,
            n_atom=n_atom,
            capture_intermediates=capture_intermediates,
        )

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
        self,
        inputs: AllAtomScoreModelInputs,
        *,
        override_score_norm: ScoreNormOverride = None,
    ) -> tuple[tuple[mx.array, ...], tuple[int, int, int, int, int, bool]]:
        num_graphs = int(inputs.num_graphs)
        if num_graphs < 1:
            raise ValueError(f"num_graphs must be >= 1, got {num_graphs}")
        n_lig = int(inputs.lig_pos.shape[0])
        n_rec = int(inputs.rec_x.shape[0])
        n_atom = int(inputs.atom_x.shape[0])
        n_rot_bonds = int(inputs.tor_bonds.shape[1])
        has_torsion = (
            (not self.no_torsion)
            and (n_rot_bonds > 0)
            and (inputs.tor_edges is not None)
        )

        ov_so3, ov_tor = _parse_score_norm_override(override_score_norm)
        eff_so3 = float(inputs.so3_score_norm if ov_so3 is None else ov_so3)
        eff_tor = float(inputs.torus_score_norm if ov_tor is None else ov_tor)

        base_tensors: list[mx.array] = [
            inputs.lig_x,
            inputs.lig_pos,
            inputs.rec_x,
            inputs.atom_x,
        ]
        base_tensors.extend(_pack_all_atom_edges(inputs))
        base_tensors.extend(
            [
                mx.array([inputs.t_tr], dtype=mx.float32),
                mx.array(inputs.tr_sigma, dtype=mx.float32),
                mx.array(eff_so3, dtype=mx.float32),
                mx.array(eff_tor, dtype=mx.float32),
            ]
        )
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
            n_atom,
            n_rot_bonds,
            has_torsion,
        )

    def _dispatch_flat(
        self,
        flat_args: tuple[mx.array, ...],
        meta: tuple[int, int, int, int, int, bool],
        *,
        capture_intermediates: bool = False,
    ):
        num_graphs, n_lig, n_rec, n_atom, n_rot_bonds, has_torsion = meta
        lig_x, lig_pos, rec_x, atom_x = flat_args[0], flat_args[1], flat_args[2], flat_args[3]
        edges, cursor = _unpack_all_atom_edges(flat_args, 4)
        lig_edges, rec_edges, atom_edges, lr_edges, la_edges, ar_edges = edges
        t_tr, tr_sigma, so3_score_norm, torus_score_norm = flat_args[cursor : cursor + 4]
        cursor += 4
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
            atom_x,
            lig_edges,
            rec_edges,
            atom_edges,
            lr_edges,
            la_edges,
            ar_edges,
            t_tr,
            tr_sigma,
            so3_score_norm,
            torus_score_norm,
            n_lig=n_lig,
            n_rec=n_rec,
            n_atom=n_atom,
            num_graphs=num_graphs,
            lig_batch=lig_batch,
            has_torsion=has_torsion,
            tor_bonds=tor_bonds,
            tor_edges=tor_edges,
            n_rot_bonds=n_rot_bonds,
            capture_intermediates=capture_intermediates,
        )

    def __call__(
        self,
        inputs: AllAtomScoreModelInputs,
        *,
        return_intermediates: bool = False,
        override_score_norm: ScoreNormOverride = None,
    ):
        """
        Run an eager forward pass returning ``(tr_score, rot_score, tor_score)``.

        :param inputs: Bucket-padded :class:`AllAtomScoreModelInputs` for ``B >= 1`` poses.
        :param return_intermediates: When ``True``, append a dict of intermediate tensors.
        :param override_score_norm: Optional runtime override for ``so3_score_norm`` and/or
            ``torus_score_norm`` (e.g. for deterministic golden-fixture parity replay).
        :return: Tuple ``(tr_score, rot_score, tor_score)`` of shapes ``(B, 3)``, ``(B, 3)``,
            and ``(B * K,)`` (or ``(0,)`` when rigid), optionally paired with intermediates dict.
        """
        flat_args, meta = self._unpack_inputs(
            inputs, override_score_norm=override_score_norm
        )
        return self._dispatch_flat(
            flat_args, meta, capture_intermediates=return_intermediates
        )

    def compiled_forward(
        self,
        inputs: AllAtomScoreModelInputs,
        *,
        override_score_norm: ScoreNormOverride = None,
    ) -> tuple[mx.array, mx.array, mx.array]:
        """
        Run an ``mx.compile``-accelerated forward pass on bucket-padded ``AllAtomScoreModelInputs``.

        Maintains a bounded LRU ``OrderedDict(maxsize=16)`` compiled-function cache and
        returns unevaluated MLX arrays so callers perform a single ``mx.eval(...)`` per step.
        Falls back to eager :meth:`__call__` when ``self.training`` is ``True`` so BatchNorm
        running statistics and Dropout RNG state execute accurately.

        :param inputs: Bucket-padded :class:`AllAtomScoreModelInputs` for ``B >= 1`` poses.
        :param override_score_norm: Optional runtime override for ``so3_score_norm`` and/or
            ``torus_score_norm`` (e.g. for deterministic golden-fixture parity replay).
        :return: Tuple ``(tr_score, rot_score, tor_score)`` of shapes ``(B, 3)``, ``(B, 3)``,
            and ``(B * K,)`` (or ``(0,)`` when rigid).
        """
        if self.training:
            return self(inputs, override_score_norm=override_score_norm)
        flat_args, meta = self._unpack_inputs(
            inputs, override_score_norm=override_score_norm
        )
        return self._run_compiled_forward(flat_args, meta)


__all__ = [
    "AllAtomScoreModelInputs",
    "DiffDockAllAtomScoreModel",
    "ScoreNormOverride",
    "prepare_all_atom_score_inputs",
    "prepare_all_atom_score_inputs_batch",
    "prepare_all_atom_score_inputs_from_graph",
]
