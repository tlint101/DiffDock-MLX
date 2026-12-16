"""Heterogeneous molecular graph construction, dynamic cropping, and bucketed edge padding.

All neighbor searches run eagerly on CPU via ``scipy.spatial.cKDTree`` strictly
**outside** ``mx.compile`` (since MLX lacks device-side dynamic ``nonzero``).

Edge Direction Conventions (CRITICAL — Verified Against ``gcorso/DiffDock@v1.1.3``)
----------------------------------------------------------------------------------
1. **Upstream DiffDock ``edge_index`` (shape ``(2, E)``, ``int64``):**
   In ``models/tensor_layers.py``, ``models/cg_model.py``, and ``models/old_aa_model.py``:
   - ``row 0 = edge_index[0]`` is the **receiver / scatter target** node (called
     ``edge_src`` in upstream code; messages are scattered onto ``edge_index[0]``).
   - ``row 1 = edge_index[1]`` is the **sender / gather source** node (called
     ``edge_dst`` in upstream code; ``node_attr[edge_index[1]]`` enters the TP).
   - ``edge_vec = pos_sender[edge_index[1]] - pos_receiver[edge_index[0]]``.
   - Messages therefore flow ``edge_index[1] -> edge_index[0]`` (upstream ``edge_dst -> edge_src``).
   - Note reversed cross-edge SH polarity:
     * ``CGModel`` (score model) uses **negated** ``-lr_edge_vec`` for ``rl`` edges.
     * ``AAOldModel`` (confidence model) uses **un-negated** ``lr_edge_sh``,
       ``la_edge_sh``, and ``ar_edge_sh`` for ``rl``, ``al``, and ``ra`` edges.

2. **Bucket-Padded ``PaddedEdges`` (for ``mx.compile`` + ``scatter_sum`` / ``scatter_mean``):**
   Follows standard GNN / ``diffdock_mlx.nn.equivariant`` message-passing naming so
   ``msg = tp(node_src[edge_src], sh(edge_vec), w)`` scatters onto ``edge_dst``:
   - ``edge_src``: sender / gather indices (upstream ``edge_index[1]``), padded to ``0``
     (always in-bounds when ``n_src > 0``; guard ``n_src == 0``).
   - ``edge_dst``: receiver / scatter target indices (upstream ``edge_index[0]``), padded
     to sink index ``n_dst`` (sliced ``[:n_dst]`` inside ``scatter_sum``/``scatter_mean``).
   - ``edge_dst_gather``: safe in-bounds receiver indices (padded to ``0``) for edge-MLP
     gathers of receiver scalar features (prevents out-of-bounds Metal reads at ``n_dst``).
   - ``edge_vec``: displacement vectors, padded to ``[1.0, 0.0, 0.0]`` (never ``0/0 = NaN``).
   - ``edge_dist``: Euclidean norms, padded to finite ``1.0``.
   - ``edge_mask``: ``1.0`` for real edges, ``0.0`` for padded edges (multiplied onto
     messages before scatter-add; per-node degrees computed strictly from ``edge_mask``).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.distance import cdist

from diffdock_mlx.featurization.ligand import IN_LIG_EDGE_FEATURES, LigandData
from diffdock_mlx.featurization.protein import ReceptorData

if TYPE_CHECKING:
    import mlx.core as mx

EDGE_BUCKETS: tuple[int, ...] = (64, 128, 256, 512, 1024, 2048, 4096, 8192)
_FALLBACK_BUCKET_STEP: int = 1024


@dataclass
class PaddedEdges:
    """
    Bucket-padded edge batch enforcing all 5 DiffDock-MLX padding invariants.

    :ivar edge_src: Sender (gather source) indices, shape ``(B,)``, ``int32``.
        Padded entries equal ``0``.
    :ivar edge_dst: Receiver (scatter target) indices, shape ``(B,)``, ``int32``.
        Padded entries equal ``n_dst`` (sink row sliced off by ``[:n_dst]``).
    :ivar edge_dst_gather: Safe in-bounds receiver gather indices, shape ``(B,)``,
        ``int32``. Real entries match ``edge_dst[:num_real_edges]``; padded entries
        equal ``0`` so receiver scalar gathers never index out-of-bounds ``n_dst``.
    :ivar edge_vec: Edge displacement vectors ``pos_sender[src] - pos_receiver[dst]``,
        shape ``(B, 3)``, ``float32``. Padded entries equal ``[1.0, 0.0, 0.0]``.
    :ivar edge_dist: Edge Euclidean distances, shape ``(B,)``, ``float32``. Padded
        entries equal ``1.0``.
    :ivar edge_mask: Binary real-edge mask (``1.0`` real, ``0.0`` pad), shape ``(B,)``,
        ``float32``.
    :ivar edge_attr: Optional edge feature matrix, shape ``(B, F)``, ``float32``,
        zero-padded for padded edges; ``None`` if not supplied.
    :ivar num_real_edges: Number of unpadded real edges ``E <= B``.
    :ivar bucket_size: Padded edge length ``B``.
    :ivar n_src: Number of sender nodes ``N_src``.
    :ivar n_dst: Number of receiver nodes ``N_dst``.
    """

    edge_src: mx.array | np.ndarray
    edge_dst: mx.array | np.ndarray
    edge_dst_gather: mx.array | np.ndarray
    edge_vec: mx.array | np.ndarray
    edge_dist: mx.array | np.ndarray
    edge_mask: mx.array | np.ndarray
    edge_attr: mx.array | np.ndarray | None
    num_real_edges: int
    bucket_size: int
    n_src: int
    n_dst: int


@dataclass
class ReceptorGraph:
    """
    Static prebuilt intra-receptor edges (independent of ligand pose and timestep).

    :ivar rec_edge_index: Receptor C-alpha intra-edges ``(2, E_rec)``, ``int64``,
        following upstream ``flow='source_to_target'`` (``[neighbor_j, query_i]``).
    :ivar atom_edge_index: Receptor heavy-atom intra-edges ``(2, E_atom)``, ``int64``
        when ``all_atoms=True``; else ``None``.
    :ivar atom_rec_edge_index: 1-to-1 atom-to-residue edges ``[atom_idx, res_idx]``,
        shape ``(2, N_atoms)``, ``int64`` when ``all_atoms=True``; else ``None``.
    """

    rec_edge_index: np.ndarray
    atom_edge_index: np.ndarray | None = None
    atom_rec_edge_index: np.ndarray | None = None


@dataclass
class CroppedReceptor:
    """
    Result of ``crop_beyond`` on a rigid receptor graph.

    :ivar ca_coords: Kept residue C-alpha coordinates, shape ``(N_kept, 3)``, ``float32``.
    :ivar residue_features: Kept residue features, shape ``(N_kept, 1)``, ``int64``.
    :ivar rec_edge_index: Relabeled kept ``rec-rec`` edges, shape ``(2, E_rec_kept)``, ``int64``.
    :ivar residues_to_keep: Boolean mask over original receptor residues, shape
        ``(N_rec_orig,)``, ``bool``.
    :ivar all_residues_kept: ``True`` iff ``residues_to_keep.all()`` (exact parity gate
        determining whether precomputed full-receptor ``rec_emb_layers`` embeddings
        may be reused bit-identically during score-model forward passes).
    :ivar atom_coords: Kept heavy-atom coordinates when ``all_atoms=True``; else ``None``.
    :ivar atom_features: Kept heavy-atom features when ``all_atoms=True``; else ``None``.
    :ivar atom_to_res_index: Relabeled atom->residue map when ``all_atoms=True``; else ``None``.
    :ivar atom_edge_index: Relabeled ``atom-atom`` edges when ``all_atoms=True``; else ``None``.
    :ivar atom_rec_edge_index: Relabeled ``atom-rec`` edges when ``all_atoms=True``; else ``None``.
    """

    ca_coords: np.ndarray
    residue_features: np.ndarray
    rec_edge_index: np.ndarray
    residues_to_keep: np.ndarray
    all_residues_kept: bool
    atom_coords: np.ndarray | None = None
    atom_features: np.ndarray | None = None
    atom_to_res_index: np.ndarray | None = None
    atom_edge_index: np.ndarray | None = None
    atom_rec_edge_index: np.ndarray | None = None


@dataclass
class ScoreStepGraph:
    """
    Eagerly constructed heterogeneous graph for one ``CGModel`` diffusion step.

    All ``edge_index`` arrays use upstream DiffDock ``(2, E)`` convention
    ``[receiver, sender]`` where messages flow ``edge_index[1] -> edge_index[0]``.

    :ivar lig_pos: Ligand heavy-atom coordinates, shape ``(N_lig, 3)``, ``float32``.
    :ivar rec_pos: Active receptor C-alpha coordinates, shape ``(N_rec, 3)``, ``float32``.
    :ivar rec_residue_features: Categorical residue indices, shape ``(N_rec, 1)``, ``int64``.
    :ivar residues_to_keep: Boolean mask over original receptor residues, shape
        ``(N_rec_orig,)``, ``bool``.
    :ivar all_residues_kept: ``True`` iff all residues in the input receptor were kept.
    :ivar lig_edge_index: Covalent + dynamic ligand radius edges, shape ``(2, E_lig)``, ``int64``.
    :ivar lig_edge_attr: Ligand edge bond features (zero-padded for radius edges),
        shape ``(E_lig, 4)``, ``float32``.
    :ivar rec_edge_index: Intra-receptor C-alpha edges, shape ``(2, E_rec)``, ``int64``.
    :ivar lr_edge_index: Dynamic ligand-receptor cross edges ``[lig, rec]``,
        shape ``(2, E_lr)``, ``int64``.
    :ivar tor_bonds: Directed rotatable ligand bond endpoints, shape ``(2, N_tor)``, ``int64``.
    :ivar tor_bond_pos: Rotatable bond midpoint coordinates, shape ``(N_tor, 3)``, ``float32``.
    :ivar tor_edge_index: Ligand atom neighbors around each rotatable bond midpoint
        ``[bond_idx, lig_atom_idx]``, shape ``(2, E_tor)``, ``int64``.
    :ivar cross_cutoff: Effective ``lr`` cross-edge cutoff radius in Ångströms.
    """

    lig_pos: np.ndarray
    rec_pos: np.ndarray
    rec_residue_features: np.ndarray
    residues_to_keep: np.ndarray
    all_residues_kept: bool
    lig_edge_index: np.ndarray
    lig_edge_attr: np.ndarray
    rec_edge_index: np.ndarray
    lr_edge_index: np.ndarray
    tor_bonds: np.ndarray
    tor_bond_pos: np.ndarray
    tor_edge_index: np.ndarray
    cross_cutoff: float


@dataclass
class ConfidenceGraph:
    """
    Eagerly constructed all-atom heterogeneous graph for ``AAOldModel`` confidence scoring.

    All ``edge_index`` arrays use upstream DiffDock ``(2, E)`` convention
    ``[receiver, sender]`` where messages flow ``edge_index[1] -> edge_index[0]``.
    Reversed edge types (``al``, ``rl``, ``ra``) are obtained by flipping ``la``, ``lr``,
    and ``ar`` (with **un-negated** spherical harmonics matching ``models/old_aa_model.py``).

    :ivar lig_pos: Ligand heavy-atom coordinates, shape ``(N_lig, 3)``, ``float32``.
    :ivar rec_pos: Active receptor C-alpha coordinates, shape ``(N_rec, 3)``, ``float32``.
    :ivar rec_residue_features: Categorical residue indices, shape ``(N_rec, 1)``, ``int64``.
    :ivar atom_pos: Receptor heavy-atom coordinates, shape ``(N_atom, 3)``, ``float32``.
    :ivar atom_features: Categorical receptor atom features, shape ``(N_atom, 4)``, ``int64``.
    :ivar residues_to_keep: Boolean mask over original receptor residues, shape
        ``(N_rec_orig,)``, ``bool``.
    :ivar all_residues_kept: ``True`` iff all residues in the input receptor were kept.
    :ivar lig_edge_index: Covalent + dynamic ligand radius edges, shape ``(2, E_lig)``, ``int64``.
    :ivar lig_edge_attr: Ligand edge bond features (zero-padded for radius edges),
        shape ``(E_lig, 4)``, ``float32``.
    :ivar rec_edge_index: Intra-receptor C-alpha edges, shape ``(2, E_rec)``, ``int64``.
    :ivar atom_edge_index: Intra-receptor heavy-atom k-NN edges, shape ``(2, E_atom)``, ``int64``.
    :ivar lr_edge_index: Ligand-receptor cross edges ``[lig, rec]``, shape ``(2, E_lr)``, ``int64``.
    :ivar la_edge_index: Ligand-atom cross edges ``[lig, atom]``, shape ``(2, E_la)``, ``int64``.
    :ivar ar_edge_index: Atom-to-residue edges ``[atom, rec]``, shape ``(2, N_atom)``, ``int64``.
    :ivar cross_cutoff: Effective ``lr`` cross-edge cutoff radius in Ångströms.
    """

    lig_pos: np.ndarray
    rec_pos: np.ndarray
    rec_residue_features: np.ndarray
    atom_pos: np.ndarray
    atom_features: np.ndarray
    residues_to_keep: np.ndarray
    all_residues_kept: bool
    lig_edge_index: np.ndarray
    lig_edge_attr: np.ndarray
    rec_edge_index: np.ndarray
    atom_edge_index: np.ndarray
    lr_edge_index: np.ndarray
    la_edge_index: np.ndarray
    ar_edge_index: np.ndarray
    cross_cutoff: float


@dataclass
class AllAtomScoreStepGraph:
    """
    Eagerly constructed all-atom heterogeneous graph for one DiffDock-Pocket score step.

    Combines the 6 all-atom edge sets (``lig``, ``rec``, ``atom``, ``lr``, ``la``,
    ``ar``) with the rotatable-bond neighborhood graph (``tor_bonds``, ``tor_bond_pos``,
    ``tor_edge_index``) and dynamic ``tr_sigma`` cross cutoff.

    All ``edge_index`` arrays use upstream DiffDock ``(2, E)`` convention
    ``[receiver, sender]`` where messages flow ``edge_index[1] -> edge_index[0]``.
    Reversed cross-edge sets (``al``, ``rl``, ``ra``) are obtained by flipping ``la``,
    ``lr``, and ``ar`` with **un-negated** spherical harmonics matching
    ``DiffDock-Pocket/models/all_atom_score_model.py``.

    :ivar lig_pos: Ligand heavy-atom coordinates, shape ``(N_lig, 3)``, ``float32``.
    :ivar rec_pos: Receptor C-alpha coordinates, shape ``(N_rec, 3)``, ``float32``.
    :ivar rec_residue_features: Categorical residue indices, shape ``(N_rec, 1)``, ``int64``.
    :ivar atom_pos: Receptor heavy-atom (and kept HETATM) coordinates, shape
        ``(N_atom, 3)``, ``float32``.
    :ivar atom_features: Categorical receptor atom features, shape ``(N_atom, 4)``, ``int64``.
    :ivar residues_to_keep: Boolean mask over receptor residues, shape ``(N_rec_orig,)``,
        ``bool``.
    :ivar all_residues_kept: ``True`` iff all residues in the input receptor were kept.
    :ivar lig_edge_index: Covalent + dynamic ligand radius edges, shape ``(2, E_lig)``,
        ``int64``.
    :ivar lig_edge_attr: Ligand edge bond features (zero-padded for radius edges),
        shape ``(E_lig, 4)``, ``float32``.
    :ivar rec_edge_index: Intra-receptor C-alpha edges, shape ``(2, E_rec)``, ``int64``.
    :ivar atom_edge_index: Intra-receptor heavy-atom k-NN edges, shape ``(2, E_atom)``,
        ``int64``.
    :ivar lr_edge_index: Dynamic ligand-receptor cross edges ``[lig, rec]``,
        shape ``(2, E_lr)``, ``int64``.
    :ivar la_edge_index: Dynamic ligand-atom cross edges ``[lig, atom]``,
        shape ``(2, E_la)``, ``int64`` (may be empty ``(2, 0)`` at high noise).
    :ivar ar_edge_index: Atom-to-residue edges ``[atom, rec]``, shape ``(2, N_atom)``,
        ``int64``.
    :ivar tor_bonds: Directed rotatable ligand bond endpoints, shape ``(2, N_tor)``,
        ``int64``.
    :ivar tor_bond_pos: Rotatable bond midpoint coordinates, shape ``(N_tor, 3)``,
        ``float32``.
    :ivar tor_edge_index: Ligand atom neighbors around each rotatable bond midpoint
        ``[bond_idx, lig_atom_idx]``, shape ``(2, E_tor)``, ``int64``.
    :ivar cross_cutoff: Effective ``lr`` cross-edge cutoff radius in Ångströms.
    """

    lig_pos: np.ndarray
    rec_pos: np.ndarray
    rec_residue_features: np.ndarray
    atom_pos: np.ndarray
    atom_features: np.ndarray
    residues_to_keep: np.ndarray
    all_residues_kept: bool
    lig_edge_index: np.ndarray
    lig_edge_attr: np.ndarray
    rec_edge_index: np.ndarray
    atom_edge_index: np.ndarray
    lr_edge_index: np.ndarray
    la_edge_index: np.ndarray
    ar_edge_index: np.ndarray
    tor_bonds: np.ndarray
    tor_bond_pos: np.ndarray
    tor_edge_index: np.ndarray
    cross_cutoff: float


def select_edge_bucket(num_edges: int) -> int:
    """
    Select the smallest fixed edge bucket ``>= num_edges``.

    Uses ``(64, 128, 256, 512, 1024, 2048, 4096, 8192)`` and falls back to the next
    multiple of ``1024`` above ``8192`` so large receptors and all-atom graphs never
    overflow.

    :param num_edges: Non-negative real edge count ``E``.
    :return: Bucket capacity ``B >= num_edges``.
    :raises ValueError: If ``num_edges < 0``.
    """
    if num_edges < 0:
        raise ValueError(f"num_edges must be non-negative, got {num_edges}")
    for bucket in EDGE_BUCKETS:
        if num_edges <= bucket:
            return bucket
    return ((num_edges + _FALLBACK_BUCKET_STEP - 1) // _FALLBACK_BUCKET_STEP) * _FALLBACK_BUCKET_STEP


def pad_edges_to_bucket(
    edge_src: np.ndarray,
    edge_dst: np.ndarray,
    n_src: int,
    n_dst: int,
    *,
    edge_vec: np.ndarray | None = None,
    edge_dist: np.ndarray | None = None,
    edge_attr: np.ndarray | None = None,
    bucket_size: int | None = None,
    as_mlx: bool = True,
) -> PaddedEdges:
    """
    Pad dynamic edge arrays up to a fixed bucket enforcing all 5 mandatory invariants.

    Invariants enforced simultaneously:
    1. Padded ``edge_src = 0`` (always in-bounds for Metal gather; guards ``n_src == 0``).
    2. Padded ``edge_dst = n_dst`` (routed into sink index ``n_dst`` in ``scatter_sum`` /
       ``scatter_mean``, sliced ``[:n_dst]`` before residual & BatchNorm). Also exposes
       ``edge_dst_gather`` padded to ``0`` for safe receiver-scalar gathers in edge MLPs.
    3. Padded ``edge_vec = [1.0, 0.0, 0.0]`` and finite dummy ``edge_dist = 1.0``
       (prevents ``0 / 0 = NaN`` inside normalized spherical harmonics & RBF smearing).
    4. ``edge_mask`` is ``1.0`` on real edges and ``0.0`` on padded edges.
    5. Per-node degrees in ``scatter_mean`` are computed strictly from ``edge_mask``.

    :param edge_src: Sender (gather source) node indices of shape ``(E,)``.
    :param edge_dst: Receiver (scatter target) node indices of shape ``(E,)``.
    :param n_src: Number of sender nodes ``N_src``.
    :param n_dst: Number of receiver nodes ``N_dst``.
    :param edge_vec: Optional edge displacement vectors of shape ``(E, 3)``.
    :param edge_dist: Optional precomputed edge Euclidean norms of shape ``(E,)``.
    :param edge_attr: Optional edge feature matrix of shape ``(E, F)``.
    :param bucket_size: Optional explicit padded length ``B >= E``; defaults to
        :func:`select_edge_bucket`.
    :param as_mlx: Convert output arrays to ``mlx.core.array`` when ``True`` (default),
        or keep as NumPy arrays when ``False``.
    :return: Populated :class:`PaddedEdges` container.
    :raises ValueError: If lengths mismatch, node counts are negative, indices are out of
        bounds, ``bucket_size < E``, or ``edge_attr`` rows mismatch ``E``.
    """
    src_np = np.asarray(edge_src, dtype=np.int32).reshape(-1)
    dst_np = np.asarray(edge_dst, dtype=np.int32).reshape(-1)
    if src_np.shape[0] != dst_np.shape[0]:
        raise ValueError(
            f"edge_src and edge_dst length mismatch: {src_np.shape[0]} vs {dst_np.shape[0]}"
        )
    if n_src < 0 or n_dst < 0:
        raise ValueError(f"n_src and n_dst must be non-negative, got ({n_src}, {n_dst})")

    num_real = int(src_np.shape[0])
    if num_real > 0 and (n_src == 0 or n_dst == 0):
        raise ValueError(
            f"Cannot have {num_real} edges when n_src={n_src} or n_dst={n_dst}"
        )

    # Guard N_src == 0 or N_dst == 0: never emit padded index 0 against a 0-node table.
    if n_src == 0 or n_dst == 0:
        target_bucket = 0
    else:
        target_bucket = (
            select_edge_bucket(num_real) if bucket_size is None else int(bucket_size)
        )
        if target_bucket < num_real:
            raise ValueError(
                f"bucket_size ({target_bucket}) must be >= num_real_edges ({num_real})"
            )

    pad_count = target_bucket - num_real

    if num_real > 0:
        if int(src_np.min()) < 0 or int(src_np.max()) >= n_src:
            raise ValueError(f"edge_src out of bounds [0, {n_src})")
        if int(dst_np.min()) < 0 or int(dst_np.max()) >= n_dst:
            raise ValueError(f"edge_dst out of bounds [0, {n_dst})")

    padded_src = np.concatenate(
        [src_np, np.zeros((pad_count,), dtype=np.int32)], axis=0
    )
    padded_dst = np.concatenate(
        [dst_np, np.full((pad_count,), n_dst, dtype=np.int32)], axis=0
    )
    padded_dst_gather = np.concatenate(
        [dst_np, np.zeros((pad_count,), dtype=np.int32)], axis=0
    )

    if edge_vec is not None:
        vec_np = np.asarray(edge_vec, dtype=np.float32).reshape(num_real, 3)
        pad_vecs = np.tile(
            np.array([[1.0, 0.0, 0.0]], dtype=np.float32), (pad_count, 1)
        )
        padded_vec = np.concatenate([vec_np, pad_vecs], axis=0)
    else:
        padded_vec = np.tile(
            np.array([[1.0, 0.0, 0.0]], dtype=np.float32), (target_bucket, 1)
        )

    if edge_dist is not None:
        dist_np = np.asarray(edge_dist, dtype=np.float32).reshape(num_real)
        padded_dist = np.concatenate(
            [dist_np, np.ones((pad_count,), dtype=np.float32)], axis=0
        )
    elif edge_vec is not None:
        real_dist = (
            np.linalg.norm(padded_vec[:num_real], axis=-1).astype(np.float32)
            if num_real > 0
            else np.zeros((0,), dtype=np.float32)
        )
        padded_dist = np.concatenate(
            [real_dist, np.ones((pad_count,), dtype=np.float32)], axis=0
        )
    else:
        padded_dist = np.ones((target_bucket,), dtype=np.float32)

    edge_mask = np.concatenate(
        [
            np.ones((num_real,), dtype=np.float32),
            np.zeros((pad_count,), dtype=np.float32),
        ],
        axis=0,
    )

    padded_attr: np.ndarray | None
    if edge_attr is not None:
        attr_np = np.asarray(edge_attr, dtype=np.float32)
        if attr_np.shape[0] != num_real:
            raise ValueError(
                f"edge_attr rows ({attr_np.shape[0]}) != num_real_edges ({num_real})"
            )
        pad_shape = (pad_count, *attr_np.shape[1:])
        padded_attr = np.concatenate(
            [attr_np, np.zeros(pad_shape, dtype=np.float32)], axis=0
        )
    else:
        padded_attr = None

    if as_mlx:
        import mlx.core as mx

    conv = mx.array if as_mlx else (lambda a: a)
    return PaddedEdges(
        edge_src=conv(padded_src),
        edge_dst=conv(padded_dst),
        edge_dst_gather=conv(padded_dst_gather),
        edge_vec=conv(padded_vec),
        edge_dist=conv(padded_dist),
        edge_mask=conv(edge_mask),
        edge_attr=conv(padded_attr) if padded_attr is not None else None,
        num_real_edges=num_real,
        bucket_size=target_bucket,
        n_src=n_src,
        n_dst=n_dst,
    )


def pad_diffdock_edges(
    edge_index: np.ndarray,
    pos_receiver: np.ndarray,
    pos_sender: np.ndarray,
    *,
    edge_attr: np.ndarray | None = None,
    bucket_size: int | None = None,
    as_mlx: bool = True,
) -> PaddedEdges:
    """
    Convert upstream DiffDock ``edge_index = [receiver, sender]`` to ``PaddedEdges``.

    Upstream ``TensorProductConvLayer`` / ``OldTensorProductConvLayer`` unpacks
    ``edge_src, edge_dst = edge_index``, gathers ``node_attr[edge_dst]``, computes
    ``edge_vec = pos[edge_dst] - pos[edge_src]``, and scatters onto ``edge_src``.
    This bridge maps:
    - ``PaddedEdges.edge_src`` <- ``edge_index[1]`` (sender / gather source, padded ``0``)
    - ``PaddedEdges.edge_dst`` <- ``edge_index[0]`` (receiver / scatter target, padded ``n_dst``)
    - ``PaddedEdges.edge_vec`` <- ``pos_sender[edge_index[1]] - pos_receiver[edge_index[0]]``.

    :param edge_index: Upstream DiffDock edge indices ``[receiver, sender]`` of shape ``(2, E)``.
    :param pos_receiver: Receiver node 3D coordinates of shape ``(N_dst, 3)``.
    :param pos_sender: Sender node 3D coordinates of shape ``(N_src, 3)``.
    :param edge_attr: Optional edge feature matrix of shape ``(E, F)``.
    :param bucket_size: Optional explicit padded length ``B >= E``; defaults to
        :func:`select_edge_bucket`.
    :param as_mlx: Convert output arrays to ``mlx.core.array`` when ``True`` (default).
    :return: Populated :class:`PaddedEdges` container.
    :raises ValueError: If ``edge_index`` does not have shape ``(2, E)`` or edge validation fails.
    """
    rec_pos = np.asarray(pos_receiver, dtype=np.float32)
    snd_pos = np.asarray(pos_sender, dtype=np.float32)
    idx = np.asarray(edge_index, dtype=np.int32)
    if idx.ndim != 2 or idx.shape[0] != 2:
        raise ValueError(f"Expected edge_index of shape (2, E), got {idx.shape}")

    receiver_idx = idx[0]
    sender_idx = idx[1]
    if idx.shape[1] > 0:
        edge_vec = (snd_pos[sender_idx] - rec_pos[receiver_idx]).astype(np.float32)
    else:
        edge_vec = np.zeros((0, 3), dtype=np.float32)

    return pad_edges_to_bucket(
        edge_src=sender_idx,
        edge_dst=receiver_idx,
        n_src=int(snd_pos.shape[0]),
        n_dst=int(rec_pos.shape[0]),
        edge_vec=edge_vec,
        edge_attr=edge_attr,
        bucket_size=bucket_size,
        as_mlx=as_mlx,
    )


def _validate_flow(flow: str) -> None:
    """Validate neighbor-graph edge flow direction.

    :param flow: Edge direction string (``'source_to_target'`` or ``'target_to_source'``).
    :raises ValueError: If ``flow`` is not a supported edge direction.
    """
    if flow not in ("source_to_target", "target_to_source"):
        raise ValueError(
            f"flow must be 'source_to_target' or 'target_to_source', got {flow!r}"
        )


def _pack_edges(
    rows_list: list[np.ndarray],
    cols_list: list[np.ndarray],
    flow: str = "target_to_source",
) -> np.ndarray:
    """Concatenate per-query ``(query_i, neighbor_j)`` edge lists into ``(2, E)`` ``int64``.

    :param rows_list: Per-query repeated query-index arrays.
    :param cols_list: Per-query neighbor-index arrays aligned with ``rows_list``.
    :param flow: ``'source_to_target'`` returns ``[neighbor_j, query_i]``;
        ``'target_to_source'`` (default) returns ``[query_i, neighbor_j]``.
    :return: Packed ``edge_index`` of shape ``(2, E)``, ``int64``.
    :raises ValueError: If ``flow`` is invalid.
    """
    _validate_flow(flow)
    if not rows_list:
        return np.zeros((2, 0), dtype=np.int64)
    row = np.concatenate(rows_list, axis=0)
    col = np.concatenate(cols_list, axis=0)
    if flow == "source_to_target":
        return np.stack([col, row], axis=0)
    return np.stack([row, col], axis=0)


def _radius_search(
    x: np.ndarray,
    y: np.ndarray,
    r: float,
    *,
    exclude_self: bool = False,
    max_num_neighbors: int = 32,
    flow: str = "target_to_source",
) -> np.ndarray:
    """Shared ``float32`` CPU ``cKDTree`` radius search for ``radius_graph`` and ``radius``.

    :param x: Sender 3D coordinates, shape ``(N_x, 3)``.
    :param y: Query 3D coordinates, shape ``(N_y, 3)``.
    :param r: Strict cutoff radius in Ångströms (``dist_f32 < r``).
    :param exclude_self: Exclude self-edges (``neighbor_j == query_i``) when ``True``.
    :param max_num_neighbors: Maximum neighbors retained per query point.
    :param flow: Edge direction (``'source_to_target'`` or ``'target_to_source'``).
    :return: ``edge_index`` of shape ``(2, E)``, ``int64``.
    :raises ValueError: If ``flow`` is invalid.
    """
    _validate_flow(flow)
    x_coords = np.asarray(x, dtype=np.float32)
    y_coords = x_coords if y is x else np.asarray(y, dtype=np.float32)
    if x_coords.shape[0] == 0 or y_coords.shape[0] == 0 or max_num_neighbors <= 0 or r <= 0.0:
        return np.zeros((2, 0), dtype=np.int64)

    tree = cKDTree(x_coords)
    # Query with tiny float32 margin, then filter strictly `dist_f32 < r`.
    ball_lists = tree.query_ball_point(y_coords, float(r) * (1.0 + 1e-6))
    r_f32 = np.float32(r)

    rows_list: list[np.ndarray] = []
    cols_list: list[np.ndarray] = []
    for i, raw_nbrs in enumerate(ball_lists):
        if not raw_nbrs:
            continue
        cand = np.asarray(raw_nbrs, dtype=np.int64)
        if exclude_self:
            cand = cand[cand != i]
            if cand.size == 0:
                continue
        dists = np.linalg.norm(x_coords[cand] - y_coords[i], axis=-1).astype(np.float32)
        keep = dists < r_f32
        cand, dists = cand[keep], dists[keep]
        if cand.size == 0:
            continue
        nbrs = cand[np.lexsort((cand, dists))[:max_num_neighbors]]
        rows_list.append(np.full((nbrs.size,), i, dtype=np.int64))
        cols_list.append(nbrs)

    return _pack_edges(rows_list, cols_list, flow)


def knn_graph(
    pos: np.ndarray,
    k: int,
    *,
    loop: bool = False,
    flow: str = "source_to_target",
) -> np.ndarray:
    """
    Eager CPU ``scipy.spatial.cKDTree`` k-NN graph matching ``torch_cluster.knn_graph``.

    :param pos: 3D node coordinates, shape ``(N, 3)``.
    :param k: Number of nearest neighbors per node.
    :param loop: Include self-loops (default ``False``).
    :param flow: ``'source_to_target'`` (default, returns ``[neighbor_j, query_i]``) or
        ``'target_to_source'`` (returns ``[query_i, neighbor_j]``).
    :return: ``edge_index`` of shape ``(2, E)``, ``int64``, with deterministic
        ``(distance, node_index)`` tie-breaking.
    :raises ValueError: If ``flow`` is not ``'source_to_target'`` or ``'target_to_source'``.
    """
    _validate_flow(flow)

    coords = np.asarray(pos, dtype=np.float32)
    n = int(coords.shape[0])
    k_eff = min(int(k), n if loop else max(0, n - 1))
    if n == 0 or k_eff <= 0:
        return np.zeros((2, 0), dtype=np.int64)

    tree = cKDTree(coords)
    k_query = min(n, k_eff if loop else k_eff + 1)
    _, raw_indices = tree.query(coords, k=k_query)
    if k_query == 1:
        raw_indices = raw_indices[:, None]

    # Fast path when no duplicate coordinates force self out of the k_query window.
    cols_list: list[np.ndarray] = []
    rows_list: list[np.ndarray] = []
    for i in range(n):
        cand = np.asarray(raw_indices[i], dtype=np.int64)
        if not loop:
            cand = cand[cand != i]
            if cand.shape[0] < k_eff:
                # Rare fallback when >1 distinct nodes share identical coords with i.
                dists_all = np.linalg.norm(coords - coords[i], axis=-1)
                dists_all[i] = np.inf
                cand = np.argsort(dists_all, kind="stable")[:k_eff].astype(np.int64)
            else:
                cand = cand[:k_eff]
        else:
            cand = cand[:k_eff]

        # Deterministic (float32 distance, node_index) tie-breaking matching PyTorch shim.
        dists_f32 = np.linalg.norm(coords[cand] - coords[i], axis=-1).astype(np.float32)
        order = np.lexsort((cand, dists_f32))
        nbrs = cand[order]
        rows_list.append(np.full((nbrs.shape[0],), i, dtype=np.int64))
        cols_list.append(nbrs)

    return _pack_edges(rows_list, cols_list, flow)


def radius_graph(
    pos: np.ndarray,
    r: float,
    *,
    loop: bool = False,
    max_num_neighbors: int = 32,
    flow: str = "source_to_target",
) -> np.ndarray:
    """
    Eager CPU ``scipy.spatial.cKDTree`` radius graph matching ``torch_cluster.radius_graph``.

    Uses strict ``dist < r`` filtering in ``float32`` with deterministic
    ``(distance, node_index)`` tie-breaking.

    :param pos: 3D node coordinates, shape ``(N, 3)``.
    :param r: Cutoff radius in Ångströms.
    :param loop: Include self-loops (default ``False``).
    :param max_num_neighbors: Maximum neighbors retained per query node (default ``32``).
    :param flow: ``'source_to_target'`` (default, returns ``[neighbor_j, query_i]``) or
        ``'target_to_source'`` (returns ``[query_i, neighbor_j]``).
    :return: ``edge_index`` of shape ``(2, E)``, ``int64``.
    :raises ValueError: If ``flow`` is not ``'source_to_target'`` or ``'target_to_source'``.
    """
    return _radius_search(
        pos, pos, r, exclude_self=not loop, max_num_neighbors=max_num_neighbors, flow=flow
    )


def radius(
    x: np.ndarray,
    y: np.ndarray,
    r: float,
    *,
    max_num_neighbors: int = 32,
) -> np.ndarray:
    """
    Eager CPU bipartite radius search matching ``torch_cluster.radius(x, y, r)``.

    For each query point ``y[i]``, finds all points ``x[j]`` with strict
    ``||y[i] - x[j]|| < r`` in ``float32``, sorted deterministically by
    ``(distance, j)`` and capped at ``max_num_neighbors``.

    :param x: Sender 3D point coordinates, shape ``(N_x, 3)``.
    :param y: Query / receiver 3D point coordinates, shape ``(N_y, 3)``.
    :param r: Cutoff radius in Ångströms.
    :param max_num_neighbors: Maximum neighbors retained per query point (default ``32``).
    :return: ``edge_index`` of shape ``(2, E)``, ``int64`` with ``row 0 = y_idx`` (receiver)
        and ``row 1 = x_idx`` (sender).
    """
    return _radius_search(
        x, y, r, exclude_self=False, max_num_neighbors=max_num_neighbors, flow="target_to_source"
    )


def _build_radius_rec_edges(
    ca_coords: np.ndarray,
    *,
    receptor_radius: float = 15.0,
    c_alpha_max_neighbors: int | None = 24,
    _cdist_threshold: int = 2500,
) -> np.ndarray:
    """Build DiffDock-Pocket / v1.0 C-alpha radius+cap edges matching ``get_fullrec_graph``.

    Matches ``DiffDock-Pocket/datasets/process_mols.py:661-699`` verbatim:
    for each residue ``i``, gathers all ``j != i`` with ``dist(i, j) < receptor_radius``,
    caps at the ``c_alpha_max_neighbors`` closest neighbors if exceeded, falls back to the
    single closest other residue if isolated, and emits directed edges
    ``[src=i, dst=j]`` (``flow='target_to_source'``).

    :param ca_coords: Receptor C-alpha coordinates, shape ``(N_res, 3)``.
    :param receptor_radius: C-alpha distance cutoff in Ångströms (default ``15.0``).
    :param c_alpha_max_neighbors: Maximum neighbors per residue (default ``24``;
        ``None`` disables the cap; ``<= 0`` returns empty edges).
    :param _cdist_threshold: Internal residue-count cutoff switching from dense
        ``cdist`` to ``cKDTree`` (default ``2500``).
    :return: ``rec_edge_index`` of shape ``(2, E_rec)``, ``int64``.
    """
    coords = np.asarray(ca_coords, dtype=np.float32)
    n = int(coords.shape[0])
    if n <= 1:
        return np.zeros((2, 0), dtype=np.int64)

    cutoff = float(receptor_radius)
    max_nbr = int(c_alpha_max_neighbors) if c_alpha_max_neighbors is not None else None
    if max_nbr is not None and max_nbr <= 0:
        return np.zeros((2, 0), dtype=np.int64)

    src_list: list[np.ndarray] = []
    dst_list: list[np.ndarray] = []

    if n <= _cdist_threshold:
        distances = cdist(coords, coords)
        for i in range(n):
            row_d = distances[i]
            dst = np.nonzero(row_d < cutoff)[0]
            dst = dst[dst != i]
            if max_nbr is not None and dst.shape[0] > max_nbr:
                masked = row_d.copy()
                masked[i] = np.inf
                dst = np.argsort(masked, kind="stable")[:max_nbr]
            elif dst.shape[0] == 0:
                masked = row_d.copy()
                masked[i] = np.inf
                dst = np.asarray([int(np.argmin(masked))], dtype=np.int64)
            if dst.shape[0] > 0:
                src_list.append(np.full((dst.shape[0],), i, dtype=np.int64))
                dst_list.append(dst.astype(np.int64))
    else:
        coords_f64 = coords.astype(np.float64)
        tree = cKDTree(coords_f64)
        if cutoff > 0.0:
            query_r = cutoff * (1.0 + 1e-6)
            ball_lists = tree.query_ball_point(coords_f64, query_r)
        else:
            ball_lists = [[] for _ in range(n)]
        for i, raw_nbrs in enumerate(ball_lists):
            cand = np.asarray(raw_nbrs, dtype=np.int64)
            cand = cand[cand != i]
            if cand.size > 0:
                dists = np.linalg.norm(coords_f64[cand] - coords_f64[i], axis=-1)
                keep = dists < cutoff
                cand = cand[keep]
                dists = dists[keep]
                if max_nbr is not None and cand.size > max_nbr:
                    order = np.lexsort((cand, dists))[:max_nbr]
                    cand = cand[order]
                else:
                    cand = np.sort(cand)
            if cand.size == 0:
                nn_dists, nn_idx = tree.query(coords_f64[i], k=2)
                nn_dists_arr = np.asarray(nn_dists, dtype=np.float64).reshape(-1)
                nn_idx_arr = np.asarray(nn_idx, dtype=np.int64).reshape(-1)
                other_mask = nn_idx_arr != i
                min_d = float(nn_dists_arr[other_mask][0])
                tie_cand = np.asarray(
                    tree.query_ball_point(coords_f64[i], min_d * (1.0 + 1e-6) + 1e-12),
                    dtype=np.int64,
                )
                tie_cand = tie_cand[tie_cand != i]
                if tie_cand.size > 0:
                    tie_dists = np.linalg.norm(coords_f64[tie_cand] - coords_f64[i], axis=-1)
                    cand = tie_cand[np.lexsort((tie_cand, tie_dists))[:1]]
                else:
                    cand = nn_idx_arr[other_mask][:1]
            if cand.size > 0:
                src_list.append(np.full((cand.size,), i, dtype=np.int64))
                dst_list.append(cand.astype(np.int64))

    return _pack_edges(src_list, dst_list, "target_to_source")


def _resolve_receptor_atoms(
    receptor: ReceptorData,
    *,
    require_features: bool = True,
    require_to_res: bool = True,
) -> tuple[np.ndarray, np.ndarray | None, np.ndarray | None]:
    """
    Resolve active receptor heavy-atom arrays with ``pdb_atom_*`` fallback.

    Preserves canonical ``atom_*`` arrays whenever populated (keeping ``atom_mode="all"``
    and ``atom_mode="blind"`` bit-exact) and falls back to ``pdb_atom_*`` when
    ``atom_coords is None`` (e.g. uncropped ``atom_mode="pocket"`` receptors).

    :param receptor: All-atom ``ReceptorData`` instance.
    :param require_features: If ``True``, require non-``None`` atom feature arrays.
    :param require_to_res: If ``True``, require non-``None`` atom-to-residue index arrays.
    :return: Tuple ``(atom_coords, atom_features, atom_to_res_index)``.
    :raises ValueError: If required receptor heavy-atom arrays are missing.
    """
    if receptor.atom_coords is not None:
        coords = receptor.atom_coords
        feats = receptor.atom_features
        to_res = receptor.atom_to_res_index
        prefix = "atom"
    elif receptor.pdb_atom_coords is not None:
        coords = receptor.pdb_atom_coords
        feats = receptor.pdb_atom_features
        to_res = receptor.pdb_atom_to_res_index
        prefix = "pdb_atom"
    else:
        raise ValueError("ReceptorData does not contain all-atom coordinates")

    if require_features and feats is None:
        raise ValueError(
            f"ReceptorData has {prefix}_coords set but is missing {prefix}_features"
        )
    if require_to_res and to_res is None:
        raise ValueError(
            f"ReceptorData has {prefix}_coords set but is missing {prefix}_to_res_index"
        )
    return coords, feats, to_res


def build_receptor_graph(
    receptor: ReceptorData,
    *,
    receptor_radius: float = 15.0,
    c_alpha_max_neighbors: int | None = 24,
    atom_radius: float = 5.0,
    atom_max_neighbors: int | None = 8,
    knn_only_graph: bool = True,
    pocket_rec_graph: bool | None = None,
) -> ReceptorGraph:
    """
    Build static intra-receptor C-alpha (and optional all-atom) edges.

    Supports both upstream DiffDock graph conventions:

    - **Blind DiffDock-L (``knn_only_graph=True``, uncropped receptor):**
      Matches ``gcorso/DiffDock@v1.1.3`` ``new_extract_receptor_structure``:
      C-alpha edges use ``knn_graph(..., k=c_alpha_max_neighbors, flow='source_to_target')``
      and heavy-atom edges use ``knn_graph(..., k=atom_max_neighbors, flow='source_to_target')``.
    - **DiffDock-Pocket / radius-graph mode (``pocket_rec_graph=True``, or
      ``receptor.is_pocket_cropped=True`` when ``pocket_rec_graph is None``, or
      ``knn_only_graph=False``):**
      Matches ``DiffDock-Pocket/datasets/process_mols.py:get_fullrec_graph`` and
      ``models/all_atom_score_model.py:build_atom_conv_graph``: C-alpha edges use
      ``receptor_radius`` cutoff capped at ``c_alpha_max_neighbors`` with isolated-node
      fallback and ``[query_i, neighbor_j]`` direction, while heavy-atom edges use
      ``knn_graph(..., k=atom_max_neighbors, flow='source_to_target')``.

    :param receptor: Parsed (or pocket-cropped) ``ReceptorData``.
    :param receptor_radius: C-alpha cutoff radius in Ångströms for radius/pocket graphs
        (default ``15.0``).
    :param c_alpha_max_neighbors: Maximum neighbors per C-alpha node (default ``24``).
    :param atom_radius: Retained for backward-compatible API signatures (default ``5.0``).
    :param atom_max_neighbors: Number of nearest heavy-atom neighbors per atom node
        (default ``8``).
    :param knn_only_graph: Use k-NN C-alpha edges in blind mode (default ``True``); set
        ``False`` to build radius+cap C-alpha edges.
    :param pocket_rec_graph: Explicit toggle for DiffDock-Pocket C-alpha radius+cap
        graph construction. Defaults to ``None``, which automatically activates when
        ``receptor.is_pocket_cropped`` is ``True``.
    :return: ``ReceptorGraph`` holding static ``rec_edge_index`` and (when
        ``receptor.all_atoms`` is ``True``) ``atom_edge_index`` and
        ``atom_rec_edge_index``.
    """
    del atom_radius
    use_pocket_rec = (
        bool(receptor.is_pocket_cropped)
        if pocket_rec_graph is None
        else bool(pocket_rec_graph)
    )

    if use_pocket_rec or not knn_only_graph:
        rec_edge_index = _build_radius_rec_edges(
            receptor.ca_coords,
            receptor_radius=receptor_radius,
            c_alpha_max_neighbors=c_alpha_max_neighbors,
        )
    else:
        k_ca = int(c_alpha_max_neighbors) if c_alpha_max_neighbors is not None else 32
        rec_edge_index = knn_graph(
            receptor.ca_coords, k=k_ca, loop=False, flow="source_to_target"
        )

    if not receptor.all_atoms:
        return ReceptorGraph(rec_edge_index=rec_edge_index)

    atom_coords, _, atom_to_res_index = _resolve_receptor_atoms(
        receptor, require_features=False, require_to_res=True
    )
    assert atom_to_res_index is not None

    k_atom = (
        int(atom_max_neighbors)
        if atom_max_neighbors is not None
        else (32 if use_pocket_rec else 1000)
    )
    atom_edge_index = knn_graph(
        atom_coords, k=k_atom, loop=False, flow="source_to_target"
    )

    atom_rec_edge_index = np.stack(
        [
            np.arange(atom_coords.shape[0], dtype=np.int64),
            atom_to_res_index.astype(np.int64),
        ],
        axis=0,
    )

    return ReceptorGraph(
        rec_edge_index=rec_edge_index,
        atom_edge_index=atom_edge_index,
        atom_rec_edge_index=atom_rec_edge_index,
    )


def subgraph_relabel(edge_index: np.ndarray, node_mask: np.ndarray) -> np.ndarray:
    """
    Filter edges to nodes in ``node_mask`` and relabel endpoints to ``0 .. N_kept - 1``.

    Exact NumPy equivalent of
    ``torch_geometric.utils.subgraph(mask, edge_index, relabel_nodes=True)[0]``.

    :param edge_index: Input edge indices of shape ``(2, E)``.
    :param node_mask: Boolean mask of shape ``(N_nodes,)`` selecting kept nodes.
    :return: Relabeled edge indices of shape ``(2, E_kept)`` in ``int64``.
    """
    mask = np.asarray(node_mask, dtype=bool)
    idx = np.asarray(edge_index, dtype=np.int64)
    if idx.shape[1] == 0:
        return np.zeros((2, 0), dtype=np.int64)
    keep_edges = mask[idx[0]] & mask[idx[1]]
    if not np.any(keep_edges):
        return np.zeros((2, 0), dtype=np.int64)
    remap = np.cumsum(mask.astype(np.int64)) - 1
    return remap[idx[:, keep_edges]]


def crop_beyond(
    lig_pos: np.ndarray,
    receptor: ReceptorData,
    receptor_graph: ReceptorGraph,
    cutoff: float,
    *,
    all_atoms: bool = False,
) -> CroppedReceptor:
    """
    Crop receptor residues (and optional heavy atoms) beyond ``cutoff`` Å from ligand.

    Matches upstream ``gcorso/DiffDock`` ``utils/utils.py:crop_beyond`` verbatim: keeps
    every residue ``r`` satisfying ``any_l ||rec_pos[r] - lig_pos[l]||^2 < cutoff^2`` in
    ``float32``, and removes boundary edges via :func:`subgraph_relabel`.

    Sets ``all_residues_kept = bool(residues_to_keep.all())`` so callers know when
    precomputed full-receptor ``rec_emb_layers`` embeddings can be reused bit-identically.

    :param lig_pos: Ligand heavy-atom coordinates of shape ``(N_lig, 3)``.
    :param receptor: Parsed ``ReceptorData`` instance.
    :param receptor_graph: Static ``ReceptorGraph`` built from ``receptor``.
    :param cutoff: Distance cutoff in Ångströms for retaining receptor residues.
    :param all_atoms: Also crop and relabel receptor heavy-atom arrays and edges when ``True``.
    :return: :class:`CroppedReceptor` holding retained coordinates, features, and relabeled edges.
    :raises ValueError: If ``all_atoms=True`` and all-atom receptor/graph arrays are missing.
    """
    lig_f32 = np.asarray(lig_pos, dtype=np.float32)
    rec_f32 = np.asarray(receptor.ca_coords, dtype=np.float32)
    n_rec = int(rec_f32.shape[0])
    cutoff_sq = np.float32(cutoff) ** np.float32(2.0)

    if n_rec == 0 or lig_f32.shape[0] == 0:
        residues_to_keep = np.zeros((n_rec,), dtype=bool)
    elif n_rec * int(lig_f32.shape[0]) <= 200_000:
        diff = rec_f32[:, None, :] - lig_f32[None, :, :]
        dist_sq = np.sum(diff * diff, axis=-1)
        residues_to_keep = np.any(dist_sq < cutoff_sq, axis=1)
    else:
        # Chunked exact squared-distance computation for very large receptors.
        residues_to_keep = np.zeros((n_rec,), dtype=bool)
        chunk_size = 512
        for start in range(0, n_rec, chunk_size):
            end = min(n_rec, start + chunk_size)
            diff = rec_f32[start:end, None, :] - lig_f32[None, :, :]
            dist_sq = np.sum(diff * diff, axis=-1)
            residues_to_keep[start:end] = np.any(dist_sq < cutoff_sq, axis=1)

    all_kept = bool(np.all(residues_to_keep))
    if all_kept:
        kept_ca, kept_res_feats, kept_rec_edges = (
            rec_f32, receptor.residue_features, receptor_graph.rec_edge_index
        )
    else:
        kept_ca = rec_f32[residues_to_keep]
        kept_res_feats = receptor.residue_features[residues_to_keep]
        kept_rec_edges = subgraph_relabel(receptor_graph.rec_edge_index, residues_to_keep)

    atom_coords = atom_features = atom_to_res_index = None
    atom_edge_index = atom_rec_edge_index = None
    if all_atoms:
        atom_coords, atom_features, atom_to_res_index = _resolve_receptor_atoms(
            receptor, require_features=True, require_to_res=True
        )
        assert atom_features is not None and atom_to_res_index is not None
        if receptor_graph.atom_edge_index is None or receptor_graph.atom_rec_edge_index is None:
            raise ValueError(
                "crop_beyond(all_atoms=True) requires ReceptorGraph built "
                "from all-atom ReceptorData"
            )
        if all_kept:
            atom_edge_index = receptor_graph.atom_edge_index
            atom_rec_edge_index = receptor_graph.atom_rec_edge_index
        else:
            atom_to_res = receptor_graph.atom_rec_edge_index[1]
            atoms_to_keep = residues_to_keep[atom_to_res]
            rec_remapper = np.cumsum(residues_to_keep.astype(np.int64)) - 1
            atom_to_res_index = rec_remapper[atom_to_res][atoms_to_keep]
            atom_rec_edge_index = np.stack(
                [np.arange(atom_to_res_index.shape[0], dtype=np.int64), atom_to_res_index], axis=0
            )
            atom_edge_index = subgraph_relabel(receptor_graph.atom_edge_index, atoms_to_keep)
            atom_coords, atom_features = atom_coords[atoms_to_keep], atom_features[atoms_to_keep]

    return CroppedReceptor(
        ca_coords=kept_ca,
        residue_features=kept_res_feats,
        rec_edge_index=kept_rec_edges,
        residues_to_keep=residues_to_keep,
        all_residues_kept=all_kept,
        atom_coords=atom_coords,
        atom_features=atom_features,
        atom_to_res_index=atom_to_res_index,
        atom_edge_index=atom_edge_index,
        atom_rec_edge_index=atom_rec_edge_index,
    )


def compute_cross_cutoff(
    tr_sigma: float,
    *,
    dynamic_max_cross: bool = True,
    cross_max_distance: float = 80.0,
    cross_cutoff_weight: float = 3.0,
    cross_cutoff_bias: float = 20.0,
) -> float:
    """
    Compute ligand-receptor cross-edge radius matching upstream ``CGModel``/``AAOldModel``.

    :param tr_sigma: Current translational noise level ``sigma_tr``.
    :param dynamic_max_cross: Compute dynamic cutoff ``tr_sigma * weight + bias`` when ``True``.
    :param cross_max_distance: Static fallback cutoff in Ångströms when ``dynamic_max_cross=False``.
    :param cross_cutoff_weight: Multiplier on ``tr_sigma`` for dynamic cross cutoff.
    :param cross_cutoff_bias: Additive offset in Ångströms for dynamic cross cutoff.
    :return: Effective cross-edge cutoff radius in Ångströms.
    """
    if dynamic_max_cross:
        return float(tr_sigma) * float(cross_cutoff_weight) + float(cross_cutoff_bias)
    return float(cross_max_distance)


def build_ligand_dynamic_edges(
    ligand: LigandData,
    lig_pos: np.ndarray,
    *,
    lig_max_radius: float = 5.0,
    max_lig_radius_neighbors: int = 32,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Concatenate covalent ligand edges with dynamic ``radius_graph`` edges.

    Matches ``models/cg_model.py:477-482`` and ``models/old_aa_model.py:369-382``:
    covalent edges keep their 4-dim one-hot bond features; dynamic radius edges receive
    4-dim zero vectors.

    :param ligand: Featurized ``LigandData`` supplying covalent edges and bond features.
    :param lig_pos: Current ligand heavy-atom coordinates of shape ``(N_lig, 3)``.
    :param lig_max_radius: Dynamic radius-graph cutoff in Ångströms (default ``5.0``).
    :param max_lig_radius_neighbors: Maximum radius neighbors per ligand atom (default ``32``).
    :return: Tuple ``(edge_index, edge_attr)`` of shapes ``(2, E_lig)`` (``int64``) and
        ``(E_lig, 4)`` (``float32``).
    """
    radius_edges = radius_graph(
        lig_pos,
        r=lig_max_radius,
        loop=False,
        max_num_neighbors=max_lig_radius_neighbors,
        flow="source_to_target",
    )
    edge_index = np.concatenate([ligand.edge_index, radius_edges], axis=1).astype(np.int64)
    rad_zeros = np.zeros(
        (radius_edges.shape[1], IN_LIG_EDGE_FEATURES), dtype=np.float32
    )
    edge_attr = np.concatenate([ligand.edge_attr, rad_zeros], axis=0).astype(np.float32)
    return edge_index, edge_attr


def build_torsion_bond_graph(
    ligand: LigandData,
    lig_pos: np.ndarray,
    *,
    lig_max_radius: float = 5.0,
    max_tor_neighbors: int = 32,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Build rotatable-bond center neighborhood edges matching ``CGModel.build_bond_conv_graph``.

    Handles rigid ligands (``num_rot_bonds == 0``) cleanly by returning empty arrays.

    :param ligand: Featurized ``LigandData`` supplying rotatable-bond masks and edge indices.
    :param lig_pos: Current ligand heavy-atom coordinates of shape ``(N_lig, 3)``.
    :param lig_max_radius: Radius cutoff around each rotatable-bond midpoint in Ångströms.
    :param max_tor_neighbors: Maximum ligand atom neighbors per rotatable bond midpoint.
    :return: Tuple ``(tor_bonds, tor_bond_pos, tor_edge_index)`` of shapes ``(2, K)``,
        ``(K, 3)``, and ``(2, E_tor)``.
    """
    if ligand.num_rot_bonds == 0:
        return (
            np.zeros((2, 0), dtype=np.int64),
            np.zeros((0, 3), dtype=np.float32),
            np.zeros((2, 0), dtype=np.int64),
        )

    pos_f32 = np.asarray(lig_pos, dtype=np.float32)
    tor_bonds = ligand.edge_index[:, ligand.edge_mask].astype(np.int64)
    tor_bond_pos = (0.5 * (pos_f32[tor_bonds[0]] + pos_f32[tor_bonds[1]])).astype(np.float32)
    tor_edge_index = radius(
        x=pos_f32,
        y=tor_bond_pos,
        r=lig_max_radius,
        max_num_neighbors=max_tor_neighbors,
    )
    return tor_bonds, tor_bond_pos, tor_edge_index


def _prepare_step_receptor(
    lig_pos: np.ndarray,
    receptor: ReceptorData,
    receptor_graph: ReceptorGraph,
    tr_sigma: float,
    *,
    cross_cutoff_weight: float,
    crop_beyond_cutoff: float | None,
    all_atoms: bool,
    caller: str,
) -> CroppedReceptor:
    """Validate and optionally crop receptor arrays for a step-graph builder.

    :param lig_pos: Ligand heavy-atom coordinates, shape ``(N_lig, 3)``.
    :param receptor: Parsed or pocket-cropped ``ReceptorData``.
    :param receptor_graph: Static ``ReceptorGraph`` built from ``receptor``.
    :param tr_sigma: Current translational noise level ``sigma_tr``.
    :param cross_cutoff_weight: Multiplier on ``tr_sigma`` for dynamic crop cutoff.
    :param crop_beyond_cutoff: Optional dynamic receptor cropping bias in Ångströms, or ``None``.
    :param all_atoms: Validate and include all-atom receptor arrays when ``True``.
    :param caller: Public caller name used in ``ValueError`` diagnostics.
    :return: ``CroppedReceptor`` holding active residue (and optional atom) arrays.
    :raises ValueError: If ``all_atoms=True`` and receptor/graph all-atom data is missing.
    """
    if all_atoms:
        if not receptor.all_atoms:
            raise ValueError(f"{caller} requires ReceptorData parsed with all_atoms=True")
        if receptor_graph.atom_edge_index is None or receptor_graph.atom_rec_edge_index is None:
            raise ValueError(
                f"{caller} requires ReceptorGraph built from an all_atoms ReceptorData"
            )

    if crop_beyond_cutoff is not None:
        crop_cutoff = float(tr_sigma) * float(cross_cutoff_weight) + float(crop_beyond_cutoff)
        return crop_beyond(lig_pos, receptor, receptor_graph, crop_cutoff, all_atoms=all_atoms)

    atom_coords, atom_feats, atom_to_res = (
        _resolve_receptor_atoms(receptor, require_features=True, require_to_res=False)
        if all_atoms
        else (None, None, None)
    )
    return CroppedReceptor(
        ca_coords=receptor.ca_coords,
        residue_features=receptor.residue_features,
        rec_edge_index=receptor_graph.rec_edge_index,
        residues_to_keep=np.ones((receptor.num_residues,), dtype=bool),
        all_residues_kept=True,
        atom_coords=atom_coords,
        atom_features=atom_feats,
        atom_to_res_index=atom_to_res,
        atom_edge_index=receptor_graph.atom_edge_index if all_atoms else None,
        atom_rec_edge_index=receptor_graph.atom_rec_edge_index if all_atoms else None,
    )


def _build_step_graph_parts(
    ligand: LigandData,
    receptor: ReceptorData,
    receptor_graph: ReceptorGraph,
    lig_pos: np.ndarray,
    tr_sigma: float,
    *,
    lig_max_radius: float,
    dynamic_max_cross: bool,
    cross_max_distance: float,
    cross_cutoff_weight: float,
    cross_cutoff_bias: float,
    crop_beyond_cutoff: float | None,
    max_lig_radius_neighbors: int,
    max_cross_neighbors: int,
    all_atoms: bool,
    include_torsion: bool,
    caller: str,
    max_tor_neighbors: int = 32,
) -> dict[str, Any]:
    """Build shared graph arrays for score, confidence, and all-atom step builders.

    :param ligand: Featurized ``LigandData``.
    :param receptor: Parsed or pocket-cropped ``ReceptorData``.
    :param receptor_graph: Static ``ReceptorGraph`` built from ``receptor``.
    :param lig_pos: Ligand heavy-atom coordinates, shape ``(N_lig, 3)``.
    :param tr_sigma: Current translational noise level ``sigma_tr``.
    :param lig_max_radius: Cutoff radius in Ångströms for ``lig``, ``la``, and torsion edges.
    :param dynamic_max_cross: Use dynamic ``tr_sigma`` cutoff for ``lr`` edges when ``True``.
    :param cross_max_distance: Static fallback ``lr`` cutoff in Ångströms.
    :param cross_cutoff_weight: Multiplier on ``tr_sigma`` for dynamic cross/crop cutoffs.
    :param cross_cutoff_bias: Additive bias in Ångströms for dynamic ``lr`` cross cutoff.
    :param crop_beyond_cutoff: Optional dynamic receptor cropping bias in Ångströms.
    :param max_lig_radius_neighbors: Maximum radius neighbors per ligand atom.
    :param max_cross_neighbors: Maximum neighbors per ligand atom for ``lr`` / ``la`` searches.
    :param all_atoms: Include receptor heavy-atom arrays and ``la``/``ar`` edges when ``True``.
    :param include_torsion: Include rotatable-bond neighborhood arrays when ``True``.
    :param caller: Public builder name for validation error messages.
    :param max_tor_neighbors: Maximum ligand atom neighbors per rotatable bond midpoint.
    :return: Field mapping ready to unpack into the target step-graph dataclass.
    :raises ValueError: If ``all_atoms=True`` and all-atom receptor/graph data is missing.
    """
    step_rec = _prepare_step_receptor(
        lig_pos, receptor, receptor_graph, tr_sigma,
        cross_cutoff_weight=cross_cutoff_weight, crop_beyond_cutoff=crop_beyond_cutoff,
        all_atoms=all_atoms, caller=caller,
    )
    pos_f32 = np.asarray(lig_pos, dtype=np.float32)
    lig_edge_index, lig_edge_attr = build_ligand_dynamic_edges(
        ligand, pos_f32,
        lig_max_radius=lig_max_radius, max_lig_radius_neighbors=max_lig_radius_neighbors,
    )
    cross_cutoff = compute_cross_cutoff(
        tr_sigma, dynamic_max_cross=dynamic_max_cross, cross_max_distance=cross_max_distance,
        cross_cutoff_weight=cross_cutoff_weight, cross_cutoff_bias=cross_cutoff_bias,
    )
    lr_edge_index = radius(
        x=step_rec.ca_coords, y=pos_f32, r=cross_cutoff, max_num_neighbors=max_cross_neighbors,
    )
    parts: dict[str, Any] = {
        "lig_pos": pos_f32,
        "rec_pos": step_rec.ca_coords,
        "rec_residue_features": step_rec.residue_features,
        "residues_to_keep": step_rec.residues_to_keep,
        "all_residues_kept": step_rec.all_residues_kept,
        "lig_edge_index": lig_edge_index,
        "lig_edge_attr": lig_edge_attr,
        "rec_edge_index": step_rec.rec_edge_index,
        "lr_edge_index": lr_edge_index,
        "cross_cutoff": cross_cutoff,
    }
    if all_atoms:
        assert step_rec.atom_coords is not None and step_rec.atom_features is not None
        assert step_rec.atom_edge_index is not None and step_rec.atom_rec_edge_index is not None
        parts.update(
            atom_pos=step_rec.atom_coords,
            atom_features=step_rec.atom_features,
            atom_edge_index=step_rec.atom_edge_index,
            la_edge_index=radius(
                x=step_rec.atom_coords, y=pos_f32,
                r=lig_max_radius, max_num_neighbors=max_cross_neighbors,
            ),
            ar_edge_index=step_rec.atom_rec_edge_index,
        )
    if include_torsion:
        tor_bonds, tor_bond_pos, tor_edge_index = build_torsion_bond_graph(
            ligand, pos_f32, lig_max_radius=lig_max_radius, max_tor_neighbors=max_tor_neighbors,
        )
        parts.update(tor_bonds=tor_bonds, tor_bond_pos=tor_bond_pos, tor_edge_index=tor_edge_index)
    return parts


def build_score_graph(
    ligand: LigandData,
    receptor: ReceptorData,
    receptor_graph: ReceptorGraph,
    lig_pos: np.ndarray,
    tr_sigma: float,
    *,
    lig_max_radius: float = 5.0,
    dynamic_max_cross: bool = True,
    cross_max_distance: float = 80.0,
    cross_cutoff_weight: float = 3.0,
    cross_cutoff_bias: float = 20.0,
    crop_beyond_cutoff: float | None = 20.0,
    max_lig_radius_neighbors: int = 32,
    max_cross_neighbors: int = 10000,
    max_tor_neighbors: int = 32,
) -> ScoreStepGraph:
    """
    Construct all eager edges for one DiffDock-L ``CGModel`` diffusion step.

    Performs dynamic diffusion cropping ``tr_sigma * 3 + crop_beyond_cutoff`` (matching
    ``utils/sampling.py:104-109``) when ``crop_beyond_cutoff is not None``, builds
    ``lig-lig`` (covalent + radius), ``lr`` cross-edges, and torsion bond neighborhood
    edges.

    :param ligand: Featurized ``LigandData``.
    :param receptor: Parsed ``ReceptorData``.
    :param receptor_graph: Static ``ReceptorGraph`` built from ``receptor``.
    :param lig_pos: Current ligand heavy-atom coordinates, shape ``(N_lig, 3)``.
    :param tr_sigma: Current translational noise level ``sigma_tr``.
    :param lig_max_radius: Radius cutoff in Ångströms for ``lig-lig`` and torsion edges.
    :param dynamic_max_cross: Compute dynamic ``lr`` cutoff from ``tr_sigma`` when ``True``.
    :param cross_max_distance: Static fallback ``lr`` cutoff in Ångströms.
    :param cross_cutoff_weight: Multiplier on ``tr_sigma`` for dynamic cross/crop cutoffs.
    :param cross_cutoff_bias: Additive offset in Ångströms for dynamic ``lr`` cross cutoff.
    :param crop_beyond_cutoff: Optional dynamic receptor cropping bias in Ångströms, or ``None``.
    :param max_lig_radius_neighbors: Maximum radius neighbors per ligand atom (default ``32``).
    :param max_cross_neighbors: Maximum neighbors per ligand atom for ``lr`` search.
    :param max_tor_neighbors: Maximum ligand atom neighbors per rotatable bond midpoint.
    :return: Populated :class:`ScoreStepGraph` for the current diffusion step.
    """
    return ScoreStepGraph(
        **_build_step_graph_parts(
            ligand, receptor, receptor_graph, lig_pos, tr_sigma,
            lig_max_radius=lig_max_radius, dynamic_max_cross=dynamic_max_cross,
            cross_max_distance=cross_max_distance, cross_cutoff_weight=cross_cutoff_weight,
            cross_cutoff_bias=cross_cutoff_bias, crop_beyond_cutoff=crop_beyond_cutoff,
            max_lig_radius_neighbors=max_lig_radius_neighbors,
            max_cross_neighbors=max_cross_neighbors, all_atoms=False, include_torsion=True,
            caller="build_score_graph", max_tor_neighbors=max_tor_neighbors,
        )
    )


def build_confidence_graph(
    ligand: LigandData,
    receptor: ReceptorData,
    receptor_graph: ReceptorGraph,
    lig_pos: np.ndarray,
    *,
    lig_max_radius: float = 5.0,
    dynamic_max_cross: bool = True,
    cross_max_distance: float = 80.0,
    cross_cutoff_weight: float = 3.0,
    cross_cutoff_bias: float = 20.0,
    tr_sigma: float = 0.0,
    crop_beyond_cutoff: float | None = None,
    max_lig_radius_neighbors: int = 32,
    max_cross_neighbors: int = 10000,
) -> ConfidenceGraph:
    """
    Construct all eager all-atom edges for ``AAOldModel`` confidence scoring.

    Matches official DiffDock v1.1 ``confidence_model/model_parameters.yml`` and
    ``models/old_aa_model.py`` verbatim:
    - Evaluates at ``t = 0`` (``tr_sigma = 0.0``) with ``dynamic_max_cross = True``,
      yielding ``lr`` cross-edges within ``20.0 Å`` and ``la`` cross-edges within
      ``5.0 Å``, while keeping all receptor residues/atoms when ``crop_beyond_cutoff``
      is ``None`` (default, matching ``confidence_model/model_parameters.yml``).
    - Also supports optional ``crop_beyond_cutoff`` (e.g., ``20.0``) if configured by a
      custom user checkpoint (cropping at ``tr_sigma * cross_cutoff_weight + crop_beyond_cutoff``).

    :param ligand: Featurized ``LigandData``.
    :param receptor: All-atom ``ReceptorData``.
    :param receptor_graph: Static all-atom ``ReceptorGraph`` built from ``receptor``.
    :param lig_pos: Ligand heavy-atom coordinates, shape ``(N_lig, 3)``.
    :param lig_max_radius: Radius cutoff in Ångströms for ``lig-lig`` and ``la`` cross edges.
    :param dynamic_max_cross: Compute dynamic ``lr`` cutoff from ``tr_sigma`` when ``True``.
    :param cross_max_distance: Static fallback ``lr`` cutoff in Ångströms.
    :param cross_cutoff_weight: Multiplier on ``tr_sigma`` for dynamic cross/crop cutoffs.
    :param cross_cutoff_bias: Additive offset in Ångströms for dynamic ``lr`` cross cutoff.
    :param tr_sigma: Translational noise level (``0.0`` for final pose confidence scoring).
    :param crop_beyond_cutoff: Optional receptor cropping bias in Ångströms, or ``None``.
    :param max_lig_radius_neighbors: Maximum radius neighbors per ligand atom (default ``32``).
    :param max_cross_neighbors: Maximum neighbors per ligand atom for ``lr``/``la`` searches.
    :return: Populated :class:`ConfidenceGraph` ready for ``DiffDockConfidenceModel``.
    :raises ValueError: If ``receptor`` or ``receptor_graph`` lacks all-atom data.
    """
    return ConfidenceGraph(
        **_build_step_graph_parts(
            ligand, receptor, receptor_graph, lig_pos, tr_sigma,
            lig_max_radius=lig_max_radius, dynamic_max_cross=dynamic_max_cross,
            cross_max_distance=cross_max_distance, cross_cutoff_weight=cross_cutoff_weight,
            cross_cutoff_bias=cross_cutoff_bias, crop_beyond_cutoff=crop_beyond_cutoff,
            max_lig_radius_neighbors=max_lig_radius_neighbors,
            max_cross_neighbors=max_cross_neighbors, all_atoms=True, include_torsion=False,
            caller="build_confidence_graph",
        )
    )


def build_all_atom_score_graph(
    ligand: LigandData,
    receptor: ReceptorData,
    receptor_graph: ReceptorGraph,
    lig_pos: np.ndarray,
    tr_sigma: float,
    *,
    lig_max_radius: float = 5.0,
    dynamic_max_cross: bool = True,
    cross_max_distance: float = 80.0,
    cross_cutoff_weight: float = 3.0,
    cross_cutoff_bias: float = 20.0,
    crop_beyond_cutoff: float | None = None,
    max_lig_radius_neighbors: int = 32,
    max_cross_neighbors: int = 10000,
    max_tor_neighbors: int = 32,
) -> AllAtomScoreStepGraph:
    """
    Construct all eager all-atom edges for one DiffDock-Pocket score diffusion step.

    Combines the 6 all-atom edge sets (``lig``, ``rec``, ``atom``, ``lr``, ``la``,
    ``ar``) with :func:`build_torsion_bond_graph` (``tor_bonds``, ``tor_bond_pos``,
    ``tor_edge_index``) and dynamic ``tr_sigma`` cross-edge cutoff
    (``tr_sigma * cross_cutoff_weight + cross_cutoff_bias``), matching
    ``DiffDock-Pocket/models/all_atom_score_model.py`` verbatim (including empty
    ``(2, 0)`` ``la_edge_index`` when the ligand is beyond ``lig_max_radius`` from
    receptor atoms at high noise, and rigid ligands with 0 rotatable bonds).

    :param ligand: Featurized ``LigandData``.
    :param receptor: All-atom ``ReceptorData`` (typically pocket-cropped via
        :func:`diffdock_mlx.featurization.protein.crop_receptor_to_pocket`).
    :param receptor_graph: Static ``ReceptorGraph`` built from ``receptor``.
    :param lig_pos: Current ligand heavy-atom coordinates in the receptor frame,
        shape ``(N_lig, 3)``.
    :param tr_sigma: Current translational noise level ``sigma_tr`` used to compute the
        dynamic ``lr`` cross cutoff.
    :param lig_max_radius: Radius cutoff in Ångströms for ``lig-lig`` radius edges,
        ``la`` cross edges, and torsion bond neighborhood edges (default ``5.0``).
    :param dynamic_max_cross: If ``True`` (default), compute ``lr`` cutoff dynamically
        as ``tr_sigma * cross_cutoff_weight + cross_cutoff_bias``; else use
        ``cross_max_distance``.
    :param cross_max_distance: Static fallback ``lr`` cutoff in Ångströms when
        ``dynamic_max_cross=False`` (default ``80.0``).
    :param cross_cutoff_weight: Multiplier on ``tr_sigma`` for dynamic cross cutoff
        (default ``3.0``).
    :param cross_cutoff_bias: Additive offset in Ångströms for dynamic cross cutoff
        (default ``20.0``).
    :param crop_beyond_cutoff: Optional per-step dynamic receptor cropping bias in
        Ångströms (default ``None``, since pocket receptors are pre-cropped).
    :param max_lig_radius_neighbors: Max radius neighbors per ligand atom (default ``32``).
    :param max_cross_neighbors: Max neighbors per ligand atom for ``lr`` / ``la``
        bipartite radius searches (default ``10000``).
    :param max_tor_neighbors: Max ligand atom neighbors per rotatable bond midpoint
        (default ``32``).
    :return: ``AllAtomScoreStepGraph`` containing all 6 all-atom edge sets plus
        torsion bond graph arrays.
    :raises ValueError: If ``receptor`` or ``receptor_graph`` lacks all-atom data.
    """
    return AllAtomScoreStepGraph(
        **_build_step_graph_parts(
            ligand, receptor, receptor_graph, lig_pos, tr_sigma,
            lig_max_radius=lig_max_radius, dynamic_max_cross=dynamic_max_cross,
            cross_max_distance=cross_max_distance, cross_cutoff_weight=cross_cutoff_weight,
            cross_cutoff_bias=cross_cutoff_bias, crop_beyond_cutoff=crop_beyond_cutoff,
            max_lig_radius_neighbors=max_lig_radius_neighbors,
            max_cross_neighbors=max_cross_neighbors, all_atoms=True, include_torsion=True,
            caller="build_all_atom_score_graph", max_tor_neighbors=max_tor_neighbors,
        )
    )


__all__ = [
    "EDGE_BUCKETS",
    "AllAtomScoreStepGraph",
    "ConfidenceGraph",
    "CroppedReceptor",
    "PaddedEdges",
    "ReceptorGraph",
    "ScoreStepGraph",
    "build_all_atom_score_graph",
    "build_confidence_graph",
    "build_ligand_dynamic_edges",
    "build_receptor_graph",
    "build_score_graph",
    "build_torsion_bond_graph",
    "compute_cross_cutoff",
    "crop_beyond",
    "knn_graph",
    "pad_diffdock_edges",
    "pad_edges_to_bucket",
    "radius",
    "radius_graph",
    "select_edge_bucket",
    "subgraph_relabel",
]
