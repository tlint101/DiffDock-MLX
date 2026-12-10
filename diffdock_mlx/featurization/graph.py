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

import mlx.core as mx
import numpy as np
from scipy.spatial import cKDTree

from diffdock_mlx.featurization.ligand import IN_LIG_EDGE_FEATURES, LigandData
from diffdock_mlx.featurization.protein import ReceptorData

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
        may be reused bit-identically in Phase 3).
    :ivar atom_coords: Kept heavy-atom coordinates when ``all_atoms=True``; else ``None``.
    :ivar atom_features: Kept heavy-atom features when ``all_atoms=True``; else ``None``.
    :ivar atom_to_res_index: Relabeled atom->residue map when ``all_atoms=True``; else ``None``.
    :ivar atom_edge_index: Relabeled ``atom-atom`` edges when ``all_atoms=True``; else ``None``.
    :ivar atom_rec_edge_index: Relabeled ``atom-rec`` edges when ``all_atoms=True``; else ``None``.
    :ivar atoms_to_keep: Boolean mask over original heavy atoms when ``all_atoms=True``; else ``None``.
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
    atoms_to_keep: np.ndarray | None = None


@dataclass
class ScoreStepGraph:
    """Eagerly constructed heterogeneous graph for one ``CGModel`` diffusion step.

    All ``edge_index`` arrays use upstream DiffDock ``(2, E)`` convention
    ``[receiver, sender]`` where messages flow ``edge_index[1] -> edge_index[0]``.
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
    crop_cutoff: float | None


@dataclass
class ConfidenceGraph:
    """Eagerly constructed all-atom heterogeneous graph for ``AAOldModel`` confidence scoring.

    All ``edge_index`` arrays use upstream DiffDock ``(2, E)`` convention
    ``[receiver, sender]`` where messages flow ``edge_index[1] -> edge_index[0]``.
    Reversed edge types (``al``, ``rl``, ``ra``) are obtained by flipping ``la``, ``lr``,
    and ``ar`` (with **un-negated** spherical harmonics matching ``models/old_aa_model.py``).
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


def select_edge_bucket(num_edges: int) -> int:
    """Select the smallest fixed edge bucket ``>= num_edges``.

    Uses ``(64, 128, 256, 512, 1024, 2048, 4096, 8192)`` and falls back to the next
    multiple of ``1024`` above ``8192`` so large receptors and all-atom graphs never
    overflow.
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
    """Pad dynamic edge arrays up to a fixed bucket enforcing all 5 mandatory invariants.

    Invariants enforced simultaneously:
    1. Padded ``edge_src = 0`` (always in-bounds for Metal gather; guards ``n_src == 0``).
    2. Padded ``edge_dst = n_dst`` (routed into sink index ``n_dst`` in ``scatter_sum`` /
       ``scatter_mean``, sliced ``[:n_dst]`` before residual & BatchNorm). Also exposes
       ``edge_dst_gather`` padded to ``0`` for safe receiver-scalar gathers in edge MLPs.
    3. Padded ``edge_vec = [1.0, 0.0, 0.0]`` and finite dummy ``edge_dist = 1.0``
       (prevents ``0 / 0 = NaN`` inside normalized spherical harmonics & RBF smearing).
    4. ``edge_mask`` is ``1.0`` on real edges and ``0.0`` on padded edges.
    5. Per-node degrees in ``scatter_mean`` are computed strictly from ``edge_mask``.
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
        return PaddedEdges(
            edge_src=mx.array(padded_src),
            edge_dst=mx.array(padded_dst),
            edge_dst_gather=mx.array(padded_dst_gather),
            edge_vec=mx.array(padded_vec),
            edge_dist=mx.array(padded_dist),
            edge_mask=mx.array(edge_mask),
            edge_attr=mx.array(padded_attr) if padded_attr is not None else None,
            num_real_edges=num_real,
            bucket_size=target_bucket,
            n_src=n_src,
            n_dst=n_dst,
        )

    return PaddedEdges(
        edge_src=padded_src,
        edge_dst=padded_dst,
        edge_dst_gather=padded_dst_gather,
        edge_vec=padded_vec,
        edge_dist=padded_dist,
        edge_mask=edge_mask,
        edge_attr=padded_attr,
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
    negate_vec: bool = False,
    bucket_size: int | None = None,
    as_mlx: bool = True,
) -> PaddedEdges:
    """Convert upstream DiffDock ``edge_index = [receiver, sender]`` to ``PaddedEdges``.

    Upstream ``TensorProductConvLayer`` / ``OldTensorProductConvLayer`` unpacks
    ``edge_src, edge_dst = edge_index``, gathers ``node_attr[edge_dst]``, computes
    ``edge_vec = pos[edge_dst] - pos[edge_src]``, and scatters onto ``edge_src``.
    This bridge maps:
    - ``PaddedEdges.edge_src`` <- ``edge_index[1]`` (sender / gather source, padded ``0``)
    - ``PaddedEdges.edge_dst`` <- ``edge_index[0]`` (receiver / scatter target, padded ``n_dst``)
    - ``PaddedEdges.edge_vec`` <- ``pos_sender[edge_index[1]] - pos_receiver[edge_index[0]]``
      (negated when ``negate_vec=True``, e.g., for ``CGModel`` reversed ``rl`` edges).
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
        if negate_vec:
            edge_vec = -edge_vec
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
    if flow not in ("source_to_target", "target_to_source"):
        raise ValueError(f"flow must be 'source_to_target' or 'target_to_source', got {flow!r}")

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

    row = np.concatenate(rows_list, axis=0)
    col = np.concatenate(cols_list, axis=0)
    if flow == "source_to_target":
        return np.stack([col, row], axis=0)
    return np.stack([row, col], axis=0)


def radius_graph(
    pos: np.ndarray,
    r: float,
    *,
    loop: bool = False,
    max_num_neighbors: int = 32,
    flow: str = "source_to_target",
    connect_isolated: bool = False,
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
    :param connect_isolated: If ``True`` and a node has zero neighbors within ``r`` (with
        ``N > 1``), connect it to its single closest other node (matching upstream
        ``datasets/process_mols.py`` when ``knn_only_graph=False``).
    :return: ``edge_index`` of shape ``(2, E)``, ``int64``.
    :raises ValueError: If ``flow`` is not ``'source_to_target'`` or ``'target_to_source'``.
    """
    if flow not in ("source_to_target", "target_to_source"):
        raise ValueError(f"flow must be 'source_to_target' or 'target_to_source', got {flow!r}")

    coords = np.asarray(pos, dtype=np.float32)
    n = int(coords.shape[0])
    if n == 0 or max_num_neighbors <= 0 or r <= 0.0:
        return np.zeros((2, 0), dtype=np.int64)

    tree = cKDTree(coords)
    # Query with tiny float32 margin, then filter strictly `dist_f32 < r`.
    query_r = float(r) * (1.0 + 1e-6)
    ball_lists = tree.query_ball_point(coords, query_r)
    r_f32 = np.float32(r)

    rows_list: list[np.ndarray] = []
    cols_list: list[np.ndarray] = []
    for i, raw_nbrs in enumerate(ball_lists):
        cand = np.asarray(raw_nbrs, dtype=np.int64)
        if not loop:
            cand = cand[cand != i]
        if cand.size > 0:
            dists = np.linalg.norm(coords[cand] - coords[i], axis=-1).astype(np.float32)
            cand = cand[dists < r_f32]
            dists = dists[dists < r_f32]
            if cand.size > 0:
                order = np.lexsort((cand, dists))[:max_num_neighbors]
                cand = cand[order]

        if cand.size == 0 and connect_isolated and n > 1:
            dists_all = np.linalg.norm(coords - coords[i], axis=-1).astype(np.float32)
            dists_all[i] = np.inf
            cand = np.asarray([int(np.argmin(dists_all))], dtype=np.int64)

        if cand.size > 0:
            rows_list.append(np.full((cand.size,), i, dtype=np.int64))
            cols_list.append(cand)

    if not rows_list:
        return np.zeros((2, 0), dtype=np.int64)

    row = np.concatenate(rows_list, axis=0)
    col = np.concatenate(cols_list, axis=0)
    if flow == "source_to_target":
        return np.stack([col, row], axis=0)
    return np.stack([row, col], axis=0)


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
    x_coords = np.asarray(x, dtype=np.float32)
    y_coords = np.asarray(y, dtype=np.float32)
    if x_coords.shape[0] == 0 or y_coords.shape[0] == 0 or max_num_neighbors <= 0 or r <= 0.0:
        return np.zeros((2, 0), dtype=np.int64)

    tree = cKDTree(x_coords)
    query_r = float(r) * (1.0 + 1e-6)
    ball_lists = tree.query_ball_point(y_coords, query_r)
    r_f32 = np.float32(r)

    rows_list: list[np.ndarray] = []
    cols_list: list[np.ndarray] = []
    for i, raw_nbrs in enumerate(ball_lists):
        if not raw_nbrs:
            continue
        cand = np.asarray(raw_nbrs, dtype=np.int64)
        dists = np.linalg.norm(x_coords[cand] - y_coords[i], axis=-1).astype(np.float32)
        keep = dists < r_f32
        cand = cand[keep]
        dists = dists[keep]
        if cand.size == 0:
            continue
        order = np.lexsort((cand, dists))[:max_num_neighbors]
        nbrs = cand[order]
        rows_list.append(np.full((nbrs.size,), i, dtype=np.int64))
        cols_list.append(nbrs)

    if not rows_list:
        return np.zeros((2, 0), dtype=np.int64)
    return np.stack(
        [np.concatenate(rows_list, axis=0), np.concatenate(cols_list, axis=0)],
        axis=0,
    )


def build_receptor_graph(
    receptor: ReceptorData,
    *,
    receptor_radius: float = 15.0,
    c_alpha_max_neighbors: int | None = 24,
    atom_radius: float = 5.0,
    atom_max_neighbors: int | None = 8,
    knn_only_graph: bool = True,
) -> ReceptorGraph:
    """Build static intra-receptor C-alpha (and optional all-atom) edges.

    Matches ``.ref/DiffDock/datasets/process_mols.py:new_extract_receptor_structure``
    and ``inference.py:180,195`` (where ``knn_only_graph=True`` for both official
    v1.1.3 score and confidence models).
    """
    if knn_only_graph:
        k_ca = int(c_alpha_max_neighbors) if c_alpha_max_neighbors else 32
        rec_edge_index = knn_graph(
            receptor.ca_coords, k=k_ca, loop=False, flow="source_to_target"
        )
    else:
        max_ca = int(c_alpha_max_neighbors) if c_alpha_max_neighbors else 1000
        rec_edge_index = radius_graph(
            receptor.ca_coords,
            r=receptor_radius,
            loop=False,
            max_num_neighbors=max_ca,
            flow="source_to_target",
            connect_isolated=True,
        )

    if not receptor.all_atoms:
        return ReceptorGraph(rec_edge_index=rec_edge_index)

    assert receptor.atom_coords is not None
    assert receptor.atom_to_res_index is not None

    if knn_only_graph:
        k_atom = int(atom_max_neighbors) if atom_max_neighbors else 1000
        atom_edge_index = knn_graph(
            receptor.atom_coords, k=k_atom, loop=False, flow="source_to_target"
        )
    else:
        max_atom = int(atom_max_neighbors) if atom_max_neighbors else 1000
        atom_edge_index = radius_graph(
            receptor.atom_coords,
            r=atom_radius,
            loop=False,
            max_num_neighbors=max_atom,
            flow="source_to_target",
            connect_isolated=True,
        )

    atom_rec_edge_index = np.stack(
        [
            np.arange(receptor.num_atoms, dtype=np.int64),
            receptor.atom_to_res_index.astype(np.int64),
        ],
        axis=0,
    )

    return ReceptorGraph(
        rec_edge_index=rec_edge_index,
        atom_edge_index=atom_edge_index,
        atom_rec_edge_index=atom_rec_edge_index,
    )


def subgraph_relabel(edge_index: np.ndarray, node_mask: np.ndarray) -> np.ndarray:
    """Filter edges to nodes in ``node_mask`` and relabel endpoints to ``0 .. N_kept - 1``.

    Exact NumPy equivalent of ``torch_geometric.utils.subgraph(mask, edge_index, relabel_nodes=True)[0]``.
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
    """Crop receptor residues (and optional heavy atoms) beyond ``cutoff`` Å from ligand.

    Exact match to ``.ref/DiffDock/utils/utils.py:crop_beyond``: keeps every residue
    ``r`` satisfying ``any_l ||rec_pos[r] - lig_pos[l]||^2 < cutoff^2`` in ``float32``,
    and removes boundary edges via ``subgraph_relabel``.

    Returns ``residues_to_keep`` and ``all_residues_kept = bool(residues_to_keep.all())``
    so Phase 3 knows when full-receptor ``rec_emb_layers`` embeddings can be cached
    bit-identically.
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
        if not all_atoms:
            return CroppedReceptor(
                ca_coords=rec_f32,
                residue_features=receptor.residue_features,
                rec_edge_index=receptor_graph.rec_edge_index,
                residues_to_keep=residues_to_keep,
                all_residues_kept=True,
            )
        assert receptor.atom_coords is not None
        assert receptor.atom_features is not None
        assert receptor.atom_to_res_index is not None
        assert receptor_graph.atom_edge_index is not None
        assert receptor_graph.atom_rec_edge_index is not None
        return CroppedReceptor(
            ca_coords=rec_f32,
            residue_features=receptor.residue_features,
            rec_edge_index=receptor_graph.rec_edge_index,
            residues_to_keep=residues_to_keep,
            all_residues_kept=True,
            atom_coords=receptor.atom_coords,
            atom_features=receptor.atom_features,
            atom_to_res_index=receptor.atom_to_res_index,
            atom_edge_index=receptor_graph.atom_edge_index,
            atom_rec_edge_index=receptor_graph.atom_rec_edge_index,
            atoms_to_keep=np.ones((receptor.num_atoms,), dtype=bool),
        )

    kept_ca = rec_f32[residues_to_keep]
    kept_res_feats = receptor.residue_features[residues_to_keep]
    kept_rec_edges = subgraph_relabel(receptor_graph.rec_edge_index, residues_to_keep)

    if not all_atoms:
        return CroppedReceptor(
            ca_coords=kept_ca,
            residue_features=kept_res_feats,
            rec_edge_index=kept_rec_edges,
            residues_to_keep=residues_to_keep,
            all_residues_kept=False,
        )

    assert receptor.atom_coords is not None
    assert receptor.atom_features is not None
    assert receptor.atom_to_res_index is not None
    assert receptor_graph.atom_edge_index is not None
    assert receptor_graph.atom_rec_edge_index is not None

    atom_to_res = receptor_graph.atom_rec_edge_index[1]
    atoms_to_keep = residues_to_keep[atom_to_res]
    rec_remapper = np.cumsum(residues_to_keep.astype(np.int64)) - 1
    new_atom_to_res = rec_remapper[atom_to_res][atoms_to_keep]
    new_atom_rec_edges = np.stack(
        [np.arange(new_atom_to_res.shape[0], dtype=np.int64), new_atom_to_res],
        axis=0,
    )
    new_atom_edges = subgraph_relabel(receptor_graph.atom_edge_index, atoms_to_keep)

    return CroppedReceptor(
        ca_coords=kept_ca,
        residue_features=kept_res_feats,
        rec_edge_index=kept_rec_edges,
        residues_to_keep=residues_to_keep,
        all_residues_kept=False,
        atom_coords=receptor.atom_coords[atoms_to_keep],
        atom_features=receptor.atom_features[atoms_to_keep],
        atom_to_res_index=new_atom_to_res,
        atom_edge_index=new_atom_edges,
        atom_rec_edge_index=new_atom_rec_edges,
        atoms_to_keep=atoms_to_keep,
    )


def compute_cross_cutoff(
    tr_sigma: float,
    *,
    dynamic_max_cross: bool = True,
    cross_max_distance: float = 80.0,
    cross_cutoff_weight: float = 3.0,
    cross_cutoff_bias: float = 20.0,
) -> float:
    """Compute ligand-receptor cross-edge radius matching upstream ``CGModel``/``AAOldModel``."""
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
    """Concatenate covalent ligand edges with dynamic ``radius_graph`` edges.

    Matches ``models/cg_model.py:477-482`` and ``models/old_aa_model.py:369-382``:
    covalent edges keep their 4-dim one-hot bond features; dynamic radius edges receive
    4-dim zero vectors.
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
    """Build rotatable-bond center neighborhood edges matching ``CGModel.build_bond_conv_graph``.

    Handles rigid ligands (``num_rot_bonds == 0``) cleanly by returning empty arrays.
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
    """Construct all eager edges for one DiffDock-L ``CGModel`` diffusion step.

    Performs dynamic diffusion cropping ``tr_sigma * 3 + crop_beyond_cutoff`` (matching
    ``utils/sampling.py:104-109``) when ``crop_beyond_cutoff is not None``, builds
    ``lig-lig`` (covalent + radius), ``lr`` cross-edges, and torsion bond neighborhood
    edges.
    """
    pos_f32 = np.asarray(lig_pos, dtype=np.float32)

    if crop_beyond_cutoff is not None:
        crop_cutoff: float | None = (
            float(tr_sigma) * float(cross_cutoff_weight) + float(crop_beyond_cutoff)
        )
        cropped = crop_beyond(
            pos_f32, receptor, receptor_graph, crop_cutoff, all_atoms=False
        )
        rec_pos = cropped.ca_coords
        rec_feats = cropped.residue_features
        rec_edges = cropped.rec_edge_index
        residues_to_keep = cropped.residues_to_keep
        all_residues_kept = cropped.all_residues_kept
    else:
        crop_cutoff = None
        rec_pos = receptor.ca_coords
        rec_feats = receptor.residue_features
        rec_edges = receptor_graph.rec_edge_index
        residues_to_keep = np.ones((receptor.num_residues,), dtype=bool)
        all_residues_kept = True

    lig_edge_index, lig_edge_attr = build_ligand_dynamic_edges(
        ligand,
        pos_f32,
        lig_max_radius=lig_max_radius,
        max_lig_radius_neighbors=max_lig_radius_neighbors,
    )

    cross_cutoff = compute_cross_cutoff(
        tr_sigma,
        dynamic_max_cross=dynamic_max_cross,
        cross_max_distance=cross_max_distance,
        cross_cutoff_weight=cross_cutoff_weight,
        cross_cutoff_bias=cross_cutoff_bias,
    )
    lr_edge_index = radius(
        x=rec_pos,
        y=pos_f32,
        r=cross_cutoff,
        max_num_neighbors=max_cross_neighbors,
    )

    tor_bonds, tor_bond_pos, tor_edge_index = build_torsion_bond_graph(
        ligand,
        pos_f32,
        lig_max_radius=lig_max_radius,
        max_tor_neighbors=max_tor_neighbors,
    )

    return ScoreStepGraph(
        lig_pos=pos_f32,
        rec_pos=rec_pos,
        rec_residue_features=rec_feats,
        residues_to_keep=residues_to_keep,
        all_residues_kept=all_residues_kept,
        lig_edge_index=lig_edge_index,
        lig_edge_attr=lig_edge_attr,
        rec_edge_index=rec_edges,
        lr_edge_index=lr_edge_index,
        tor_bonds=tor_bonds,
        tor_bond_pos=tor_bond_pos,
        tor_edge_index=tor_edge_index,
        cross_cutoff=cross_cutoff,
        crop_cutoff=crop_cutoff,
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
    """Construct all eager all-atom edges for ``AAOldModel`` confidence scoring.

    Matches official DiffDock v1.1 ``confidence_model/model_parameters.yml`` and
    ``models/old_aa_model.py`` verbatim:
    - Evaluates at ``t = 0`` (``tr_sigma = 0.0``) with ``dynamic_max_cross = True``,
      yielding ``lr`` cross-edges within ``20.0 Å`` and ``la`` cross-edges within
      ``5.0 Å``, while keeping all receptor residues/atoms when ``crop_beyond_cutoff``
      is ``None`` (default, matching ``confidence_model/model_parameters.yml``).
    - Also supports optional ``crop_beyond_cutoff`` (e.g., ``20.0``) if configured by a
      custom user checkpoint.
    """
    if not receptor.all_atoms:
        raise ValueError(
            "build_confidence_graph requires ReceptorData parsed with all_atoms=True"
        )
    if (
        receptor_graph.atom_edge_index is None
        or receptor_graph.atom_rec_edge_index is None
    ):
        raise ValueError(
            "build_confidence_graph requires ReceptorGraph built from an all_atoms ReceptorData"
        )

    pos_f32 = np.asarray(lig_pos, dtype=np.float32)

    if crop_beyond_cutoff is not None:
        cropped = crop_beyond(
            pos_f32,
            receptor,
            receptor_graph,
            float(crop_beyond_cutoff),
            all_atoms=True,
        )
        rec_pos = cropped.ca_coords
        rec_feats = cropped.residue_features
        rec_edges = cropped.rec_edge_index
        assert cropped.atom_coords is not None
        assert cropped.atom_features is not None
        assert cropped.atom_edge_index is not None
        assert cropped.atom_rec_edge_index is not None
        atom_pos = cropped.atom_coords
        atom_feats = cropped.atom_features
        atom_edges = cropped.atom_edge_index
        ar_edges = cropped.atom_rec_edge_index
        residues_to_keep = cropped.residues_to_keep
        all_residues_kept = cropped.all_residues_kept
    else:
        assert receptor.atom_coords is not None
        assert receptor.atom_features is not None
        rec_pos = receptor.ca_coords
        rec_feats = receptor.residue_features
        rec_edges = receptor_graph.rec_edge_index
        atom_pos = receptor.atom_coords
        atom_feats = receptor.atom_features
        atom_edges = receptor_graph.atom_edge_index
        ar_edges = receptor_graph.atom_rec_edge_index
        residues_to_keep = np.ones((receptor.num_residues,), dtype=bool)
        all_residues_kept = True

    lig_edge_index, lig_edge_attr = build_ligand_dynamic_edges(
        ligand,
        pos_f32,
        lig_max_radius=lig_max_radius,
        max_lig_radius_neighbors=max_lig_radius_neighbors,
    )

    cross_cutoff = compute_cross_cutoff(
        tr_sigma,
        dynamic_max_cross=dynamic_max_cross,
        cross_max_distance=cross_max_distance,
        cross_cutoff_weight=cross_cutoff_weight,
        cross_cutoff_bias=cross_cutoff_bias,
    )

    lr_edge_index = radius(
        x=rec_pos,
        y=pos_f32,
        r=cross_cutoff,
        max_num_neighbors=max_cross_neighbors,
    )
    la_edge_index = radius(
        x=atom_pos,
        y=pos_f32,
        r=lig_max_radius,
        max_num_neighbors=max_cross_neighbors,
    )

    return ConfidenceGraph(
        lig_pos=pos_f32,
        rec_pos=rec_pos,
        rec_residue_features=rec_feats,
        atom_pos=atom_pos,
        atom_features=atom_feats,
        residues_to_keep=residues_to_keep,
        all_residues_kept=all_residues_kept,
        lig_edge_index=lig_edge_index,
        lig_edge_attr=lig_edge_attr,
        rec_edge_index=rec_edges,
        atom_edge_index=atom_edges,
        lr_edge_index=lr_edge_index,
        la_edge_index=la_edge_index,
        ar_edge_index=ar_edges,
        cross_cutoff=cross_cutoff,
    )


__all__ = [
    "EDGE_BUCKETS",
    "ConfidenceGraph",
    "CroppedReceptor",
    "PaddedEdges",
    "ReceptorGraph",
    "ScoreStepGraph",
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
