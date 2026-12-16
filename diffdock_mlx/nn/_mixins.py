"""Shared internal mixins, edge pack/unpack, and input-prep helpers for DiffDock-MLX models.

Provides structural deduplication across :class:`DiffDockScoreModel`,
:class:`DiffDockAllAtomScoreModel`, and :class:`DiffDockConfidenceModel` while
preserving 100% identical ``strict=True`` safetensors parameter key paths, exact
``mx.compile`` cache keys, and zero PyTorch runtime imports.
"""

from __future__ import annotations

from collections import OrderedDict
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any, NamedTuple

import mlx.core as mx
import numpy as np
from e3nn_mlx import o3
from mlx import nn

from diffdock_mlx.featurization.graph import PaddedEdges, pad_diffdock_edges
from diffdock_mlx.featurization.ligand import LigandData
from diffdock_mlx.nn.equivariant import (
    LIG_FEATURE_DIMS,
    REC_ATOM_FEATURE_DIMS,
    REC_RESIDUE_FEATURE_DIMS,
    AtomEncoder,
    GaussianSmearing,
    OldAtomEncoder,
    OldTensorProductConvLayer,
    TensorProductConvLayer,
    _pad_right,
    get_irrep_seq,
    make_fc_block,
    scatter_mean,
    unsimplified_full_tp_irreps,
)

_COMPILED_CACHE_MAXSIZE: int = 16


class _EdgeTensors(NamedTuple):
    """Unpacked MLX tensor bundle for a single bucket-padded edge family."""

    src: mx.array
    dst: mx.array
    dst_gather: mx.array
    vec: mx.array
    dist: mx.array | None
    mask: mx.array
    attr: mx.array | None = None


@dataclass
class _CollatedAllAtomBatch:
    """Collated NumPy arrays and batch indices for ``B > 1`` all-atom pose graphs."""

    lig_x: np.ndarray
    lig_pos: np.ndarray
    rec_x: np.ndarray
    rec_pos: np.ndarray
    atom_x: np.ndarray
    atom_pos: np.ndarray
    lig_edge_index: np.ndarray
    lig_edge_attr: np.ndarray
    rec_edge_index: np.ndarray
    atom_edge_index: np.ndarray
    lr_edge_index: np.ndarray
    la_edge_index: np.ndarray
    ar_edge_index: np.ndarray
    lig_batch: mx.array
    tor_bonds: np.ndarray | None = None
    tor_edge_index: np.ndarray | None = None
    tor_bond_pos: np.ndarray | None = None


def _edge_bucket_size(e_count: int, bucket_pad: bool) -> int | None:
    """
    Resolve the ``pad_diffdock_edges`` bucket size argument for an edge count.

    :param e_count: Number of real edges in the edge family.
    :param bucket_pad: Pad non-empty edges to buckets when ``True``.
    :return: Explicit ``e_count`` if unpadded, ``None`` for auto-bucketing, or ``0`` if empty.
    """
    if not bucket_pad:
        return e_count
    return None if e_count > 0 else 0


def _resolve_rec_x(
    step_graph: Any,
    *,
    full_rec_x: np.ndarray | None = None,
    esm_embeddings: np.ndarray | None = None,
    error_message: str = "Either esm_embeddings or full_rec_x must be provided",
) -> np.ndarray:
    """
    Resolve cropped receptor node features ``[residue_features, esm_embeddings]``.

    :param step_graph: Graph exposing ``all_residues_kept``, ``residues_to_keep``,
        and ``rec_residue_features``.
    :param full_rec_x: Optional pre-concatenated ``[residue_features, esm]`` array.
    :param esm_embeddings: Optional full-receptor ESM-2 embeddings ``(N_rec_full, D)``.
    :param error_message: Message raised when both feature sources are ``None``.
    :return: Float32 receptor node features for the kept residues.
    :raises ValueError: If both ``full_rec_x`` and ``esm_embeddings`` are ``None``.
    """
    if full_rec_x is not None:
        rec_x = (
            full_rec_x
            if step_graph.all_residues_kept
            else full_rec_x[step_graph.residues_to_keep]
        )
        return np.asarray(rec_x, dtype=np.float32)
    if esm_embeddings is None:
        raise ValueError(error_message)
    kept_esm = np.asarray(esm_embeddings, dtype=np.float32)[step_graph.residues_to_keep]
    return np.concatenate(
        [step_graph.rec_residue_features.astype(np.float32), kept_esm], axis=1
    )


def _prepare_torsion_edges(
    lig_pos_np: np.ndarray,
    tor_bonds: np.ndarray,
    tor_edge_index: np.ndarray,
    tor_bond_pos: np.ndarray | None = None,
    *,
    bucket_pad: bool = True,
) -> tuple[np.ndarray, PaddedEdges | None]:
    """
    Normalize rotatable bond pairs and bucket-pad torsion readout edges.

    :param lig_pos_np: Float32 ligand coordinates ``(N_lig, 3)``.
    :param tor_bonds: Rotatable bond atom pairs ``(2, K)``.
    :param tor_edge_index: Torsion readout ``[bond_dst, lig_src]`` edge indices ``(2, E_tor)``.
    :param tor_bond_pos: Optional precomputed bond midpoints ``(K, 3)``.
    :param bucket_pad: Pad torsion edges to fixed buckets when ``True``.
    :return: Pair ``(tor_bonds_int32, padded_tor_edges_or_none)``.
    :raises ValueError: If ``tor_bond_pos`` does not have shape ``(K, 3)``.
    """
    tor_b = np.asarray(tor_bonds, dtype=np.int32).reshape(2, -1)
    tor_ei = np.asarray(tor_edge_index, dtype=np.int64).reshape(2, -1)
    if tor_b.shape[1] == 0:
        return tor_b, None

    if tor_bond_pos is not None:
        bond_pos = np.asarray(tor_bond_pos, dtype=np.float32)
        expected_shape = (int(tor_b.shape[1]), 3)
        if bond_pos.shape != expected_shape:
            raise ValueError(
                f"tor_bond_pos must have shape {expected_shape}, got {bond_pos.shape}"
            )
    else:
        bond_pos = (0.5 * (lig_pos_np[tor_b[0]] + lig_pos_np[tor_b[1]])).astype(np.float32)
    tor_edges = pad_diffdock_edges(
        tor_ei,
        pos_receiver=bond_pos,
        pos_sender=lig_pos_np,
        bucket_size=_edge_bucket_size(int(tor_ei.shape[1]), bucket_pad),
        as_mlx=True,
    )
    return tor_b, tor_edges


def _pad_all_atom_edges(
    *,
    lig_pos_np: np.ndarray,
    rec_pos_np: np.ndarray,
    atom_pos_np: np.ndarray,
    lig_edge_index: np.ndarray,
    lig_edge_attr: np.ndarray,
    rec_edge_index: np.ndarray,
    atom_edge_index: np.ndarray,
    lr_edge_index: np.ndarray,
    la_edge_index: np.ndarray,
    ar_edge_index: np.ndarray,
    bucket_pad: bool = True,
) -> tuple[PaddedEdges, PaddedEdges, PaddedEdges, PaddedEdges, PaddedEdges, PaddedEdges]:
    """
    Bucket-pad all six all-atom heterogeneous edge families into MLX :class:`PaddedEdges`.

    :param lig_pos_np: Float32 ligand coordinates ``(N_lig, 3)``.
    :param rec_pos_np: Float32 receptor C-alpha coordinates ``(N_rec, 3)``.
    :param atom_pos_np: Float32 receptor heavy-atom coordinates ``(N_atom, 3)``.
    :param lig_edge_index: Intra-ligand edge indices ``(2, E_lig)``.
    :param lig_edge_attr: Intra-ligand edge attributes ``(E_lig, F_edge)``.
    :param rec_edge_index: Intra-receptor C-alpha edge indices ``(2, E_rec)``.
    :param atom_edge_index: Intra-receptor heavy-atom edge indices ``(2, E_atom)``.
    :param lr_edge_index: Ligand-to-receptor cross edges ``(2, E_lr)``.
    :param la_edge_index: Ligand-to-atom cross edges ``(2, E_la)``.
    :param ar_edge_index: Atom-to-residue edges ``(2, E_ar)``.
    :param bucket_pad: Pad edge arrays to fixed buckets when ``True``.
    :return: 6-tuple ``(lig_edges, rec_edges, atom_edges, lr_edges, la_edges, ar_edges)``.
    """
    specs = (
        (lig_edge_index, lig_pos_np, lig_pos_np, np.asarray(lig_edge_attr, dtype=np.float32)),
        (rec_edge_index, rec_pos_np, rec_pos_np, None),
        (atom_edge_index, atom_pos_np, atom_pos_np, None),
        (lr_edge_index, lig_pos_np, rec_pos_np, None),
        (la_edge_index, lig_pos_np, atom_pos_np, None),
        (ar_edge_index, atom_pos_np, rec_pos_np, None),
    )
    return tuple(  # type: ignore[return-value]
        pad_diffdock_edges(
            ei_arr := np.asarray(ei, dtype=np.int64).reshape(2, -1),
            pos_receiver=pos_r,
            pos_sender=pos_s,
            edge_attr=ea,
            bucket_size=_edge_bucket_size(int(ei_arr.shape[1]), bucket_pad),
            as_mlx=True,
        )
        for ei, pos_r, pos_s, ea in specs
    )


def _collate_all_atom_graphs(
    graphs: Sequence[Any],
    ligand: LigandData,
    *,
    esm_embeddings: np.ndarray | None = None,
    full_rec_x: np.ndarray | None = None,
    include_torsion: bool = False,
) -> _CollatedAllAtomBatch:
    """
    Collate ``B >= 2`` disjoint all-atom pose graphs into a single super-graph batch.

    :param graphs: Sequence of ``AllAtomScoreStepGraph`` or ``ConfidenceGraph`` objects.
    :param ligand: Featurized ``LigandData`` providing ligand node features.
    :param esm_embeddings: Optional full-receptor ESM-2 embeddings ``(N_rec_full, D)``.
    :param full_rec_x: Optional pre-concatenated ``[residue_features, esm_embeddings]`` array.
    :param include_torsion: Also collate ``tor_bonds``, ``tor_edge_index``, and ``tor_bond_pos``.
    :return: Populated :class:`_CollatedAllAtomBatch`.
    :raises ValueError: If atom/torsion counts or ``tor_bond_pos`` shapes differ across poses,
        or if neither ``esm_embeddings`` nor ``full_rec_x`` is provided.
    """
    num_graphs = len(graphs)
    lig_x_single = np.asarray(ligand.atom_features, dtype=np.float32)
    n_lig_single = int(lig_x_single.shape[0])
    k_rot = int(graphs[0].tor_bonds.shape[1]) if include_torsion else 0
    esm_np = (
        np.asarray(esm_embeddings, dtype=np.float32) if esm_embeddings is not None else None
    )

    lig_pos_parts: list[np.ndarray] = []
    rec_x_parts: list[np.ndarray] = []
    rec_pos_parts: list[np.ndarray] = []
    atom_x_parts: list[np.ndarray] = []
    atom_pos_parts: list[np.ndarray] = []
    lig_ei_parts: list[np.ndarray] = []
    lig_ea_parts: list[np.ndarray] = []
    rec_ei_parts: list[np.ndarray] = []
    atom_ei_parts: list[np.ndarray] = []
    lr_ei_parts: list[np.ndarray] = []
    la_ei_parts: list[np.ndarray] = []
    ar_ei_parts: list[np.ndarray] = []
    tor_b_parts: list[np.ndarray] = []
    tor_bond_pos_parts: list[np.ndarray] = []
    tor_ei_parts: list[np.ndarray] = []
    has_tor_bond_pos = True
    rec_off = 0
    atom_off = 0

    for b, g in enumerate(graphs):
        g_lig_pos = np.asarray(g.lig_pos, dtype=np.float32)
        if int(g_lig_pos.shape[0]) != n_lig_single:
            raise ValueError(
                f"Expected {n_lig_single} ligand atoms for pose {b}, got {g_lig_pos.shape[0]}"
            )
        if include_torsion and int(g.tor_bonds.shape[1]) != k_rot:
            raise ValueError(
                f"Expected {k_rot} rotatable bonds for pose {b}, got {g.tor_bonds.shape[1]}"
            )
        lig_off = b * n_lig_single
        g_rec_pos = np.asarray(g.rec_pos, dtype=np.float32)
        g_atom_pos = np.asarray(g.atom_pos, dtype=np.float32)

        lig_pos_parts.append(g_lig_pos)
        rec_x_parts.append(_resolve_rec_x(g, full_rec_x=full_rec_x, esm_embeddings=esm_np))
        rec_pos_parts.append(g_rec_pos)
        atom_x_parts.append(np.asarray(g.atom_features, dtype=np.float32))
        atom_pos_parts.append(g_atom_pos)

        lig_ei_parts.append(np.asarray(g.lig_edge_index, dtype=np.int64).reshape(2, -1) + lig_off)
        lig_ea_parts.append(np.asarray(g.lig_edge_attr, dtype=np.float32))
        rec_ei_parts.append(np.asarray(g.rec_edge_index, dtype=np.int64).reshape(2, -1) + rec_off)
        atom_ei_parts.append(
            np.asarray(g.atom_edge_index, dtype=np.int64).reshape(2, -1) + atom_off
        )

        lr_g = np.asarray(g.lr_edge_index, dtype=np.int64).reshape(2, -1)
        lr_ei_parts.append(np.stack([lr_g[0] + lig_off, lr_g[1] + rec_off], axis=0))
        la_g = np.asarray(g.la_edge_index, dtype=np.int64).reshape(2, -1)
        la_ei_parts.append(np.stack([la_g[0] + lig_off, la_g[1] + atom_off], axis=0))
        ar_g = np.asarray(g.ar_edge_index, dtype=np.int64).reshape(2, -1)
        ar_ei_parts.append(np.stack([ar_g[0] + atom_off, ar_g[1] + rec_off], axis=0))

        if include_torsion and k_rot > 0:
            tor_off = b * k_rot
            tor_b_parts.append(np.asarray(g.tor_bonds, dtype=np.int32).reshape(2, -1) + lig_off)
            if has_tor_bond_pos:
                g_tbp = getattr(g, "tor_bond_pos", None)
                if g_tbp is None:
                    has_tor_bond_pos = False
                else:
                    g_tbp_np = np.asarray(g_tbp, dtype=np.float32)
                    if g_tbp_np.shape != (k_rot, 3):
                        raise ValueError(
                            f"Expected tor_bond_pos of shape ({k_rot}, 3) for pose {b}, "
                            f"got {g_tbp_np.shape}"
                        )
                    tor_bond_pos_parts.append(g_tbp_np)
            tor_ei_g = np.asarray(g.tor_edge_index, dtype=np.int64).reshape(2, -1)
            tor_ei_parts.append(np.stack([tor_ei_g[0] + tor_off, tor_ei_g[1] + lig_off], axis=0))

        rec_off += int(g_rec_pos.shape[0])
        atom_off += int(g_atom_pos.shape[0])

    tor_bonds_all: np.ndarray | None = None
    tor_bond_pos_all: np.ndarray | None = None
    tor_ei_all: np.ndarray | None = None
    if include_torsion:
        if k_rot > 0:
            tor_bonds_all = np.concatenate(tor_b_parts, axis=1)
            tor_bond_pos_all = (
                np.concatenate(tor_bond_pos_parts, axis=0) if has_tor_bond_pos else None
            )
            tor_ei_all = np.concatenate(tor_ei_parts, axis=1)
        else:
            tor_bonds_all = np.zeros((2, 0), dtype=np.int32)
            tor_ei_all = np.zeros((2, 0), dtype=np.int64)

    return _CollatedAllAtomBatch(
        lig_x=np.tile(lig_x_single, (num_graphs, 1)),
        lig_pos=np.concatenate(lig_pos_parts, axis=0),
        rec_x=np.concatenate(rec_x_parts, axis=0),
        rec_pos=np.concatenate(rec_pos_parts, axis=0),
        atom_x=np.concatenate(atom_x_parts, axis=0),
        atom_pos=np.concatenate(atom_pos_parts, axis=0),
        lig_edge_index=np.concatenate(lig_ei_parts, axis=1),
        lig_edge_attr=np.concatenate(lig_ea_parts, axis=0),
        rec_edge_index=np.concatenate(rec_ei_parts, axis=1),
        atom_edge_index=np.concatenate(atom_ei_parts, axis=1),
        lr_edge_index=np.concatenate(lr_ei_parts, axis=1),
        la_edge_index=np.concatenate(la_ei_parts, axis=1),
        ar_edge_index=np.concatenate(ar_ei_parts, axis=1),
        lig_batch=mx.array(np.repeat(np.arange(num_graphs, dtype=np.int32), n_lig_single)),
        tor_bonds=tor_bonds_all,
        tor_edge_index=tor_ei_all,
        tor_bond_pos=tor_bond_pos_all,
    )


def _pack_edges(
    edges: PaddedEdges,
    *,
    include_dist: bool = True,
    include_attr: bool = False,
    attr_name: str = "inputs.lig_edges.edge_attr",
) -> list[mx.array]:
    """
    Flatten a :class:`PaddedEdges` bundle into positional MLX tensors for ``mx.compile``.

    :param edges: Bucket-padded edge bundle.
    :param include_dist: Include ``edges.edge_dist`` when ``True``.
    :param include_attr: Include ``edges.edge_attr`` when ``True``.
    :param attr_name: Attribute label used in ``ValueError`` when ``edge_attr`` is ``None``.
    :return: Flat list of 5, 6, or 7 MLX arrays.
    :raises ValueError: If ``include_attr=True`` and ``edges.edge_attr is None``.
    """
    tensors: list[mx.array] = [
        edges.edge_src,
        edges.edge_dst,
        edges.edge_dst_gather,
        edges.edge_vec,
    ]
    if include_dist:
        tensors.append(edges.edge_dist)
    tensors.append(edges.edge_mask)
    if include_attr:
        if edges.edge_attr is None:
            raise ValueError(f"{attr_name} must not be None")
        tensors.append(edges.edge_attr)
    return tensors


def _unpack_edges(
    flat_args: tuple[mx.array, ...],
    cursor: int,
    *,
    include_dist: bool = True,
    include_attr: bool = False,
) -> tuple[_EdgeTensors, int]:
    """
    Slice a flat ``mx.compile`` argument tuple back into an :class:`_EdgeTensors` bundle.

    :param flat_args: Flat tuple of MLX tensors.
    :param cursor: Starting offset inside ``flat_args``.
    :param include_dist: Read ``edge_dist`` when ``True``.
    :param include_attr: Read ``edge_attr`` when ``True``.
    :return: Pair ``(edge_tensors, next_cursor)``.
    """
    src, dst, dst_gather, vec = flat_args[cursor : cursor + 4]
    cursor += 4
    dist: mx.array | None = None
    if include_dist:
        dist = flat_args[cursor]
        cursor += 1
    mask = flat_args[cursor]
    cursor += 1
    attr: mx.array | None = None
    if include_attr:
        attr = flat_args[cursor]
        cursor += 1
    return _EdgeTensors(src, dst, dst_gather, vec, dist, mask, attr), cursor


def _pack_all_atom_edges(inputs: Any) -> list[mx.array]:
    """
    Pack all six all-atom edge families from ``inputs`` into 37 flat MLX arrays.

    :param inputs: ``AllAtomScoreModelInputs`` or ``ConfidenceModelInputs`` instance.
    :return: Flat list of 37 MLX tensors.
    :raises ValueError: If ``inputs.lig_edges.edge_attr is None``.
    """
    tensors = _pack_edges(inputs.lig_edges, include_attr=True)
    for edges in (
        inputs.rec_edges,
        inputs.atom_edges,
        inputs.lr_edges,
        inputs.la_edges,
        inputs.ar_edges,
    ):
        tensors.extend(_pack_edges(edges))
    return tensors


def _unpack_all_atom_edges(
    flat_args: tuple[mx.array, ...], cursor: int
) -> tuple[
    tuple[
        _EdgeTensors,
        _EdgeTensors,
        _EdgeTensors,
        _EdgeTensors,
        _EdgeTensors,
        _EdgeTensors,
    ],
    int,
]:
    """
    Unpack all six all-atom edge families (37 tensors) starting at ``cursor``.

    :param flat_args: Flat tuple of MLX tensor arguments.
    :param cursor: Starting index of ``lig_edges`` inside ``flat_args``.
    :return: Pair ``((lig, rec, atom, lr, la, ar), next_cursor)``.
    """
    lig_edges, cursor = _unpack_edges(flat_args, cursor, include_attr=True)
    rec_edges, cursor = _unpack_edges(flat_args, cursor)
    atom_edges, cursor = _unpack_edges(flat_args, cursor)
    lr_edges, cursor = _unpack_edges(flat_args, cursor)
    la_edges, cursor = _unpack_edges(flat_args, cursor)
    ar_edges, cursor = _unpack_edges(flat_args, cursor)
    return (lig_edges, rec_edges, atom_edges, lr_edges, la_edges, ar_edges), cursor


class _CompiledModelMixin:
    """Bounded LRU ``mx.compile`` cache lifecycle and eager train-mode fallback mixin.

    Must precede ``nn.Module`` in MRO so lifecycle overrides invalidate
    ``_compiled_cache`` before delegating. ``update()`` is intentionally NOT
    overridden because ``nn.Module.state`` tracks live weights/dtypes automatically
    and clearing on ``update()`` would thrash recompilation during MLX training.
    """

    _compiled_cache: OrderedDict[tuple[Any, ...], Callable[..., Any]]
    training: bool
    state: Any

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        object.__setattr__(self, "_compiled_cache", OrderedDict())

    def _clear_compiled_cache(self) -> None:
        """Clear all cached ``mx.compile`` callables on this model."""
        self._compiled_cache.clear()

    def load_weights(self, file_or_weights: Any, strict: bool = True):
        """Invalidate compiled cache and load weights via ``nn.Module.load_weights``."""
        self._clear_compiled_cache()
        return super().load_weights(file_or_weights, strict=strict)  # type: ignore[misc]

    def eval(self):
        """Invalidate compiled cache and switch to evaluation mode."""
        self._clear_compiled_cache()
        return super().eval()  # type: ignore[misc]

    def train(self, mode: bool = True):
        """Invalidate compiled cache and set training/evaluation mode."""
        self._clear_compiled_cache()
        return super().train(mode)  # type: ignore[misc]

    def update_modules(self, modules: dict[str, Any], strict: bool = True):
        """Invalidate compiled cache and replace child submodules."""
        self._clear_compiled_cache()
        return super().update_modules(modules, strict=strict)  # type: ignore[misc]

    def set_dtype(self, *args: Any, **kwargs: Any):
        """Invalidate compiled cache and cast module parameters via ``nn.Module.set_dtype``."""
        self._clear_compiled_cache()
        return super().set_dtype(*args, **kwargs)  # type: ignore[misc]

    def _dispatch_flat(
        self,
        flat_args: tuple[mx.array, ...],
        meta: tuple[Any, ...],
        *,
        capture_intermediates: bool = False,
    ) -> Any:
        raise NotImplementedError

    def _run_compiled_forward(
        self,
        flat_args: tuple[mx.array, ...],
        meta: tuple[Any, ...],
    ) -> Any:
        """
        Execute ``_dispatch_flat`` via LRU ``mx.compile`` cache (or eagerly in train mode).

        :param flat_args: Flattened MLX tensor arguments for the current step.
        :param meta: Metadata tuple starting with ``num_graphs``; cache key is
            ``meta[1:]`` when ``num_graphs == 1`` and ``meta`` when ``num_graphs > 1``.
        :return: Unevaluated MLX output tensor(s) from the compiled or eager forward pass.
        """
        if self.training:
            return self._dispatch_flat(flat_args, meta, capture_intermediates=False)

        cache_key = meta[1:] if meta[0] == 1 else meta
        compiled_fn = self._compiled_cache.get(cache_key)
        if compiled_fn is not None:
            self._compiled_cache.move_to_end(cache_key)
        else:

            def _fn(*args: mx.array) -> Any:
                return self._dispatch_flat(args, meta, capture_intermediates=False)

            compiled_fn = mx.compile(_fn, inputs=self.state)
            self._compiled_cache[cache_key] = compiled_fn
            if len(self._compiled_cache) > _COMPILED_CACHE_MAXSIZE:
                self._compiled_cache.popitem(last=False)
        return compiled_fn(*flat_args)


class _AllAtomBackboneMixin:
    """Shared 9-way all-atom heterogeneous message-passing backbone mixin.

    Assigns every encoder, edge MLP, RBF, and conv layer directly onto ``self``
    (zero wrapper submodules) so ``strict=True`` safetensors parameter key paths,
    ``len(self.conv_layers)``, and ``rec_node_embedding`` introspection stay 100%
    identical to upstream ``AAOldModel`` and ``DiffDock-Pocket`` checkpoints.
    """

    ns: int
    nv: int
    num_conv_layers: int
    sh_irreps: o3.Irreps
    in_lig_edge_features: int
    sigma_embed_dim: int
    distance_embed_dim: int
    cross_distance_embed_dim: int
    lig_max_radius: float
    rec_max_radius: float
    cross_max_distance: float
    no_aminoacid_identities: bool
    lm_embedding_type: str | None
    lm_embedding_dim: int
    use_old_atom_encoder: bool
    use_second_order_repr: bool
    batch_norm: bool
    dropout: float
    faster: bool

    def _init_all_atom_backbone(
        self,
        *,
        use_custom_kernel: bool,
        skip_bn_if_empty: bool,
    ) -> None:
        """
        Instantiate all-atom node/edge encoders, RBFs, and ``9 * num_conv_layers`` convs.

        :param use_custom_kernel: Enable custom Metal tensor-product kernels in ``e3nn-mlx``.
        :param skip_bn_if_empty: Forwarded to each :class:`OldTensorProductConvLayer`.
        :raises ValueError: If ``self.num_conv_layers < 1``.
        """
        if self.num_conv_layers < 1:
            raise ValueError(f"num_conv_layers must be >= 1, got {self.num_conv_layers}")

        if self.use_old_atom_encoder:
            self.lig_node_embedding: nn.Module = OldAtomEncoder(
                self.ns, LIG_FEATURE_DIMS, self.sigma_embed_dim
            )
            self.rec_node_embedding: nn.Module = OldAtomEncoder(
                self.ns,
                REC_RESIDUE_FEATURE_DIMS,
                self.sigma_embed_dim,
                lm_embedding_type=self.lm_embedding_type,
                lm_embedding_dim=self.lm_embedding_dim,
            )
            self.atom_node_embedding: nn.Module = OldAtomEncoder(
                self.ns, REC_ATOM_FEATURE_DIMS, self.sigma_embed_dim
            )
        else:
            self.lig_node_embedding = AtomEncoder(
                self.ns, LIG_FEATURE_DIMS, self.sigma_embed_dim
            )
            self.rec_node_embedding = AtomEncoder(
                self.ns,
                REC_RESIDUE_FEATURE_DIMS,
                self.sigma_embed_dim,
                lm_embedding_dim=self.lm_embedding_dim,
            )
            self.atom_node_embedding = AtomEncoder(
                self.ns, REC_ATOM_FEATURE_DIMS, self.sigma_embed_dim
            )

        # Edge embeddings (6 families; bias=True 2-layer ReLU->Dropout MLPs)
        sig_dist = self.sigma_embed_dim + self.distance_embed_dim
        sig_cross = self.sigma_embed_dim + self.cross_distance_embed_dim
        self.lig_edge_embedding = make_fc_block(
            self.in_lig_edge_features + sig_dist, self.ns, self.ns, layers=2, dropout=self.dropout
        )
        self.rec_edge_embedding = make_fc_block(
            sig_dist, self.ns, self.ns, layers=2, dropout=self.dropout
        )
        self.atom_edge_embedding = make_fc_block(
            sig_dist, self.ns, self.ns, layers=2, dropout=self.dropout
        )
        self.lr_edge_embedding = make_fc_block(
            sig_cross, self.ns, self.ns, layers=2, dropout=self.dropout
        )
        self.ar_edge_embedding = make_fc_block(
            sig_dist, self.ns, self.ns, layers=2, dropout=self.dropout
        )
        self.la_edge_embedding = make_fc_block(
            sig_cross, self.ns, self.ns, layers=2, dropout=self.dropout
        )

        # Radial basis distance expansions (constant _offset buffers outside parameters())
        self.lig_distance_expansion = GaussianSmearing(
            0.0, self.lig_max_radius, self.distance_embed_dim
        )
        self.rec_distance_expansion = GaussianSmearing(
            0.0, self.rec_max_radius, self.distance_embed_dim
        )
        self.cross_distance_expansion = GaussianSmearing(
            0.0, self.cross_max_distance, self.cross_distance_embed_dim
        )

        # All-atom models keep full ns pseudoscalars (reduce_pseudoscalars=False)
        irrep_seq = get_irrep_seq(
            self.ns, self.nv, self.use_second_order_repr, reduce_pseudoscalars=False
        )
        # Instantiate all 9 * num_conv_layers (including unused final-layer atom/rec slots)
        self.conv_layers: list[OldTensorProductConvLayer] = [
            OldTensorProductConvLayer(
                in_irreps=irrep_seq[min(i, len(irrep_seq) - 1)],
                sh_irreps=self.sh_irreps,
                out_irreps=irrep_seq[min(i + 1, len(irrep_seq) - 1)],
                n_edge_features=3 * self.ns,
                residual=False,
                batch_norm=self.batch_norm,
                dropout=self.dropout,
                use_custom_kernel=use_custom_kernel,
                faster=self.faster,
                skip_bn_if_empty=skip_bn_if_empty,
            )
            for i in range(self.num_conv_layers)
            for _ in range(9)
        ]

    def _run_all_atom_backbone(
        self,
        lig_x: mx.array,
        rec_x: mx.array,
        atom_x: mx.array,
        lig_edges: _EdgeTensors,
        rec_edges: _EdgeTensors,
        atom_edges: _EdgeTensors,
        lr_edges: _EdgeTensors,
        la_edges: _EdgeTensors,
        ar_edges: _EdgeTensors,
        sigma_emb: mx.array,
        *,
        n_lig: int,
        n_rec: int,
        n_atom: int,
        capture_intermediates: bool = False,
    ) -> tuple[mx.array, mx.array, dict[str, mx.array]]:
        """
        Execute all-atom node/edge encoding and ``num_conv_layers`` 9-way message passing.

        :param lig_x: Ligand node features ``(N_lig, F_lig)``.
        :param rec_x: Receptor residue features ``(N_rec, F_rec)``.
        :param atom_x: Receptor heavy-atom features ``(N_atom, F_atom)``.
        :param lig_edges: Unpacked intra-ligand edge tensors.
        :param rec_edges: Unpacked intra-receptor C-alpha edge tensors.
        :param atom_edges: Unpacked intra-receptor heavy-atom edge tensors.
        :param lr_edges: Unpacked ligand-to-receptor cross-edge tensors.
        :param la_edges: Unpacked ligand-to-atom cross-edge tensors.
        :param ar_edges: Unpacked atom-to-residue edge tensors.
        :param sigma_emb: Precomputed timestep embedding ``(1, sigma_embed_dim)``.
        :param n_lig: Total ligand nodes across the batch.
        :param n_rec: Total receptor residue nodes across the batch.
        :param n_atom: Total receptor heavy-atom nodes across the batch.
        :param capture_intermediates: Capture diagnostic intermediate tensors when ``True``.
        :return: Tuple ``(lig_node_attr, lig_node_sigma_emb, intermediates)``.
        """
        intermediates: dict[str, mx.array] = {}
        if self.no_aminoacid_identities:
            rec_x = rec_x * 0.0

        # 1. Node embeddings
        lig_node_sigma_emb = mx.broadcast_to(sigma_emb, (n_lig, self.sigma_embed_dim))
        lig_node_attr = self.lig_node_embedding(
            mx.concatenate([lig_x, lig_node_sigma_emb], axis=1)
        )
        rec_node_attr = self.rec_node_embedding(
            mx.concatenate(
                [rec_x, mx.broadcast_to(sigma_emb, (n_rec, self.sigma_embed_dim))], axis=1
            )
        )
        atom_node_attr = self.atom_node_embedding(
            mx.concatenate(
                [atom_x, mx.broadcast_to(sigma_emb, (n_atom, self.sigma_embed_dim))], axis=1
            )
        )
        if capture_intermediates:
            intermediates["lig_node_embedded"] = lig_node_attr
            intermediates["rec_node_embedded"] = rec_node_attr
            intermediates["atom_node_embedded"] = atom_node_attr

        # 2. Edge embeddings (matching upstream distance expansions across all 6 families)
        def _embed_edge(
            mlp: nn.Module,
            edges: _EdgeTensors,
            dist_exp: GaussianSmearing,
            extra: mx.array | None = None,
        ) -> mx.array:
            assert edges.dist is not None
            parts = [
                mx.broadcast_to(sigma_emb, (edges.src.shape[0], self.sigma_embed_dim)),
                dist_exp(edges.dist),
            ]
            if extra is not None:
                parts.insert(0, extra)
            return mlp(mx.concatenate(parts, axis=1))

        lig_edge_attr = _embed_edge(
            self.lig_edge_embedding, lig_edges, self.lig_distance_expansion, lig_edges.attr
        )
        rec_edge_attr = _embed_edge(
            self.rec_edge_embedding, rec_edges, self.rec_distance_expansion
        )
        # Upstream uses lig_distance_expansion (0..5 A) for intra-atom edges
        atom_edge_attr = _embed_edge(
            self.atom_edge_embedding, atom_edges, self.lig_distance_expansion
        )
        lr_edge_attr = _embed_edge(
            self.lr_edge_embedding, lr_edges, self.cross_distance_expansion
        )
        # Upstream uses cross_distance_expansion (0..80 A) for lig-atom edges
        la_edge_attr = _embed_edge(
            self.la_edge_embedding, la_edges, self.cross_distance_expansion
        )
        ar_edge_attr = _embed_edge(
            self.ar_edge_embedding, ar_edges, self.rec_distance_expansion
        )

        # 3. Spherical harmonics (reversed al/rl/ra cross-edges reuse UN-NEGATED SH)
        lig_edge_sh, rec_edge_sh, atom_edge_sh, lr_edge_sh, la_edge_sh, ar_edge_sh = (
            o3.spherical_harmonics(
                self.sh_irreps, e.vec, normalize=True, normalization="component"
            )
            for e in (lig_edges, rec_edges, atom_edges, lr_edges, la_edges, ar_edges)
        )

        # Sink-routed reversed cross-edge scatter targets
        al_dst = mx.where(la_edges.mask > 0.5, la_edges.src, n_atom)
        rl_dst = mx.where(lr_edges.mask > 0.5, lr_edges.src, n_rec)
        ra_dst = mx.where(ar_edges.mask > 0.5, ar_edges.src, n_rec)

        def _conv(
            layer_idx: int,
            sender: mx.array,
            src: mx.array,
            dst: mx.array,
            edge_attr: mx.array,
            receiver: mx.array,
            dst_g: mx.array,
            sh: mx.array,
            out_nodes: int,
            mask: mx.array,
        ) -> mx.array:
            ea = mx.concatenate(
                [edge_attr, receiver[dst_g, : self.ns], sender[src, : self.ns]], axis=1
            )
            return self.conv_layers[layer_idx](
                sender, src, dst, ea, sh, out_nodes=out_nodes, edge_mask=mask
            )

        # 4. Heterogeneous 9-way message passing (last layer executes ligand convs only)
        for l_idx in range(self.num_conv_layers):
            base = 9 * l_idx
            lig_update = _conv(
                base + 0, lig_node_attr, lig_edges.src, lig_edges.dst,
                lig_edge_attr, lig_node_attr, lig_edges.dst_gather,
                lig_edge_sh, n_lig, lig_edges.mask,
            )
            lr_update = _conv(
                base + 1, rec_node_attr, lr_edges.src, lr_edges.dst,
                lr_edge_attr, lig_node_attr, lr_edges.dst_gather,
                lr_edge_sh, n_lig, lr_edges.mask,
            )
            la_update = _conv(
                base + 2, atom_node_attr, la_edges.src, la_edges.dst,
                la_edge_attr, lig_node_attr, la_edges.dst_gather,
                la_edge_sh, n_lig, la_edges.mask,
            )

            if l_idx != self.num_conv_layers - 1:
                atom_update = _conv(
                    base + 3, atom_node_attr, atom_edges.src, atom_edges.dst,
                    atom_edge_attr, atom_node_attr, atom_edges.dst_gather,
                    atom_edge_sh, n_atom, atom_edges.mask,
                )
                al_update = _conv(
                    base + 4, lig_node_attr, la_edges.dst_gather, al_dst,
                    la_edge_attr, atom_node_attr, la_edges.src,
                    la_edge_sh, n_atom, la_edges.mask,
                )
                ar_update = _conv(
                    base + 5, rec_node_attr, ar_edges.src, ar_edges.dst,
                    ar_edge_attr, atom_node_attr, ar_edges.dst_gather,
                    ar_edge_sh, n_atom, ar_edges.mask,
                )
                rec_update = _conv(
                    base + 6, rec_node_attr, rec_edges.src, rec_edges.dst,
                    rec_edge_attr, rec_node_attr, rec_edges.dst_gather,
                    rec_edge_sh, n_rec, rec_edges.mask,
                )
                rl_update = _conv(
                    base + 7, lig_node_attr, lr_edges.dst_gather, rl_dst,
                    lr_edge_attr, rec_node_attr, lr_edges.src,
                    lr_edge_sh, n_rec, lr_edges.mask,
                )
                ra_update = _conv(
                    base + 8, atom_node_attr, ar_edges.dst_gather, ra_dst,
                    ar_edge_attr, rec_node_attr, ar_edges.src,
                    ar_edge_sh, n_rec, ar_edges.mask,
                )

            lig_node_attr = (
                _pad_right(lig_node_attr, lig_update.shape[-1])
                + lig_update
                + la_update
                + lr_update
            )
            if l_idx != self.num_conv_layers - 1:
                atom_node_attr = (
                    _pad_right(atom_node_attr, atom_update.shape[-1])
                    + atom_update
                    + al_update
                    + ar_update
                )
                rec_node_attr = (
                    _pad_right(rec_node_attr, rec_update.shape[-1])
                    + rec_update
                    + ra_update
                    + rl_update
                )

            if capture_intermediates:
                if l_idx == 0:
                    intermediates["lig_post_conv_0"] = lig_node_attr
                if l_idx == self.num_conv_layers - 1:
                    intermediates["lig_post_conv_last"] = lig_node_attr

        return lig_node_attr, lig_node_sigma_emb, intermediates


class _ScoreReadoutMixin:
    """Shared SE(3) translation, rotation, and torsion score readout heads mixin.

    Assigns every readout module directly onto ``self`` (zero wrapper submodules)
    to preserve exact ``strict=True`` safetensors parameter key paths across both
    :class:`DiffDockScoreModel` and :class:`DiffDockAllAtomScoreModel`.
    """

    ns: int
    sh_irreps: o3.Irreps
    sigma_embed_dim: int
    distance_embed_dim: int
    center_max_distance: float
    no_torsion: bool
    scale_by_sigma: bool
    use_second_order_repr: bool
    batch_norm: bool
    dropout: float
    odd_parity: bool
    fixed_center_conv: bool
    conv_layers: list[Any]
    lig_distance_expansion: GaussianSmearing

    def _init_score_readout_heads(
        self,
        *,
        conv_cls: type[TensorProductConvLayer | OldTensorProductConvLayer],
        final_conv_faster: bool = False,
        use_custom_kernel: bool = True,
    ) -> None:
        """
        Instantiate center translation/rotation and torsion readout layers directly on ``self``.

        :param conv_cls: Equivariant conv class (``TensorProductConvLayer`` or
            ``OldTensorProductConvLayer``).
        :param final_conv_faster: Enable ``FasterTensorProduct`` on ``final_conv`` when ``True``.
        :param use_custom_kernel: Enable custom Metal tensor-product kernels in ``e3nn-mlx``.
        """
        self.center_distance_expansion = GaussianSmearing(
            0.0, self.center_max_distance, self.distance_embed_dim
        )
        self.center_edge_embedding = make_fc_block(
            self.distance_embed_dim + self.sigma_embed_dim,
            self.ns,
            self.ns,
            layers=2,
            dropout=self.dropout,
        )
        self.final_conv: nn.Module = conv_cls(
            in_irreps=self.conv_layers[-1].out_irreps,
            sh_irreps=self.sh_irreps,
            out_irreps="2x1o + 2x1e" if not self.odd_parity else "1x1o + 1x1e",
            n_edge_features=2 * self.ns,
            residual=False,
            dropout=self.dropout,
            batch_norm=self.batch_norm,
            use_custom_kernel=use_custom_kernel,
            faster=final_conv_faster,
            skip_bn_if_empty=True,
        )
        # NOTE: tr_final_layer / rot_final_layer place Dropout before ReLU (not make_fc_block).
        self.tr_final_layer = nn.Sequential(
            nn.Linear(1 + self.sigma_embed_dim, self.ns),
            nn.Dropout(self.dropout),
            nn.ReLU(),
            nn.Linear(self.ns, 1),
        )
        self.rot_final_layer = nn.Sequential(
            nn.Linear(1 + self.sigma_embed_dim, self.ns),
            nn.Dropout(self.dropout),
            nn.ReLU(),
            nn.Linear(self.ns, 1),
        )

        # Ligand torsion readout head (always standard o3.TensorProduct, faster=False)
        if not self.no_torsion:
            self.final_edge_embedding = make_fc_block(
                self.distance_embed_dim, self.ns, self.ns, layers=2, dropout=self.dropout
            )
            self.final_tp_tor = o3.FullTensorProduct(
                self.sh_irreps, "2e", use_custom_kernel=use_custom_kernel
            )
            tor_sh_irreps = (
                unsimplified_full_tp_irreps(self.sh_irreps, "2e")
                if self.use_second_order_repr
                else self.final_tp_tor.irreps_out
            )
            self.tor_bond_conv: nn.Module = conv_cls(
                in_irreps=self.conv_layers[-1].out_irreps,
                sh_irreps=tor_sh_irreps,
                out_irreps=(
                    f"{self.ns}x0o + {self.ns}x0e"
                    if not self.odd_parity
                    else f"{self.ns}x0o"
                ),
                n_edge_features=3 * self.ns,
                residual=False,
                dropout=self.dropout,
                batch_norm=self.batch_norm,
                use_custom_kernel=use_custom_kernel,
                faster=False,
                skip_bn_if_empty=True,
                preserve_unsimplified_sh=self.use_second_order_repr,
            )
            # NOTE: tor_final_layer uses bias=False and Tanh (must NOT use make_fc_block).
            self.tor_final_layer = nn.Sequential(
                nn.Linear(
                    2 * self.ns if not self.odd_parity else self.ns, self.ns, bias=False
                ),
                nn.Tanh(),
                nn.Dropout(self.dropout),
                nn.Linear(self.ns, 1, bias=False),
            )

    def _run_score_readout(
        self,
        lig_node_attr: mx.array,
        lig_pos: mx.array,
        lig_node_sigma_emb: mx.array,
        graph_sigma_emb: mx.array,
        tr_sigma: mx.array,
        so3_score_norm: mx.array,
        torus_score_norm: mx.array,
        *,
        n_lig: int,
        num_graphs: int = 1,
        lig_batch: mx.array | None = None,
        has_torsion: bool = False,
        tor_bonds: mx.array | None = None,
        tor_edges: _EdgeTensors | None = None,
        n_rot_bonds: int = 0,
        intermediates: dict[str, mx.array] | None = None,
    ) -> tuple[mx.array, mx.array, mx.array]:
        """
        Compute ``(tr_pred, rot_pred, tor_pred)`` from final ligand node representations.

        :param lig_node_attr: Final ligand node features ``(N_lig, out_dim)``.
        :param lig_pos: Ligand 3D coordinates ``(N_lig, 3)``.
        :param lig_node_sigma_emb: Per-atom timestep embeddings ``(N_lig, sigma_embed_dim)``.
        :param graph_sigma_emb: Per-step timestep embedding ``(1, sigma_embed_dim)``.
        :param tr_sigma: Scalar translation noise level ``sigma_tr``.
        :param so3_score_norm: Scalar IGSO(3) expected score norm.
        :param torus_score_norm: Scalar wrapped-normal torus expected score norm.
        :param n_lig: Total ligand atoms across the batch.
        :param num_graphs: Number of disjoint poses packed in the batch.
        :param lig_batch: Optional ``(N_lig,)`` int32 pose-index mapping when ``num_graphs > 1``.
        :param has_torsion: Whether valid torsion edges are supplied.
        :param tor_bonds: Optional rotatable bond atom pairs ``(2, K_total)``.
        :param tor_edges: Optional unpacked torsion readout edge tensors.
        :param n_rot_bonds: Total rotatable bonds ``K_total`` across the batch.
        :param intermediates: Optional dict for capturing ``"global_pred"``.
        :return: Tuple ``(tr_pred, rot_pred, tor_pred)``.
        """
        if num_graphs == 1:
            center_pos = mx.mean(lig_pos, axis=0, keepdims=True)
            center_vec = lig_pos - center_pos
            center_dst = mx.zeros((n_lig,), dtype=mx.int32)
        else:
            assert lig_batch is not None
            center_pos = scatter_mean(lig_pos, lig_batch, dim_size=num_graphs)
            center_vec = lig_pos - center_pos[lig_batch]
            center_dst = lig_batch

        center_dist = mx.sqrt(mx.sum(center_vec * center_vec, axis=-1))
        center_edge_attr = self.center_edge_embedding(
            mx.concatenate(
                [self.center_distance_expansion(center_dist), lig_node_sigma_emb], axis=1
            )
        )
        if self.fixed_center_conv:
            center_scalar = lig_node_attr[:, : self.ns]
        elif num_graphs == 1:
            center_scalar = mx.broadcast_to(lig_node_attr[0:1, : self.ns], (n_lig, self.ns))
        elif n_lig == 0:
            center_scalar = mx.zeros((0, self.ns), dtype=lig_node_attr.dtype)
        else:
            assert lig_batch is not None
            # Per-graph first atom index derived from lig_batch (handles heterogeneous sizes).
            atom_idx = mx.arange(n_lig, dtype=mx.int32)
            first_idx = (
                mx.full((num_graphs,), n_lig - 1, dtype=mx.int32)
                .at[lig_batch]
                .minimum(atom_idx)
            )
            center_scalar = lig_node_attr[first_idx, : self.ns][lig_batch]
        center_edge_attr = mx.concatenate([center_edge_attr, center_scalar], axis=1)

        center_edge_sh = o3.spherical_harmonics(
            self.sh_irreps, center_vec, normalize=True, normalization="component"
        )
        center_src = mx.arange(n_lig, dtype=mx.int32)
        global_pred = self.final_conv(
            lig_node_attr,
            center_src,
            center_dst,
            center_edge_attr,
            center_edge_sh,
            out_nodes=num_graphs,
        )
        if intermediates is not None:
            intermediates["global_pred"] = global_pred

        if self.odd_parity:
            tr_pred = global_pred[:, :3]
            rot_pred = global_pred[:, 3:6]
        else:
            tr_pred = global_pred[:, :3] + global_pred[:, 6:9]
            rot_pred = global_pred[:, 3:6] + global_pred[:, 9:12]

        graph_sigma_b = (
            graph_sigma_emb
            if num_graphs == 1
            else mx.broadcast_to(graph_sigma_emb, (num_graphs, self.sigma_embed_dim))
        )
        # Guard 0/0 division on exact zero prediction vectors while preserving non-zero parity.
        one = mx.array(1.0, dtype=tr_pred.dtype)
        zero = mx.array(0.0, dtype=tr_pred.dtype)

        tr_norm = mx.sqrt(mx.sum(tr_pred * tr_pred, axis=1, keepdims=True))
        tr_pos = tr_norm > 0
        tr_pred = mx.where(
            tr_pos, tr_pred / mx.where(tr_pos, tr_norm, one), zero
        ) * self.tr_final_layer(mx.concatenate([tr_norm, graph_sigma_b], axis=1))

        rot_norm = mx.sqrt(mx.sum(rot_pred * rot_pred, axis=1, keepdims=True))
        rot_pos = rot_norm > 0
        rot_pred = mx.where(
            rot_pos, rot_pred / mx.where(rot_pos, rot_norm, one), zero
        ) * self.rot_final_layer(mx.concatenate([rot_norm, graph_sigma_b], axis=1))

        if self.scale_by_sigma:
            tr_pred = tr_pred / tr_sigma.reshape(1, 1)
            rot_pred = rot_pred * so3_score_norm.reshape(1, 1)

        if self.no_torsion or not has_torsion or n_rot_bonds == 0:
            tor_pred = mx.zeros((0,), dtype=mx.float32)
        else:
            assert tor_bonds is not None and tor_edges is not None and tor_edges.dist is not None
            tor_bond_vec = lig_pos[tor_bonds[1]] - lig_pos[tor_bonds[0]]
            tor_bond_attr = lig_node_attr[tor_bonds[0]] + lig_node_attr[tor_bonds[1]]
            tor_bonds_sh = o3.spherical_harmonics(
                "2e", tor_bond_vec, normalize=True, normalization="component"
            )
            tor_edge_sh_raw = o3.spherical_harmonics(
                self.sh_irreps, tor_edges.vec, normalize=True, normalization="component"
            )
            tor_edge_sh = self.final_tp_tor(
                tor_edge_sh_raw, tor_bonds_sh[tor_edges.dst_gather]
            )
            tor_edge_attr = mx.concatenate(
                [
                    self.final_edge_embedding(self.lig_distance_expansion(tor_edges.dist)),
                    lig_node_attr[tor_edges.src, : self.ns],
                    tor_bond_attr[tor_edges.dst_gather, : self.ns],
                ],
                axis=1,
            )
            tor_pred = self.tor_bond_conv(
                lig_node_attr,
                tor_edges.src,
                tor_edges.dst,
                tor_edge_attr,
                tor_edge_sh,
                out_nodes=n_rot_bonds,
                reduce="mean",
                edge_mask=tor_edges.mask,
            )
            tor_pred = self.tor_final_layer(tor_pred).squeeze(axis=1)
            if self.scale_by_sigma:
                tor_pred = tor_pred * mx.sqrt(torus_score_norm)

        return tr_pred, rot_pred, tor_pred
