"""DiffDock v1.1 & DiffDock-Pocket all-atom SE(3)-equivariant confidence model.

Pure-MLX port of:
- ``.ref/DiffDock/models/old_aa_model.py:AAOldModel`` (blind DiffDock-L ``v1.1.3``,
  ``sh_lmax=2``, ``427`` tensors, 2-class logit output)
- ``.ref/DiffDock-Pocket/models/all_atom_score_model.py:TensorProductScoreModel``
  (``confidence_mode=True``, ``sh_lmax=1``, ``FasterTensorProduct``,
  ``skip_bn_if_empty=True``, ``flexible_sidechains=True`` zero-padded rigid readout,
  ``427`` tensors, scalar binary logit output)
"""

from __future__ import annotations

from collections import OrderedDict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import mlx.core as mx
import numpy as np
from e3nn_mlx import o3
from mlx import nn

from diffdock_mlx.featurization.graph import (
    ConfidenceGraph,
    PaddedEdges,
    pad_diffdock_edges,
)
from diffdock_mlx.featurization.ligand import LigandData
from diffdock_mlx.nn.equivariant import (
    IN_LIG_EDGE_FEATURES,
    LIG_FEATURE_DIMS,
    REC_ATOM_FEATURE_DIMS,
    REC_RESIDUE_FEATURE_DIMS,
    AtomEncoder,
    GaussianSmearing,
    OldAtomEncoder,
    OldTensorProductConvLayer,
    _pad_right,
    get_irrep_seq,
    get_timestep_embedding,
    scatter_mean,
)

_COMPILED_CACHE_MAXSIZE: int = 16


@dataclass
class ConfidenceModelInputs:
    """Pure-MLX bucket-padded inputs for ``DiffDockConfidenceModel``."""

    lig_x: mx.array
    rec_x: mx.array
    atom_x: mx.array
    lig_edges: PaddedEdges
    rec_edges: PaddedEdges
    atom_edges: PaddedEdges
    lr_edges: PaddedEdges
    la_edges: PaddedEdges
    ar_edges: PaddedEdges
    t_tr: float = 0.0
    t_rot: float = 0.0
    t_tor: float = 0.0
    num_graphs: int = 1
    lig_batch: mx.array | None = None


def _resolve_conf_lm_type(params: Mapping[str, Any]) -> str | None:
    if bool(params.get("no_aminoacid_identities", False)):
        return None
    explicit = params.get("lm_embedding_type")
    if explicit is not None and explicit is not False:
        return str(explicit)
    if params.get("esm_embeddings_path") is not None:
        return "esm"
    for key in (
        "pdbbind_esm_embeddings_path",
        "moad_esm_embeddings_path",
        "pdbsidechain_esm_embeddings_path",
    ):
        if params.get(key) is not None:
            return "esm"
    return None


def _resolve_num_confidence_outputs(params: Mapping[str, Any]) -> int:
    """
    Resolve confidence predictor output dimension from ``model_parameters.yml``.

    Handles both blind DiffDock-L (``rmsd_classification_cutoff: [2.0]`` -> ``2``)
    and DiffDock-Pocket dual-cutoff binary classifiers (scalar
    ``rmsd_classification_cutoff: 2.0`` paired with ``sc_rmsd_classification_cutoff: 1.0``
    -> ``1``).

    :param params: Mapping or ``ModelConfig`` loaded from ``model_parameters.yml``.
    :return: Number of output logits produced by ``confidence_predictor``.
    """
    if params.get("num_confidence_outputs") is not None:
        return int(params["num_confidence_outputs"])
    cutoffs = params.get("rmsd_classification_cutoff")
    if isinstance(cutoffs, list):
        return len(cutoffs) + 1
    return 1


def prepare_confidence_inputs(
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
    t_tr: float = 0.0,
    t_rot: float = 0.0,
    t_tor: float = 0.0,
    bucket_pad: bool = True,
    num_graphs: int = 1,
    lig_batch: mx.array | None = None,
) -> ConfidenceModelInputs:
    """
    Eagerly convert raw NumPy all-atom graph arrays into bucket-padded ``ConfidenceModelInputs``.

    :param lig_x: Ligand node features ``(N_lig, F_lig)``.
    :param lig_pos: Ligand 3D coordinates ``(N_lig, 3)``.
    :param rec_x: Receptor residue features concatenated with ESM-2 embeddings ``(N_rec, F_rec)``.
    :param rec_pos: Receptor C-alpha coordinates ``(N_rec, 3)``.
    :param atom_x: Receptor heavy-atom features ``(N_atom, F_atom)``.
    :param atom_pos: Receptor heavy-atom coordinates ``(N_atom, 3)``.
    :param lig_edge_index: Intra-ligand edge indices ``(2, E_lig)``.
    :param lig_edge_attr: Intra-ligand edge attributes ``(E_lig, F_edge)``.
    :param rec_edge_index: Intra-receptor residue edge indices ``(2, E_rec)``.
    :param atom_edge_index: Intra-receptor heavy-atom edge indices ``(2, E_atom)``.
    :param lr_edge_index: Ligand-to-receptor ``[lig_dst, rec_src]`` edge indices ``(2, E_lr)``.
    :param la_edge_index: Ligand-to-atom ``[lig_dst, atom_src]`` edge indices ``(2, E_la)``.
    :param ar_edge_index: Atom-to-residue ``[atom_dst, rec_src]`` edge indices ``(2, E_ar)``.
    :param t_tr: Translation diffusion time (typically ``0.0``).
    :param t_rot: Rotation diffusion time (typically ``0.0``).
    :param t_tor: Torsion diffusion time (typically ``0.0``).
    :param bucket_pad: When ``True``, pad edge arrays to fixed buckets for ``mx.compile``.
    :param num_graphs: Number of disjoint poses packed in the super-graph.
    :param lig_batch: Optional ``(N_lig,)`` int32 pose-index mapping when ``num_graphs > 1``.
    :return: Populated ``ConfidenceModelInputs`` ready for ``DiffDockConfidenceModel``.
    :raises ValueError: If ``num_graphs <= 0``.
    """
    n_graphs = int(num_graphs)
    if n_graphs <= 0:
        raise ValueError(f"num_graphs must be positive, got {num_graphs}")

    lig_pos_np = np.asarray(lig_pos, dtype=np.float32)
    rec_pos_np = np.asarray(rec_pos, dtype=np.float32)
    atom_pos_np = np.asarray(atom_pos, dtype=np.float32)

    lig_ei = np.asarray(lig_edge_index, dtype=np.int64)
    lig_ea = np.asarray(lig_edge_attr, dtype=np.float32)
    rec_ei = np.asarray(rec_edge_index, dtype=np.int64)
    atom_ei = np.asarray(atom_edge_index, dtype=np.int64)
    lr_ei = np.asarray(lr_edge_index, dtype=np.int64)
    la_ei = np.asarray(la_edge_index, dtype=np.int64)
    ar_ei = np.asarray(ar_edge_index, dtype=np.int64)

    def _bsize(e_count: int) -> int | None:
        if not bucket_pad:
            return e_count
        return None if e_count > 0 else 0

    return ConfidenceModelInputs(
        lig_x=mx.array(np.asarray(lig_x, dtype=np.float32)),
        rec_x=mx.array(np.asarray(rec_x, dtype=np.float32)),
        atom_x=mx.array(np.asarray(atom_x, dtype=np.float32)),
        lig_edges=pad_diffdock_edges(
            lig_ei,
            pos_receiver=lig_pos_np,
            pos_sender=lig_pos_np,
            edge_attr=lig_ea,
            bucket_size=_bsize(int(lig_ei.shape[1])),
            as_mlx=True,
        ),
        rec_edges=pad_diffdock_edges(
            rec_ei,
            pos_receiver=rec_pos_np,
            pos_sender=rec_pos_np,
            bucket_size=_bsize(int(rec_ei.shape[1])),
            as_mlx=True,
        ),
        atom_edges=pad_diffdock_edges(
            atom_ei,
            pos_receiver=atom_pos_np,
            pos_sender=atom_pos_np,
            bucket_size=_bsize(int(atom_ei.shape[1])),
            as_mlx=True,
        ),
        lr_edges=pad_diffdock_edges(
            lr_ei,
            pos_receiver=lig_pos_np,
            pos_sender=rec_pos_np,
            bucket_size=_bsize(int(lr_ei.shape[1])),
            as_mlx=True,
        ),
        la_edges=pad_diffdock_edges(
            la_ei,
            pos_receiver=lig_pos_np,
            pos_sender=atom_pos_np,
            bucket_size=_bsize(int(la_ei.shape[1])),
            as_mlx=True,
        ),
        ar_edges=pad_diffdock_edges(
            ar_ei,
            pos_receiver=atom_pos_np,
            pos_sender=rec_pos_np,
            bucket_size=_bsize(int(ar_ei.shape[1])),
            as_mlx=True,
        ),
        t_tr=float(t_tr),
        t_rot=float(t_rot),
        t_tor=float(t_tor),
        num_graphs=n_graphs,
        lig_batch=lig_batch,
    )


def prepare_confidence_inputs_from_graph(
    conf_graph: ConfidenceGraph,
    ligand: LigandData,
    esm_embeddings: np.ndarray | None = None,
    *,
    t_tr: float = 0.0,
    t_rot: float = 0.0,
    t_tor: float = 0.0,
    full_rec_x: np.ndarray | None = None,
    bucket_pad: bool = True,
) -> ConfidenceModelInputs:
    """
    Build ``ConfidenceModelInputs`` directly from a ``ConfidenceGraph`` and ``LigandData``.

    :param conf_graph: Eagerly constructed all-atom ``ConfidenceGraph`` for one pose.
    :param ligand: Featurized ``LigandData`` providing ligand node features.
    :param esm_embeddings: Optional full-receptor ESM-2 embeddings ``(N_rec_full, 1280)``.
    :param t_tr: Translation diffusion time (default ``0.0``).
    :param t_rot: Rotation diffusion time (default ``0.0``).
    :param t_tor: Torsion diffusion time (default ``0.0``).
    :param full_rec_x: Optional pre-concatenated ``[residue_features, esm_embeddings]`` array.
    :param bucket_pad: When ``True``, pad edge arrays to fixed buckets for ``mx.compile``.
    :return: Bucket-padded ``ConfidenceModelInputs`` for a single pose.
    :raises ValueError: If neither ``esm_embeddings`` nor ``full_rec_x`` is provided.
    """
    if full_rec_x is not None:
        rec_x = (
            full_rec_x
            if conf_graph.all_residues_kept
            else full_rec_x[conf_graph.residues_to_keep]
        )
    else:
        if esm_embeddings is None:
            raise ValueError("Either esm_embeddings or full_rec_x must be provided")
        kept_esm = np.asarray(esm_embeddings, dtype=np.float32)[
            conf_graph.residues_to_keep
        ]
        rec_x = np.concatenate(
            [conf_graph.rec_residue_features.astype(np.float32), kept_esm], axis=1
        )
    return prepare_confidence_inputs(
        lig_x=ligand.atom_features,
        lig_pos=conf_graph.lig_pos,
        rec_x=rec_x,
        rec_pos=conf_graph.rec_pos,
        atom_x=conf_graph.atom_features,
        atom_pos=conf_graph.atom_pos,
        lig_edge_index=conf_graph.lig_edge_index,
        lig_edge_attr=conf_graph.lig_edge_attr,
        rec_edge_index=conf_graph.rec_edge_index,
        atom_edge_index=conf_graph.atom_edge_index,
        lr_edge_index=conf_graph.lr_edge_index,
        la_edge_index=conf_graph.la_edge_index,
        ar_edge_index=conf_graph.ar_edge_index,
        t_tr=t_tr,
        t_rot=t_rot,
        t_tor=t_tor,
        bucket_pad=bucket_pad,
    )


def prepare_confidence_inputs_batch(
    conf_graphs: Sequence[ConfidenceGraph],
    ligand: LigandData,
    esm_embeddings: np.ndarray | None = None,
    *,
    t_tr: float = 0.0,
    t_rot: float = 0.0,
    t_tor: float = 0.0,
    full_rec_x: np.ndarray | None = None,
    bucket_pad: bool = True,
) -> ConfidenceModelInputs:
    """
    Build disjoint batched ``ConfidenceModelInputs`` for ``B`` poses evaluated in parallel.

    :param conf_graphs: Non-empty sequence of all-atom ``ConfidenceGraph`` objects for one ligand.
    :param ligand: Featurized ``LigandData`` providing ligand node features.
    :param esm_embeddings: Optional full-receptor ESM-2 embeddings ``(N_rec_full, 1280)``.
    :param t_tr: Translation diffusion time (default ``0.0``).
    :param t_rot: Rotation diffusion time (default ``0.0``).
    :param t_tor: Torsion diffusion time (default ``0.0``).
    :param full_rec_x: Optional pre-concatenated ``[residue_features, esm_embeddings]`` array.
    :param bucket_pad: When ``True``, pad batched edge arrays once to fixed buckets.
    :return: Batched ``ConfidenceModelInputs`` with ``num_graphs = len(conf_graphs)``.
    :raises ValueError: If ``conf_graphs`` is empty, atom counts differ across poses, or
        neither ``esm_embeddings`` nor ``full_rec_x`` is provided.
    """
    num_graphs = len(conf_graphs)
    if num_graphs == 0:
        raise ValueError("conf_graphs must be non-empty")
    if num_graphs == 1:
        return prepare_confidence_inputs_from_graph(
            conf_graphs[0],
            ligand,
            esm_embeddings,
            t_tr=t_tr,
            t_rot=t_rot,
            t_tor=t_tor,
            full_rec_x=full_rec_x,
            bucket_pad=bucket_pad,
        )

    lig_x_single = np.asarray(ligand.atom_features, dtype=np.float32)
    n_lig_single = int(lig_x_single.shape[0])
    esm_np = np.asarray(esm_embeddings, dtype=np.float32) if esm_embeddings is not None else None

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

    rec_off = 0
    atom_off = 0

    for b, g in enumerate(conf_graphs):
        g_lig_pos = np.asarray(g.lig_pos, dtype=np.float32)
        if int(g_lig_pos.shape[0]) != n_lig_single:
            raise ValueError(
                f"Expected {n_lig_single} ligand atoms for pose {b}, got {g_lig_pos.shape[0]}"
            )
        lig_off = b * n_lig_single
        g_rec_pos = np.asarray(g.rec_pos, dtype=np.float32)
        g_atom_pos = np.asarray(g.atom_pos, dtype=np.float32)
        n_rec_g = int(g_rec_pos.shape[0])
        n_atom_g = int(g_atom_pos.shape[0])

        if full_rec_x is not None:
            rec_x_g = full_rec_x if g.all_residues_kept else full_rec_x[g.residues_to_keep]
        else:
            if esm_np is None:
                raise ValueError("Either esm_embeddings or full_rec_x must be provided")
            rec_x_g = np.concatenate(
                [
                    g.rec_residue_features.astype(np.float32),
                    esm_np[g.residues_to_keep],
                ],
                axis=1,
            )

        lig_pos_parts.append(g_lig_pos)
        rec_x_parts.append(np.asarray(rec_x_g, dtype=np.float32))
        rec_pos_parts.append(g_rec_pos)
        atom_x_parts.append(np.asarray(g.atom_features, dtype=np.float32))
        atom_pos_parts.append(g_atom_pos)

        lig_ei_g = np.asarray(g.lig_edge_index, dtype=np.int64).reshape(2, -1)
        lig_ei_parts.append(lig_ei_g + lig_off)
        lig_ea_parts.append(np.asarray(g.lig_edge_attr, dtype=np.float32))

        rec_ei_g = np.asarray(g.rec_edge_index, dtype=np.int64).reshape(2, -1)
        rec_ei_parts.append(rec_ei_g + rec_off)

        atom_ei_g = np.asarray(g.atom_edge_index, dtype=np.int64).reshape(2, -1)
        atom_ei_parts.append(atom_ei_g + atom_off)

        lr_ei_g = np.asarray(g.lr_edge_index, dtype=np.int64).reshape(2, -1)
        lr_ei_parts.append(np.stack([lr_ei_g[0] + lig_off, lr_ei_g[1] + rec_off], axis=0))

        la_ei_g = np.asarray(g.la_edge_index, dtype=np.int64).reshape(2, -1)
        la_ei_parts.append(np.stack([la_ei_g[0] + lig_off, la_ei_g[1] + atom_off], axis=0))

        ar_ei_g = np.asarray(g.ar_edge_index, dtype=np.int64).reshape(2, -1)
        ar_ei_parts.append(np.stack([ar_ei_g[0] + atom_off, ar_ei_g[1] + rec_off], axis=0))

        rec_off += n_rec_g
        atom_off += n_atom_g

    lig_batch = mx.array(np.repeat(np.arange(num_graphs, dtype=np.int32), n_lig_single))
    return prepare_confidence_inputs(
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
        t_tr=t_tr,
        t_rot=t_rot,
        t_tor=t_tor,
        bucket_pad=bucket_pad,
        num_graphs=num_graphs,
        lig_batch=lig_batch,
    )


class DiffDockConfidenceModel(nn.Module):
    """Pure-MLX DiffDock v1.1 and DiffDock-Pocket all-atom confidence model.

    Supports both blind DiffDock-L ``AAOldModel`` (``sh_lmax=2``, ``faster=False``,
    ``flexible_sidechains=False``) and DiffDock-Pocket rigid confidence scoring
    (``sh_lmax=1``, ``faster=True``, ``skip_bn_if_empty=True``,
    ``flexible_sidechains=True`` with zero-padded sidechain atom readout branch).
    """

    def __init__(
        self,
        *,
        ns: int = 24,
        nv: int = 6,
        num_conv_layers: int = 5,
        sh_lmax: int = 2,
        in_lig_edge_features: int = IN_LIG_EDGE_FEATURES,
        sigma_embed_dim: int = 32,
        distance_embed_dim: int = 32,
        cross_distance_embed_dim: int = 32,
        lig_max_radius: float = 5.0,
        rec_max_radius: float = 30.0,
        cross_max_distance: float = 80.0,
        embedding_type: str = "sinusoidal",
        embedding_scale: float = 10000.0,
        lm_embedding_type: str | None = "esm",
        lm_embedding_dim: int = 1280,
        use_old_atom_encoder: bool = True,
        use_second_order_repr: bool = False,
        batch_norm: bool = True,
        dropout: float = 0.1,
        confidence_dropout: float = 0.0,
        confidence_no_batchnorm: bool = False,
        num_confidence_outputs: int = 2,
        affinity_prediction: bool = False,
        separate_noise_schedule: bool = False,
        no_aminoacid_identities: bool = False,
        flexible_sidechains: bool = False,
        faster: bool | None = None,
        skip_bn_if_empty: bool | None = None,
        use_custom_kernel: bool = True,
    ) -> None:
        """
        Initialize a ``DiffDockConfidenceModel``.

        :param ns: Scalar hidden channel width (default ``24``).
        :param nv: Vector hidden channel width (default ``6``).
        :param num_conv_layers: Number of 9-way message-passing blocks (default ``5``).
        :param sh_lmax: Maximum spherical harmonic degree (``2`` for blind DiffDock-L,
            ``1`` for DiffDock-Pocket).
        :param in_lig_edge_features: Ligand covalent edge feature width (default ``4``).
        :param sigma_embed_dim: Sinusoidal timestep embedding width (default ``32``).
        :param distance_embed_dim: Intra-graph distance RBF width (default ``32``).
        :param cross_distance_embed_dim: Cross-graph distance RBF width (default ``32``).
        :param lig_max_radius: Ligand/atom RBF maximum radius in Ångströms (default ``5.0``).
        :param rec_max_radius: Receptor/atom-residue RBF maximum radius in Ångströms
            (default ``30.0``; honors ``ModelConfig.rec_distance_expansion_max``).
        :param cross_max_distance: Cross-edge RBF maximum radius in Ångströms (default ``80.0``).
        :param embedding_type: Timestep embedding type (``"sinusoidal"``).
        :param embedding_scale: Sinusoidal timestep multiplier (default ``10000.0``).
        :param lm_embedding_type: Language-model embedding mode (``"esm"``, ``"precomputed"``, or ``None``).
        :param lm_embedding_dim: Language-model embedding width (default ``1280``).
        :param use_old_atom_encoder: Use legacy :class:`OldAtomEncoder` when ``True`` (default).
        :param use_second_order_repr: Include ``l = 2`` node irreps when ``True``.
        :param batch_norm: Enable ``EquivariantBatchNorm`` in conv layers (default ``True``).
        :param dropout: Dropout probability inside edge and conv MLPs.
        :param confidence_dropout: Dropout probability inside ``confidence_predictor``.
        :param confidence_no_batchnorm: Disable 1D BatchNorm in ``confidence_predictor`` when ``True``.
        :param num_confidence_outputs: Number of confidence logits (``2`` blind, ``1`` pocket).
        :param affinity_prediction: Append an auxiliary affinity output when ``True``.
        :param separate_noise_schedule: Use concatenated ``(tr, rot, tor)`` timestep embeddings.
        :param no_aminoacid_identities: Zero out receptor residue inputs when ``True``.
        :param flexible_sidechains: When ``True``, double the ``confidence_predictor`` input width
            (``4 * ns`` for ``num_conv_layers >= 3``) and zero-pad the atom readout branch during
            rigid inference (matching DiffDock-Pocket ``confidence_model/best_model.pt``).
        :param faster: Optional override for ``FasterTensorProduct`` selection; defaults to
            ``sh_lmax == 1 and not use_second_order_repr``.
        :param skip_bn_if_empty: Optional override for zero-edge BN skipping in conv layers;
            defaults to ``faster`` (``False`` for blind, ``True`` for DiffDock-Pocket).
        :param use_custom_kernel: Enable custom Metal tensor-product kernels in ``e3nn-mlx``.
        """
        super().__init__()
        self.ns = int(ns)
        self.nv = int(nv)
        self.num_conv_layers = int(num_conv_layers)
        self.sh_lmax = int(sh_lmax)
        self.sh_irreps = o3.Irreps.spherical_harmonics(self.sh_lmax)
        self.in_lig_edge_features = int(in_lig_edge_features)
        self.separate_noise_schedule = bool(separate_noise_schedule)
        self.base_sigma_embed_dim = int(sigma_embed_dim)
        self.sigma_embed_dim = self.base_sigma_embed_dim * (
            3 if self.separate_noise_schedule else 1
        )
        self.distance_embed_dim = int(distance_embed_dim)
        self.cross_distance_embed_dim = int(cross_distance_embed_dim)
        self.lig_max_radius = float(lig_max_radius)
        self.rec_max_radius = float(rec_max_radius)
        self.cross_max_distance = float(cross_max_distance)
        self.embedding_type = str(embedding_type)
        self.embedding_scale = float(embedding_scale)
        self.lm_embedding_type = lm_embedding_type
        self.lm_embedding_dim = (
            int(lm_embedding_dim) if self.lm_embedding_type is not None else 0
        )
        self.use_old_atom_encoder = bool(use_old_atom_encoder)
        self.use_second_order_repr = bool(use_second_order_repr)
        self.batch_norm = bool(batch_norm)
        self.dropout = float(dropout)
        self.confidence_dropout = float(confidence_dropout)
        self.confidence_no_batchnorm = bool(confidence_no_batchnorm)
        self.num_confidence_outputs = int(num_confidence_outputs)
        self.affinity_prediction = bool(affinity_prediction)
        self.no_aminoacid_identities = bool(no_aminoacid_identities)
        self.flexible_sidechains = bool(flexible_sidechains)
        self.faster = (
            (self.sh_lmax == 1 and not self.use_second_order_repr)
            if faster is None
            else bool(faster)
        )
        self.skip_bn_if_empty = (
            self.faster if skip_bn_if_empty is None else bool(skip_bn_if_empty)
        )

        self.timestep_emb_func = get_timestep_embedding(
            self.embedding_type, self.base_sigma_embed_dim, self.embedding_scale
        )

        # Node & edge embeddings (exact PyTorch AAOldModel attribute names)
        if self.use_old_atom_encoder:
            self.lig_node_embedding: nn.Module = OldAtomEncoder(
                emb_dim=self.ns,
                feature_dims=LIG_FEATURE_DIMS,
                sigma_embed_dim=self.sigma_embed_dim,
            )
            self.rec_node_embedding: nn.Module = OldAtomEncoder(
                emb_dim=self.ns,
                feature_dims=REC_RESIDUE_FEATURE_DIMS,
                sigma_embed_dim=self.sigma_embed_dim,
                lm_embedding_type=self.lm_embedding_type,
                lm_embedding_dim=self.lm_embedding_dim if self.lm_embedding_dim > 0 else 1280,
            )
            self.atom_node_embedding: nn.Module = OldAtomEncoder(
                emb_dim=self.ns,
                feature_dims=REC_ATOM_FEATURE_DIMS,
                sigma_embed_dim=self.sigma_embed_dim,
            )
        else:
            self.lig_node_embedding = AtomEncoder(
                emb_dim=self.ns,
                feature_dims=LIG_FEATURE_DIMS,
                sigma_embed_dim=self.sigma_embed_dim,
            )
            self.rec_node_embedding = AtomEncoder(
                emb_dim=self.ns,
                feature_dims=REC_RESIDUE_FEATURE_DIMS,
                sigma_embed_dim=self.sigma_embed_dim,
                lm_embedding_dim=self.lm_embedding_dim,
            )
            self.atom_node_embedding = AtomEncoder(
                emb_dim=self.ns,
                feature_dims=REC_ATOM_FEATURE_DIMS,
                sigma_embed_dim=self.sigma_embed_dim,
            )

        self.lig_edge_embedding = nn.Sequential(
            nn.Linear(
                self.in_lig_edge_features + self.sigma_embed_dim + self.distance_embed_dim,
                self.ns,
            ),
            nn.ReLU(),
            nn.Dropout(self.dropout),
            nn.Linear(self.ns, self.ns),
        )
        self.rec_edge_embedding = nn.Sequential(
            nn.Linear(self.sigma_embed_dim + self.distance_embed_dim, self.ns),
            nn.ReLU(),
            nn.Dropout(self.dropout),
            nn.Linear(self.ns, self.ns),
        )
        self.atom_edge_embedding = nn.Sequential(
            nn.Linear(self.sigma_embed_dim + self.distance_embed_dim, self.ns),
            nn.ReLU(),
            nn.Dropout(self.dropout),
            nn.Linear(self.ns, self.ns),
        )
        self.lr_edge_embedding = nn.Sequential(
            nn.Linear(self.sigma_embed_dim + self.cross_distance_embed_dim, self.ns),
            nn.ReLU(),
            nn.Dropout(self.dropout),
            nn.Linear(self.ns, self.ns),
        )
        self.ar_edge_embedding = nn.Sequential(
            nn.Linear(self.sigma_embed_dim + self.distance_embed_dim, self.ns),
            nn.ReLU(),
            nn.Dropout(self.dropout),
            nn.Linear(self.ns, self.ns),
        )
        self.la_edge_embedding = nn.Sequential(
            nn.Linear(self.sigma_embed_dim + self.cross_distance_embed_dim, self.ns),
            nn.ReLU(),
            nn.Dropout(self.dropout),
            nn.Linear(self.ns, self.ns),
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

        # AAOldModel always keeps full ns pseudoscalars (reduce_pseudoscalars=False)
        irrep_seq = get_irrep_seq(
            self.ns, self.nv, self.use_second_order_repr, reduce_pseudoscalars=False
        )

        # Instantiate ALL 9 * num_conv_layers (45) layers including conv_layers[39..44]
        # so strict=True weight loading matches both blind and pocket checkpoints verbatim.
        self.conv_layers: list[OldTensorProductConvLayer] = []
        for i in range(self.num_conv_layers):
            in_ir = irrep_seq[min(i, len(irrep_seq) - 1)]
            out_ir = irrep_seq[min(i + 1, len(irrep_seq) - 1)]
            for _ in range(9):
                self.conv_layers.append(
                    OldTensorProductConvLayer(
                        in_irreps=in_ir,
                        sh_irreps=self.sh_irreps,
                        out_irreps=out_ir,
                        n_edge_features=3 * self.ns,
                        residual=False,
                        batch_norm=self.batch_norm,
                        dropout=self.dropout,
                        use_custom_kernel=use_custom_kernel,
                        faster=self.faster,
                        skip_bn_if_empty=self.skip_bn_if_empty,
                    )
                )

        output_confidence_dim = self.num_confidence_outputs + (
            1 if self.affinity_prediction else 0
        )
        readout_in = 2 * self.ns if self.num_conv_layers >= 3 else self.ns
        if self.flexible_sidechains:
            readout_in *= 2
        self.confidence_predictor = nn.Sequential(
            nn.Linear(readout_in, self.ns),
            nn.BatchNorm(self.ns) if not self.confidence_no_batchnorm else nn.Identity(),
            nn.ReLU(),
            nn.Dropout(self.confidence_dropout),
            nn.Linear(self.ns, self.ns),
            nn.BatchNorm(self.ns) if not self.confidence_no_batchnorm else nn.Identity(),
            nn.ReLU(),
            nn.Dropout(self.confidence_dropout),
            nn.Linear(self.ns, output_confidence_dim),
        )

        object.__setattr__(self, "_compiled_cache", OrderedDict())

    @classmethod
    def from_config(
        cls, params: Mapping[str, Any], *, use_custom_kernel: bool = True
    ) -> DiffDockConfidenceModel:
        """
        Instantiate dynamically from upstream ``confidence_model/model_parameters.yml``.

        :param params: Mapping or ``ModelConfig`` loaded from ``model_parameters.yml``.
        :param use_custom_kernel: Enable custom Metal tensor-product kernels in ``e3nn-mlx``.
        :return: Initialized ``DiffDockConfidenceModel`` instance.
        :raises NotImplementedError: If ``parallel > 1`` is set in ``params``.
        """
        if int(params.get("parallel", 1)) != 1:
            raise NotImplementedError("parallel > 1 is not used by DiffDock-L v1.1")
        raw_use_old = params.get("use_old_atom_encoder")
        use_old_atom_encoder = True if raw_use_old is None else bool(raw_use_old)
        # Upstream get_model() defaults rec_max_radius=30.0 (NOT receptor_radius=15.0)
        rec_max_radius = float(
            params["rec_distance_expansion_max"]
            if params.get("rec_distance_expansion_max") is not None
            else params.get("rec_max_radius", 30.0)
        )
        lm_dim = (
            int(params["lm_embedding_dim"])
            if params.get("lm_embedding_dim") is not None
            else 1280
        )
        return cls(
            ns=int(params["ns"]),
            nv=int(params["nv"]),
            num_conv_layers=int(params["num_conv_layers"]),
            sh_lmax=int(params.get("sh_lmax", 2)),
            in_lig_edge_features=int(params.get("in_lig_edge_features", IN_LIG_EDGE_FEATURES)),
            sigma_embed_dim=int(params["sigma_embed_dim"]),
            distance_embed_dim=int(params["distance_embed_dim"]),
            cross_distance_embed_dim=int(params["cross_distance_embed_dim"]),
            lig_max_radius=float(params.get("max_radius", 5.0)),
            rec_max_radius=rec_max_radius,
            cross_max_distance=float(params.get("cross_max_distance", 80.0)),
            embedding_type=str(params.get("embedding_type", "sinusoidal")),
            embedding_scale=float(params.get("embedding_scale", 10000.0)),
            lm_embedding_type=_resolve_conf_lm_type(params),
            lm_embedding_dim=lm_dim,
            use_old_atom_encoder=use_old_atom_encoder,
            use_second_order_repr=bool(params.get("use_second_order_repr", False)),
            batch_norm=not bool(params.get("no_batch_norm", False)),
            dropout=float(params.get("dropout", 0.1)),
            confidence_dropout=float(params.get("confidence_dropout", 0.0)),
            confidence_no_batchnorm=bool(params.get("confidence_no_batchnorm", False)),
            num_confidence_outputs=_resolve_num_confidence_outputs(params),
            affinity_prediction=bool(params.get("affinity_prediction", False)),
            separate_noise_schedule=bool(params.get("separate_noise_schedule", False)),
            no_aminoacid_identities=bool(params.get("no_aminoacid_identities", False)),
            flexible_sidechains=bool(params.get("flexible_sidechains", False)),
            use_custom_kernel=use_custom_kernel,
        )

    def _clear_compiled_cache(self) -> None:
        self._compiled_cache.clear()

    def load_weights(self, file_or_weights, strict: bool = True):
        self._clear_compiled_cache()
        return super().load_weights(file_or_weights, strict=strict)

    def eval(self):
        self._clear_compiled_cache()
        return super().eval()

    def train(self, mode: bool = True):
        self._clear_compiled_cache()
        return super().train(mode)

    def _compute_time_embedding(
        self, t_tr: mx.array, t_rot: mx.array, t_tor: mx.array
    ) -> mx.array:
        if self.separate_noise_schedule:
            return mx.concatenate(
                [
                    self.timestep_emb_func(t_tr),
                    self.timestep_emb_func(t_rot),
                    self.timestep_emb_func(t_tor),
                ],
                axis=1,
            )
        return self.timestep_emb_func(t_tr)

    def _forward_core(
        self,
        lig_x: mx.array,
        rec_x: mx.array,
        atom_x: mx.array,
        lig_src: mx.array,
        lig_dst: mx.array,
        lig_dst_g: mx.array,
        lig_vec: mx.array,
        lig_dist: mx.array,
        lig_mask: mx.array,
        lig_bond_attr: mx.array,
        rec_src: mx.array,
        rec_dst: mx.array,
        rec_dst_g: mx.array,
        rec_vec: mx.array,
        rec_dist: mx.array,
        rec_mask: mx.array,
        atom_src: mx.array,
        atom_dst: mx.array,
        atom_dst_g: mx.array,
        atom_vec: mx.array,
        atom_dist: mx.array,
        atom_mask: mx.array,
        lr_src: mx.array,
        lr_dst: mx.array,
        lr_dst_g: mx.array,
        lr_vec: mx.array,
        lr_dist: mx.array,
        lr_mask: mx.array,
        la_src: mx.array,
        la_dst: mx.array,
        la_dst_g: mx.array,
        la_vec: mx.array,
        la_dist: mx.array,
        la_mask: mx.array,
        ar_src: mx.array,
        ar_dst: mx.array,
        ar_dst_g: mx.array,
        ar_vec: mx.array,
        ar_dist: mx.array,
        ar_mask: mx.array,
        t_tr: mx.array,
        t_rot: mx.array,
        t_tor: mx.array,
        *,
        n_lig: int,
        n_rec: int,
        n_atom: int,
        num_graphs: int = 1,
        lig_batch: mx.array | None = None,
        capture_intermediates: bool = False,
    ) -> mx.array | tuple[mx.array, dict[str, mx.array]]:
        intermediates: dict[str, mx.array] = {}
        if self.no_aminoacid_identities:
            rec_x = rec_x * 0.0

        sigma_emb = self._compute_time_embedding(t_tr, t_rot, t_tor)  # (1, sigma_dim)

        # 1. Node embeddings (CRITICAL: matches old_aa_model.py:409 verbatim!)
        lig_sigma = mx.broadcast_to(sigma_emb, (n_lig, self.sigma_embed_dim))
        rec_sigma = mx.broadcast_to(sigma_emb, (n_rec, self.sigma_embed_dim))
        atom_sigma = mx.broadcast_to(sigma_emb, (n_atom, self.sigma_embed_dim))

        lig_node_attr = self.lig_node_embedding(
            mx.concatenate([lig_x, lig_sigma], axis=1)
        )
        rec_node_attr = self.rec_node_embedding(
            mx.concatenate([rec_x, rec_sigma], axis=1)
        )
        atom_node_attr = self.atom_node_embedding(
            mx.concatenate([atom_x, atom_sigma], axis=1)
        )
        if capture_intermediates:
            intermediates["lig_node_embedded"] = lig_node_attr
            intermediates["rec_node_embedded"] = rec_node_attr
            intermediates["atom_node_embedded"] = atom_node_attr

        # 2. Edge embeddings (exact upstream distance expansions)
        lig_edge_attr = self.lig_edge_embedding(
            mx.concatenate(
                [
                    lig_bond_attr,
                    mx.broadcast_to(sigma_emb, (lig_src.shape[0], self.sigma_embed_dim)),
                    self.lig_distance_expansion(lig_dist),
                ],
                axis=1,
            )
        )
        rec_edge_attr = self.rec_edge_embedding(
            mx.concatenate(
                [
                    mx.broadcast_to(sigma_emb, (rec_src.shape[0], self.sigma_embed_dim)),
                    self.rec_distance_expansion(rec_dist),
                ],
                axis=1,
            )
        )
        atom_edge_attr = self.atom_edge_embedding(
            mx.concatenate(
                [
                    mx.broadcast_to(sigma_emb, (atom_src.shape[0], self.sigma_embed_dim)),
                    # Upstream old_aa_model.py:440 uses lig_distance_expansion(0..5)
                    self.lig_distance_expansion(atom_dist),
                ],
                axis=1,
            )
        )
        lr_edge_attr = self.lr_edge_embedding(
            mx.concatenate(
                [
                    mx.broadcast_to(sigma_emb, (lr_src.shape[0], self.sigma_embed_dim)),
                    self.cross_distance_expansion(lr_dist),
                ],
                axis=1,
            )
        )
        la_edge_attr = self.la_edge_embedding(
            mx.concatenate(
                [
                    mx.broadcast_to(sigma_emb, (la_src.shape[0], self.sigma_embed_dim)),
                    # Upstream old_aa_model.py:476 uses cross_distance_expansion(0..80)
                    self.cross_distance_expansion(la_dist),
                ],
                axis=1,
            )
        )
        ar_edge_attr = self.ar_edge_embedding(
            mx.concatenate(
                [
                    mx.broadcast_to(sigma_emb, (ar_src.shape[0], self.sigma_embed_dim)),
                    self.rec_distance_expansion(ar_dist),
                ],
                axis=1,
            )
        )

        # 3. Spherical harmonics (NOTE: reversed cross-edges reuse UN-NEGATED SH!)
        lig_edge_sh = o3.spherical_harmonics(
            self.sh_irreps, lig_vec, normalize=True, normalization="component"
        )
        rec_edge_sh = o3.spherical_harmonics(
            self.sh_irreps, rec_vec, normalize=True, normalization="component"
        )
        atom_edge_sh = o3.spherical_harmonics(
            self.sh_irreps, atom_vec, normalize=True, normalization="component"
        )
        lr_edge_sh = o3.spherical_harmonics(
            self.sh_irreps, lr_vec, normalize=True, normalization="component"
        )
        la_edge_sh = o3.spherical_harmonics(
            self.sh_irreps, la_vec, normalize=True, normalization="component"
        )
        ar_edge_sh = o3.spherical_harmonics(
            self.sh_irreps, ar_vec, normalize=True, normalization="component"
        )

        # Safe sink-routed reversed cross-edge scatter targets:
        # Forward lr: sender=rec (lr_src), receiver=lig (lr_dst)
        # Reversed rl: sender=lig (lr_dst_g), receiver=rec (lr_src on real, n_rec on pad)
        al_dst = mx.where(la_mask > 0.5, la_src, n_atom)
        rl_dst = mx.where(lr_mask > 0.5, lr_src, n_rec)
        ra_dst = mx.where(ar_mask > 0.5, ar_src, n_rec)

        # 4. Heterogeneous message-passing layers (conv_layers[39..44] skipped on last layer)
        for l_idx in range(self.num_conv_layers):
            base = 9 * l_idx

            # LIGAND updates
            lig_ea_ = mx.concatenate(
                [
                    lig_edge_attr,
                    lig_node_attr[lig_dst_g, : self.ns],
                    lig_node_attr[lig_src, : self.ns],
                ],
                axis=1,
            )
            lig_update = self.conv_layers[base + 0](
                lig_node_attr,
                lig_src,
                lig_dst,
                lig_ea_,
                lig_edge_sh,
                out_nodes=n_lig,
                edge_mask=lig_mask,
            )

            lr_ea_ = mx.concatenate(
                [
                    lr_edge_attr,
                    lig_node_attr[lr_dst_g, : self.ns],
                    rec_node_attr[lr_src, : self.ns],
                ],
                axis=1,
            )
            lr_update = self.conv_layers[base + 1](
                rec_node_attr,
                lr_src,
                lr_dst,
                lr_ea_,
                lr_edge_sh,
                out_nodes=n_lig,
                edge_mask=lr_mask,
            )

            la_ea_ = mx.concatenate(
                [
                    la_edge_attr,
                    lig_node_attr[la_dst_g, : self.ns],
                    atom_node_attr[la_src, : self.ns],
                ],
                axis=1,
            )
            la_update = self.conv_layers[base + 2](
                atom_node_attr,
                la_src,
                la_dst,
                la_ea_,
                la_edge_sh,
                out_nodes=n_lig,
                edge_mask=la_mask,
            )

            if l_idx != self.num_conv_layers - 1:
                # ATOM updates
                atom_ea_ = mx.concatenate(
                    [
                        atom_edge_attr,
                        atom_node_attr[atom_dst_g, : self.ns],
                        atom_node_attr[atom_src, : self.ns],
                    ],
                    axis=1,
                )
                atom_update = self.conv_layers[base + 3](
                    atom_node_attr,
                    atom_src,
                    atom_dst,
                    atom_ea_,
                    atom_edge_sh,
                    out_nodes=n_atom,
                    edge_mask=atom_mask,
                )

                al_ea_ = mx.concatenate(
                    [
                        la_edge_attr,
                        atom_node_attr[la_src, : self.ns],
                        lig_node_attr[la_dst_g, : self.ns],
                    ],
                    axis=1,
                )
                al_update = self.conv_layers[base + 4](
                    lig_node_attr,
                    la_dst_g,
                    al_dst,
                    al_ea_,
                    la_edge_sh,  # UN-NEGATED SH matching old_aa_model.py:256
                    out_nodes=n_atom,
                    edge_mask=la_mask,
                )

                ar_ea_ = mx.concatenate(
                    [
                        ar_edge_attr,
                        atom_node_attr[ar_dst_g, : self.ns],
                        rec_node_attr[ar_src, : self.ns],
                    ],
                    axis=1,
                )
                ar_update = self.conv_layers[base + 5](
                    rec_node_attr,
                    ar_src,
                    ar_dst,
                    ar_ea_,
                    ar_edge_sh,
                    out_nodes=n_atom,
                    edge_mask=ar_mask,
                )

                # RECEPTOR updates
                rec_ea_ = mx.concatenate(
                    [
                        rec_edge_attr,
                        rec_node_attr[rec_dst_g, : self.ns],
                        rec_node_attr[rec_src, : self.ns],
                    ],
                    axis=1,
                )
                rec_update = self.conv_layers[base + 6](
                    rec_node_attr,
                    rec_src,
                    rec_dst,
                    rec_ea_,
                    rec_edge_sh,
                    out_nodes=n_rec,
                    edge_mask=rec_mask,
                )

                rl_ea_ = mx.concatenate(
                    [
                        lr_edge_attr,
                        rec_node_attr[lr_src, : self.ns],
                        lig_node_attr[lr_dst_g, : self.ns],
                    ],
                    axis=1,
                )
                rl_update = self.conv_layers[base + 7](
                    lig_node_attr,
                    lr_dst_g,
                    rl_dst,
                    rl_ea_,
                    lr_edge_sh,  # UN-NEGATED SH matching old_aa_model.py:267
                    out_nodes=n_rec,
                    edge_mask=lr_mask,
                )

                ra_ea_ = mx.concatenate(
                    [
                        ar_edge_attr,
                        rec_node_attr[ar_src, : self.ns],
                        atom_node_attr[ar_dst_g, : self.ns],
                    ],
                    axis=1,
                )
                ra_update = self.conv_layers[base + 8](
                    atom_node_attr,
                    ar_dst_g,
                    ra_dst,
                    ra_ea_,
                    ar_edge_sh,  # UN-NEGATED SH matching old_aa_model.py:271
                    out_nodes=n_rec,
                    edge_mask=ar_mask,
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

        # 5. Confidence readout (2*ns ligand scalars, plus zero-padded 2*ns atom branch
        # when flexible_sidechains=True in rigid pocket mode -> global mean pool -> 3-layer MLP)
        if self.num_conv_layers >= 3:
            scalar_lig_attr = mx.concatenate(
                [lig_node_attr[:, : self.ns], lig_node_attr[:, -self.ns :]], axis=1
            )
        else:
            scalar_lig_attr = lig_node_attr[:, : self.ns]
        if num_graphs == 1:
            pooled = mx.mean(scalar_lig_attr, axis=0, keepdims=True)
        else:
            assert lig_batch is not None
            pooled = scatter_mean(scalar_lig_attr, lig_batch, dim_size=num_graphs)
        if self.flexible_sidechains:
            # Rigid inference (num_flexible_bonds == 0): zero-pad the atom branch
            # matching DiffDock-Pocket/models/all_atom_score_model.py:335-342.
            confidence_input = mx.concatenate([pooled, mx.zeros_like(pooled)], axis=1)
        else:
            confidence_input = pooled
        if capture_intermediates:
            intermediates["confidence_pooled"] = confidence_input

        confidence = self.confidence_predictor(confidence_input)
        if confidence.shape[-1] == 1:
            confidence = confidence.squeeze(axis=-1)

        if capture_intermediates:
            return confidence, intermediates
        return confidence

    def _unpack_inputs(
        self, inputs: ConfidenceModelInputs
    ) -> tuple[tuple[mx.array, ...], tuple[int, int, int, int]]:
        num_graphs = int(inputs.num_graphs)
        if num_graphs <= 0:
            raise ValueError(f"num_graphs must be positive, got {num_graphs}")
        n_lig = int(inputs.lig_x.shape[0])
        n_rec = int(inputs.rec_x.shape[0])
        n_atom = int(inputs.atom_x.shape[0])
        if inputs.lig_edges.edge_attr is None:
            raise ValueError("inputs.lig_edges.edge_attr must not be None")
        base_tensors: list[mx.array] = [
            inputs.lig_x,
            inputs.rec_x,
            inputs.atom_x,
            inputs.lig_edges.edge_src,
            inputs.lig_edges.edge_dst,
            inputs.lig_edges.edge_dst_gather,
            inputs.lig_edges.edge_vec,
            inputs.lig_edges.edge_dist,
            inputs.lig_edges.edge_mask,
            inputs.lig_edges.edge_attr,
            inputs.rec_edges.edge_src,
            inputs.rec_edges.edge_dst,
            inputs.rec_edges.edge_dst_gather,
            inputs.rec_edges.edge_vec,
            inputs.rec_edges.edge_dist,
            inputs.rec_edges.edge_mask,
            inputs.atom_edges.edge_src,
            inputs.atom_edges.edge_dst,
            inputs.atom_edges.edge_dst_gather,
            inputs.atom_edges.edge_vec,
            inputs.atom_edges.edge_dist,
            inputs.atom_edges.edge_mask,
            inputs.lr_edges.edge_src,
            inputs.lr_edges.edge_dst,
            inputs.lr_edges.edge_dst_gather,
            inputs.lr_edges.edge_vec,
            inputs.lr_edges.edge_dist,
            inputs.lr_edges.edge_mask,
            inputs.la_edges.edge_src,
            inputs.la_edges.edge_dst,
            inputs.la_edges.edge_dst_gather,
            inputs.la_edges.edge_vec,
            inputs.la_edges.edge_dist,
            inputs.la_edges.edge_mask,
            inputs.ar_edges.edge_src,
            inputs.ar_edges.edge_dst,
            inputs.ar_edges.edge_dst_gather,
            inputs.ar_edges.edge_vec,
            inputs.ar_edges.edge_dist,
            inputs.ar_edges.edge_mask,
            mx.array([inputs.t_tr], dtype=mx.float32),
            mx.array([inputs.t_rot], dtype=mx.float32),
            mx.array([inputs.t_tor], dtype=mx.float32),
        ]
        if num_graphs > 1:
            lig_batch = (
                inputs.lig_batch
                if inputs.lig_batch is not None
                else mx.zeros((n_lig,), dtype=mx.int32)
            )
            base_tensors.append(lig_batch)
        return tuple(base_tensors), (num_graphs, n_lig, n_rec, n_atom)

    def _dispatch_flat(
        self,
        flat_args: tuple[mx.array, ...],
        *,
        num_graphs: int,
        n_lig: int,
        n_rec: int,
        n_atom: int,
        capture_intermediates: bool = False,
    ):
        core = flat_args[:43]
        lig_batch = flat_args[43] if num_graphs > 1 else None
        return self._forward_core(
            *core,
            n_lig=n_lig,
            n_rec=n_rec,
            n_atom=n_atom,
            num_graphs=num_graphs,
            lig_batch=lig_batch,
            capture_intermediates=capture_intermediates,
        )

    def __call__(
        self, inputs: ConfidenceModelInputs, *, return_intermediates: bool = False
    ):
        """
        Run an eager forward pass returning confidence logits.

        :param inputs: Bucket-padded ``ConfidenceModelInputs`` for ``B >= 1`` poses.
        :param return_intermediates: When ``True``, return ``(confidence, intermediates)``.
        :return: Confidence logits of shape ``(B, num_confidence_outputs)`` (or ``(B,)`` when
            ``num_confidence_outputs == 1``), optionally paired with intermediates dict.
        """
        flat, (num_graphs, n_lig, n_rec, n_atom) = self._unpack_inputs(inputs)
        return self._dispatch_flat(
            flat,
            num_graphs=num_graphs,
            n_lig=n_lig,
            n_rec=n_rec,
            n_atom=n_atom,
            capture_intermediates=return_intermediates,
        )

    def compiled_forward(self, inputs: ConfidenceModelInputs) -> mx.array:
        """
        Run an ``mx.compile``-accelerated forward pass on bucket-padded ``ConfidenceModelInputs``.

        :param inputs: Bucket-padded ``ConfidenceModelInputs`` for ``B >= 1`` poses.
        :return: Confidence logits of shape ``(B, num_confidence_outputs)`` (or ``(B,)`` when
            ``num_confidence_outputs == 1``).
        """
        flat, (num_graphs, n_lig, n_rec, n_atom) = self._unpack_inputs(inputs)
        cache_key: tuple[int, ...] = (
            (n_lig, n_rec, n_atom)
            if num_graphs == 1
            else (num_graphs, n_lig, n_rec, n_atom)
        )
        compiled_fn = self._compiled_cache.get(cache_key)
        if compiled_fn is not None:
            self._compiled_cache.move_to_end(cache_key)
        else:

            def _fn(*args: mx.array) -> mx.array:
                out = self._dispatch_flat(
                    args,
                    num_graphs=num_graphs,
                    n_lig=n_lig,
                    n_rec=n_rec,
                    n_atom=n_atom,
                    capture_intermediates=False,
                )
                assert isinstance(out, mx.array)
                return out

            compiled_fn = mx.compile(_fn, inputs=self.state)
            self._compiled_cache[cache_key] = compiled_fn
            if len(self._compiled_cache) > _COMPILED_CACHE_MAXSIZE:
                self._compiled_cache.popitem(last=False)
        return compiled_fn(*flat)


__all__ = [
    "ConfidenceModelInputs",
    "DiffDockConfidenceModel",
    "prepare_confidence_inputs",
    "prepare_confidence_inputs_batch",
    "prepare_confidence_inputs_from_graph",
]
