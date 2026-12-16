"""DiffDock v1.1 & DiffDock-Pocket all-atom SE(3)-equivariant confidence model.

Pure-MLX port of:
- Upstream ``DiffDock`` ``models/old_aa_model.py:AAOldModel`` (blind DiffDock-L ``v1.1.3``,
  ``sh_lmax=2``, ``427`` tensors, 2-class logit output)
- Upstream ``DiffDock-Pocket`` ``models/all_atom_score_model.py:TensorProductScoreModel``
  (``confidence_mode=True``, ``sh_lmax=1``, ``FasterTensorProduct``,
  ``skip_bn_if_empty=True``, ``flexible_sidechains=True`` zero-padded rigid readout,
  ``427`` tensors, scalar binary logit output)
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import mlx.core as mx
import numpy as np
from e3nn_mlx import o3
from mlx import nn

from diffdock_mlx.featurization.graph import ConfidenceGraph, PaddedEdges
from diffdock_mlx.featurization.ligand import LigandData
from diffdock_mlx.nn._mixins import (
    _AllAtomBackboneMixin,
    _collate_all_atom_graphs,
    _CompiledModelMixin,
    _EdgeTensors,
    _pack_all_atom_edges,
    _pad_all_atom_edges,
    _resolve_rec_x,
    _unpack_all_atom_edges,
)
from diffdock_mlx.nn.equivariant import (
    IN_LIG_EDGE_FEATURES,
    get_timestep_embedding,
    resolve_lm_config,
    scatter_mean,
    validate_lig_batch,
)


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

    return ConfidenceModelInputs(
        lig_x=mx.array(np.asarray(lig_x, dtype=np.float32)),
        rec_x=mx.array(np.asarray(rec_x, dtype=np.float32)),
        atom_x=mx.array(np.asarray(atom_x, dtype=np.float32)),
        lig_edges=lig_edges,
        rec_edges=rec_edges,
        atom_edges=atom_edges,
        lr_edges=lr_edges,
        la_edges=la_edges,
        ar_edges=ar_edges,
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
    rec_x = _resolve_rec_x(
        conf_graph, full_rec_x=full_rec_x, esm_embeddings=esm_embeddings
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

    batch = _collate_all_atom_graphs(
        conf_graphs,
        ligand,
        esm_embeddings=esm_embeddings,
        full_rec_x=full_rec_x,
        include_torsion=False,
    )
    return prepare_confidence_inputs(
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
        t_tr=t_tr,
        t_rot=t_rot,
        t_tor=t_tor,
        bucket_pad=bucket_pad,
        num_graphs=num_graphs,
        lig_batch=batch.lig_batch,
    )


class DiffDockConfidenceModel(_AllAtomBackboneMixin, _CompiledModelMixin, nn.Module):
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
        :raises ValueError: If ``num_conv_layers < 1``.
        """
        super().__init__()
        if int(num_conv_layers) < 1:
            raise ValueError(f"num_conv_layers must be >= 1, got {num_conv_layers}")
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
        self.use_second_order_repr = bool(use_second_order_repr)
        self.batch_norm = bool(batch_norm)
        self.dropout = float(dropout)
        self.confidence_dropout = float(confidence_dropout)
        self.confidence_no_batchnorm = bool(confidence_no_batchnorm)
        self.num_confidence_outputs = int(num_confidence_outputs)
        self.affinity_prediction = bool(affinity_prediction)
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

        # All-atom node/edge encoders, RBFs, and 9 * num_conv_layers convs directly on self
        self._init_all_atom_backbone(
            use_custom_kernel=use_custom_kernel,
            skip_bn_if_empty=self.skip_bn_if_empty,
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
        lm_type, lm_dim = resolve_lm_config(params)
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
            lm_embedding_type=lm_type,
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
        lig_edges: _EdgeTensors,
        rec_edges: _EdgeTensors,
        atom_edges: _EdgeTensors,
        lr_edges: _EdgeTensors,
        la_edges: _EdgeTensors,
        ar_edges: _EdgeTensors,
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
        sigma_emb = self._compute_time_embedding(t_tr, t_rot, t_tor)  # (1, sigma_dim)
        lig_node_attr, _, intermediates = self._run_all_atom_backbone(
            lig_x,
            rec_x,
            atom_x,
            lig_edges,
            rec_edges,
            atom_edges,
            lr_edges,
            la_edges,
            ar_edges,
            sigma_emb,
            n_lig=n_lig,
            n_rec=n_rec,
            n_atom=n_atom,
            capture_intermediates=capture_intermediates,
        )

        # Confidence readout (2*ns ligand scalars, plus zero-padded 2*ns atom branch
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
        if num_graphs < 1:
            raise ValueError(f"num_graphs must be >= 1, got {num_graphs}")
        n_lig = int(inputs.lig_x.shape[0])
        n_rec = int(inputs.rec_x.shape[0])
        n_atom = int(inputs.atom_x.shape[0])

        base_tensors: list[mx.array] = [inputs.lig_x, inputs.rec_x, inputs.atom_x]
        base_tensors.extend(_pack_all_atom_edges(inputs))
        base_tensors.extend(
            [
                mx.array([inputs.t_tr], dtype=mx.float32),
                mx.array([inputs.t_rot], dtype=mx.float32),
                mx.array([inputs.t_tor], dtype=mx.float32),
            ]
        )
        if num_graphs > 1:
            base_tensors.append(
                validate_lig_batch(inputs.lig_batch, num_graphs=num_graphs, n_lig=n_lig)
            )
        return tuple(base_tensors), (num_graphs, n_lig, n_rec, n_atom)

    def _dispatch_flat(
        self,
        flat_args: tuple[mx.array, ...],
        meta: tuple[int, int, int, int],
        *,
        capture_intermediates: bool = False,
    ):
        num_graphs, n_lig, n_rec, n_atom = meta
        lig_x, rec_x, atom_x = flat_args[0], flat_args[1], flat_args[2]
        edges, cursor = _unpack_all_atom_edges(flat_args, 3)
        lig_edges, rec_edges, atom_edges, lr_edges, la_edges, ar_edges = edges
        t_tr, t_rot, t_tor = flat_args[cursor : cursor + 3]
        cursor += 3
        lig_batch = flat_args[cursor] if num_graphs > 1 else None
        return self._forward_core(
            lig_x,
            rec_x,
            atom_x,
            lig_edges,
            rec_edges,
            atom_edges,
            lr_edges,
            la_edges,
            ar_edges,
            t_tr,
            t_rot,
            t_tor,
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
        flat, meta = self._unpack_inputs(inputs)
        return self._dispatch_flat(
            flat, meta, capture_intermediates=return_intermediates
        )

    def compiled_forward(self, inputs: ConfidenceModelInputs) -> mx.array:
        """
        Run an ``mx.compile``-accelerated forward pass on bucket-padded ``ConfidenceModelInputs``.

        Falls back to eager :meth:`__call__` when ``self.training`` is ``True`` so BatchNorm
        running statistics and Dropout RNG state execute accurately.

        :param inputs: Bucket-padded ``ConfidenceModelInputs`` for ``B >= 1`` poses.
        :return: Confidence logits of shape ``(B, num_confidence_outputs)`` (or ``(B,)`` when
            ``num_confidence_outputs == 1``).
        """
        if self.training:
            return self(inputs)
        flat, meta = self._unpack_inputs(inputs)
        out = self._run_compiled_forward(flat, meta)
        assert isinstance(out, mx.array)
        return out


__all__ = [
    "ConfidenceModelInputs",
    "DiffDockConfidenceModel",
    "prepare_confidence_inputs",
    "prepare_confidence_inputs_batch",
    "prepare_confidence_inputs_from_graph",
]
