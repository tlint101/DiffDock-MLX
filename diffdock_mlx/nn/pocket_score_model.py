"""DiffDock-Pocket / RLDiff all-atom SE(3)-equivariant score model.

Pure-MLX port of ``.ref/DiffDock-Pocket/models/all_atom_score_model.py:TensorProductScoreModel``
for rigid pocket-targeted docking (e.g. OPIG ``DD_Pocket_RL_score_model.pt`` with
``ns=60, nv=10, num_conv_layers=6, sh_lmax=1, use_old_atom_encoder=False``) and
legacy ``OldAtomEncoder`` checkpoints.

Runtime zero-PyTorch guarantee: this module never imports ``torch`` or ``torch_geometric``.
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
    AllAtomScoreStepGraph,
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
    unsimplified_full_tp_irreps,
)

_COMPILED_CACHE_MAXSIZE: int = 16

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


def _resolve_lm_type(params: Mapping[str, Any]) -> str | None:
    """Resolve upstream language-model embedding type from ``model_parameters.yml``."""
    if bool(params.get("no_aminoacid_identities", False)):
        return None
    explicit = params.get("lm_embedding_type")
    if explicit is not None and explicit is not False:
        return str(explicit)
    for key in (
        "esm_embeddings_path",
        "esm_embeddings_model",
        "pdbbind_esm_embeddings_path",
        "moad_esm_embeddings_path",
        "pdbsidechain_esm_embeddings_path",
    ):
        if params.get(key) is not None:
            return "esm"
    return None


def _resolve_lm_dim(params: Mapping[str, Any], lm_type: str | None) -> int:
    """Resolve language-model embedding width (default ``1280`` for ESM-2 650M)."""
    if lm_type is None or bool(params.get("no_aminoacid_identities", False)):
        return 0
    if params.get("lm_embedding_dim") is not None:
        return int(params["lm_embedding_dim"])
    return 1280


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

    lig_ei = np.asarray(lig_edge_index, dtype=np.int64).reshape(2, -1)
    lig_ea = np.asarray(lig_edge_attr, dtype=np.float32)
    rec_ei = np.asarray(rec_edge_index, dtype=np.int64).reshape(2, -1)
    atom_ei = np.asarray(atom_edge_index, dtype=np.int64).reshape(2, -1)
    lr_ei = np.asarray(lr_edge_index, dtype=np.int64).reshape(2, -1)
    la_ei = np.asarray(la_edge_index, dtype=np.int64).reshape(2, -1)
    ar_ei = np.asarray(ar_edge_index, dtype=np.int64).reshape(2, -1)
    tor_b = np.asarray(tor_bonds, dtype=np.int32).reshape(2, -1)
    tor_ei = np.asarray(tor_edge_index, dtype=np.int64).reshape(2, -1)

    def _bsize(e_count: int) -> int | None:
        if not bucket_pad:
            return e_count
        return None if e_count > 0 else 0

    if tor_b.shape[1] > 0:
        if tor_bond_pos is not None:
            bond_pos = np.asarray(tor_bond_pos, dtype=np.float32)
            expected_shape = (int(tor_b.shape[1]), 3)
            if bond_pos.shape != expected_shape:
                raise ValueError(
                    f"tor_bond_pos must have shape {expected_shape}, got {bond_pos.shape}"
                )
        else:
            bond_pos = (0.5 * (lig_pos_np[tor_b[0]] + lig_pos_np[tor_b[1]])).astype(np.float32)
        tor_edges: PaddedEdges | None = pad_diffdock_edges(
            tor_ei,
            pos_receiver=bond_pos,
            pos_sender=lig_pos_np,
            bucket_size=_bsize(int(tor_ei.shape[1])),
            as_mlx=True,
        )
    else:
        tor_edges = None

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
    if full_rec_x is not None:
        rec_x = (
            full_rec_x
            if step_graph.all_residues_kept
            else full_rec_x[step_graph.residues_to_keep]
        )
    else:
        if esm_embeddings is None:
            raise ValueError("Either esm_embeddings or full_rec_x must be provided")
        kept_esm = np.asarray(esm_embeddings, dtype=np.float32)[
            step_graph.residues_to_keep
        ]
        rec_x = np.concatenate(
            [step_graph.rec_residue_features.astype(np.float32), kept_esm], axis=1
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

    lig_x_single = np.asarray(ligand.atom_features, dtype=np.float32)
    n_lig_single = int(lig_x_single.shape[0])
    k_rot = int(step_graphs[0].tor_bonds.shape[1])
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
    tor_b_parts: list[np.ndarray] = []
    tor_bond_pos_parts: list[np.ndarray] = []
    tor_ei_parts: list[np.ndarray] = []
    has_tor_bond_pos = True

    rec_off = 0
    atom_off = 0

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
        g_atom_pos = np.asarray(g.atom_pos, dtype=np.float32)
        n_rec_g = int(g_rec_pos.shape[0])
        n_atom_g = int(g_atom_pos.shape[0])

        if full_rec_x is not None:
            rec_x_g = (
                full_rec_x if g.all_residues_kept else full_rec_x[g.residues_to_keep]
            )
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
        lr_ei_parts.append(
            np.stack([lr_ei_g[0] + lig_off, lr_ei_g[1] + rec_off], axis=0)
        )

        la_ei_g = np.asarray(g.la_edge_index, dtype=np.int64).reshape(2, -1)
        la_ei_parts.append(
            np.stack([la_ei_g[0] + lig_off, la_ei_g[1] + atom_off], axis=0)
        )

        ar_ei_g = np.asarray(g.ar_edge_index, dtype=np.int64).reshape(2, -1)
        ar_ei_parts.append(
            np.stack([ar_ei_g[0] + atom_off, ar_ei_g[1] + rec_off], axis=0)
        )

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
        atom_off += n_atom_g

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
    return prepare_all_atom_score_inputs(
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
        tor_bonds=tor_bonds_all,
        tor_edge_index=tor_ei_all,
        tor_bond_pos=tor_bond_pos_all,
        t_tr=t_tr,
        tr_sigma=tr_sigma,
        rot_sigma=rot_sigma,
        tor_sigma=tor_sigma,
        so3_score_norm=so3_score_norm,
        torus_score_norm=torus_score_norm,
        override_score_norm=override_score_norm,
        bucket_pad=bucket_pad,
        num_graphs=num_graphs,
        lig_batch=lig_batch,
    )


class DiffDockAllAtomScoreModel(nn.Module):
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

        # Node embeddings (exact PyTorch all_atom_score_model.py attribute names)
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

        # Edge embeddings (6 edge families: lig, rec, atom, lr, ar, la)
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

        # DiffDock-Pocket always keeps full ns pseudoscalars (reduce_pseudoscalars=False)
        irrep_seq = get_irrep_seq(
            self.ns, self.nv, self.use_second_order_repr, reduce_pseudoscalars=False
        )

        # Instantiate ALL 9 * num_conv_layers (54 for L=6) convs for strict=True loading,
        # including unused final-layer atom/receptor convs [9*(L-1)+3 .. 9*L-1].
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
                        skip_bn_if_empty=True,
                    )
                )

        # Translation & rotation readout head
        self.center_distance_expansion = GaussianSmearing(
            0.0, self.center_max_distance, self.distance_embed_dim
        )
        self.center_edge_embedding = nn.Sequential(
            nn.Linear(self.distance_embed_dim + self.sigma_embed_dim, self.ns),
            nn.ReLU(),
            nn.Dropout(self.dropout),
            nn.Linear(self.ns, self.ns),
        )
        self.final_conv = OldTensorProductConvLayer(
            in_irreps=self.conv_layers[-1].out_irreps,
            sh_irreps=self.sh_irreps,
            out_irreps="2x1o + 2x1e" if not self.odd_parity else "1x1o + 1x1e",
            n_edge_features=2 * self.ns,
            residual=False,
            dropout=self.dropout,
            batch_norm=self.batch_norm,
            use_custom_kernel=use_custom_kernel,
            faster=self.faster,
            skip_bn_if_empty=True,
        )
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

        # Ligand torsion readout head (standard o3.TensorProduct, faster=False)
        if not self.no_torsion:
            self.final_edge_embedding = nn.Sequential(
                nn.Linear(self.distance_embed_dim, self.ns),
                nn.ReLU(),
                nn.Dropout(self.dropout),
                nn.Linear(self.ns, self.ns),
            )
            self.final_tp_tor = o3.FullTensorProduct(
                self.sh_irreps, "2e", use_custom_kernel=use_custom_kernel
            )
            tor_sh_irreps = (
                unsimplified_full_tp_irreps(self.sh_irreps, "2e")
                if self.use_second_order_repr
                else self.final_tp_tor.irreps_out
            )
            self.tor_bond_conv = OldTensorProductConvLayer(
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
            self.tor_final_layer = nn.Sequential(
                nn.Linear(
                    2 * self.ns if not self.odd_parity else self.ns,
                    self.ns,
                    bias=False,
                ),
                nn.Tanh(),
                nn.Dropout(self.dropout),
                nn.Linear(self.ns, 1, bias=False),
            )

        # Store bounded LRU compiled-function cache outside Module dict state.
        object.__setattr__(self, "_compiled_cache", OrderedDict())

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
        lm_type = _resolve_lm_type(params)
        lm_dim = _resolve_lm_dim(params, lm_type)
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
        tor_src: mx.array | None = None,
        tor_dst: mx.array | None = None,
        tor_dst_g: mx.array | None = None,
        tor_vec: mx.array | None = None,
        tor_dist: mx.array | None = None,
        tor_mask: mx.array | None = None,
        n_rot_bonds: int = 0,
        capture_intermediates: bool = False,
    ) -> (
        tuple[mx.array, mx.array, mx.array]
        | tuple[mx.array, mx.array, mx.array, dict[str, mx.array]]
    ):
        intermediates: dict[str, mx.array] = {}
        if self.no_aminoacid_identities:
            rec_x = rec_x * 0.0

        graph_sigma_emb = self.timestep_emb_func(t_tr)  # (1, sigma_embed_dim)

        # 1. Node embeddings (exact all_atom_score_model.py:474,497,521 feature order)
        lig_node_sigma_emb = mx.broadcast_to(
            graph_sigma_emb, (n_lig, self.sigma_embed_dim)
        )
        rec_node_sigma_emb = mx.broadcast_to(
            graph_sigma_emb, (n_rec, self.sigma_embed_dim)
        )
        atom_node_sigma_emb = mx.broadcast_to(
            graph_sigma_emb, (n_atom, self.sigma_embed_dim)
        )

        lig_node_attr = self.lig_node_embedding(
            mx.concatenate([lig_x, lig_node_sigma_emb], axis=1)
        )
        rec_node_attr = self.rec_node_embedding(
            mx.concatenate([rec_x, rec_node_sigma_emb], axis=1)
        )
        atom_node_attr = self.atom_node_embedding(
            mx.concatenate([atom_x, atom_node_sigma_emb], axis=1)
        )
        if capture_intermediates:
            intermediates["lig_node_embedded"] = lig_node_attr
            intermediates["rec_node_embedded"] = rec_node_attr
            intermediates["atom_node_embedded"] = atom_node_attr

        # 2. Edge embeddings (exact upstream distance expansions across all 6 families)
        lig_edge_attr = self.lig_edge_embedding(
            mx.concatenate(
                [
                    lig_bond_attr,
                    mx.broadcast_to(
                        graph_sigma_emb, (lig_src.shape[0], self.sigma_embed_dim)
                    ),
                    self.lig_distance_expansion(lig_dist),
                ],
                axis=1,
            )
        )
        rec_edge_attr = self.rec_edge_embedding(
            mx.concatenate(
                [
                    mx.broadcast_to(
                        graph_sigma_emb, (rec_src.shape[0], self.sigma_embed_dim)
                    ),
                    self.rec_distance_expansion(rec_dist),
                ],
                axis=1,
            )
        )
        atom_edge_attr = self.atom_edge_embedding(
            mx.concatenate(
                [
                    mx.broadcast_to(
                        graph_sigma_emb, (atom_src.shape[0], self.sigma_embed_dim)
                    ),
                    # Upstream all_atom_score_model.py:531 uses lig_distance_expansion(0..5)
                    self.lig_distance_expansion(atom_dist),
                ],
                axis=1,
            )
        )
        lr_edge_attr = self.lr_edge_embedding(
            mx.concatenate(
                [
                    mx.broadcast_to(
                        graph_sigma_emb, (lr_src.shape[0], self.sigma_embed_dim)
                    ),
                    self.cross_distance_expansion(lr_dist),
                ],
                axis=1,
            )
        )
        la_edge_attr = self.la_edge_embedding(
            mx.concatenate(
                [
                    mx.broadcast_to(
                        graph_sigma_emb, (la_src.shape[0], self.sigma_embed_dim)
                    ),
                    # Upstream all_atom_score_model.py:567 uses cross_distance_expansion(0..80)
                    self.cross_distance_expansion(la_dist),
                ],
                axis=1,
            )
        )
        ar_edge_attr = self.ar_edge_embedding(
            mx.concatenate(
                [
                    mx.broadcast_to(
                        graph_sigma_emb, (ar_src.shape[0], self.sigma_embed_dim)
                    ),
                    self.rec_distance_expansion(ar_dist),
                ],
                axis=1,
            )
        )

        # 3. Spherical harmonics (reversed al/rl/ra cross-edges reuse UN-NEGATED SH!)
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

        # Sink-routed reversed cross-edge scatter targets
        al_dst = mx.where(la_mask > 0.5, la_src, n_atom)
        rl_dst = mx.where(lr_mask > 0.5, lr_src, n_rec)
        ra_dst = mx.where(ar_mask > 0.5, ar_src, n_rec)

        # 4. Heterogeneous 9-way message passing (last layer executes ligand convs only)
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
                    la_edge_sh,  # UN-NEGATED SH matching all_atom_score_model.py:296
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
                    lr_edge_sh,  # UN-NEGATED SH matching all_atom_score_model.py:308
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
                    ar_edge_sh,  # UN-NEGATED SH matching all_atom_score_model.py:312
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

            if capture_intermediates:
                if l_idx == 0:
                    intermediates["lig_post_conv_0"] = lig_node_attr
                if l_idx == self.num_conv_layers - 1:
                    intermediates["lig_post_conv_last"] = lig_node_attr

        # 5. Translation & rotation readout (center_conv -> 2x1o + 2x1e)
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
                [self.center_distance_expansion(center_dist), lig_node_sigma_emb],
                axis=1,
            )
        )
        if self.fixed_center_conv:
            center_edge_attr = mx.concatenate(
                [center_edge_attr, lig_node_attr[:, : self.ns]], axis=1
            )
        elif num_graphs == 1:
            center_edge_attr = mx.concatenate(
                [
                    center_edge_attr,
                    mx.broadcast_to(lig_node_attr[0:1, : self.ns], (n_lig, self.ns)),
                ],
                axis=1,
            )
        else:
            assert lig_batch is not None
            n_lig_per = n_lig // num_graphs
            first_idx = mx.arange(num_graphs, dtype=mx.int32) * n_lig_per
            center_edge_attr = mx.concatenate(
                [center_edge_attr, lig_node_attr[first_idx, : self.ns][lig_batch]],
                axis=1,
            )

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
        if capture_intermediates:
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
        tr_norm = mx.sqrt(mx.sum(tr_pred * tr_pred, axis=1, keepdims=True))
        tr_pred = (
            tr_pred
            / tr_norm
            * self.tr_final_layer(mx.concatenate([tr_norm, graph_sigma_b], axis=1))
        )
        rot_norm = mx.sqrt(mx.sum(rot_pred * rot_pred, axis=1, keepdims=True))
        rot_pred = (
            rot_pred
            / rot_norm
            * self.rot_final_layer(mx.concatenate([rot_norm, graph_sigma_b], axis=1))
        )

        if self.scale_by_sigma:
            tr_pred = tr_pred / tr_sigma.reshape(1, 1)
            rot_pred = rot_pred * so3_score_norm.reshape(1, 1)

        # 6. Ligand torsion readout (rigid-ligand guard returns empty (0,) tensor)
        if self.no_torsion or not has_torsion or n_rot_bonds == 0:
            tor_pred = mx.zeros((0,), dtype=mx.float32)
        else:
            assert tor_bonds is not None
            assert tor_src is not None
            assert tor_dst is not None
            assert tor_dst_g is not None
            assert tor_vec is not None
            assert tor_dist is not None
            assert tor_mask is not None

            tor_bond_vec = lig_pos[tor_bonds[1]] - lig_pos[tor_bonds[0]]
            tor_bond_attr = lig_node_attr[tor_bonds[0]] + lig_node_attr[tor_bonds[1]]
            tor_bonds_sh = o3.spherical_harmonics(
                "2e", tor_bond_vec, normalize=True, normalization="component"
            )
            tor_edge_sh_raw = o3.spherical_harmonics(
                self.sh_irreps, tor_vec, normalize=True, normalization="component"
            )
            tor_edge_sh = self.final_tp_tor(
                tor_edge_sh_raw, tor_bonds_sh[tor_dst_g]
            )
            tor_edge_attr = self.final_edge_embedding(
                self.lig_distance_expansion(tor_dist)
            )
            tor_edge_attr = mx.concatenate(
                [
                    tor_edge_attr,
                    lig_node_attr[tor_src, : self.ns],
                    tor_bond_attr[tor_dst_g, : self.ns],
                ],
                axis=1,
            )
            tor_pred = self.tor_bond_conv(
                lig_node_attr,
                tor_src,
                tor_dst,
                tor_edge_attr,
                tor_edge_sh,
                out_nodes=n_rot_bonds,
                reduce="mean",
                edge_mask=tor_mask,
            )
            tor_pred = self.tor_final_layer(tor_pred).squeeze(axis=1)
            if self.scale_by_sigma:
                tor_pred = tor_pred * mx.sqrt(torus_score_norm)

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
        if num_graphs <= 0:
            raise ValueError(f"num_graphs must be positive, got {num_graphs}")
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

        if inputs.lig_edges.edge_attr is None:
            raise ValueError("inputs.lig_edges.edge_attr must not be None")
        base_tensors: list[mx.array] = [
            inputs.lig_x,
            inputs.lig_pos,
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
            mx.array(inputs.tr_sigma, dtype=mx.float32),
            mx.array(eff_so3, dtype=mx.float32),
            mx.array(eff_tor, dtype=mx.float32),
        ]
        if has_torsion:
            assert inputs.tor_edges is not None
            base_tensors.extend(
                [
                    inputs.tor_bonds,
                    inputs.tor_edges.edge_src,
                    inputs.tor_edges.edge_dst,
                    inputs.tor_edges.edge_dst_gather,
                    inputs.tor_edges.edge_vec,
                    inputs.tor_edges.edge_dist,
                    inputs.tor_edges.edge_mask,
                ]
            )
        if num_graphs > 1:
            lig_batch = (
                inputs.lig_batch
                if inputs.lig_batch is not None
                else mx.zeros((n_lig,), dtype=mx.int32)
            )
            base_tensors.append(lig_batch)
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
        *,
        num_graphs: int,
        n_lig: int,
        n_rec: int,
        n_atom: int,
        n_rot_bonds: int,
        has_torsion: bool,
        capture_intermediates: bool = False,
    ):
        core = flat_args[:45]
        cursor = 45
        if has_torsion:
            tor_bonds, tor_src, tor_dst, tor_dst_g, tor_vec, tor_dist, tor_mask = (
                flat_args[cursor : cursor + 7]
            )
            cursor += 7
        else:
            tor_bonds = tor_src = tor_dst = tor_dst_g = tor_vec = tor_dist = tor_mask = (
                None
            )
        lig_batch = flat_args[cursor] if num_graphs > 1 else None
        return self._forward_core(
            *core,
            n_lig=n_lig,
            n_rec=n_rec,
            n_atom=n_atom,
            num_graphs=num_graphs,
            lig_batch=lig_batch,
            has_torsion=has_torsion,
            tor_bonds=tor_bonds,
            tor_src=tor_src,
            tor_dst=tor_dst,
            tor_dst_g=tor_dst_g,
            tor_vec=tor_vec,
            tor_dist=tor_dist,
            tor_mask=tor_mask,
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
        num_graphs, n_lig, n_rec, n_atom, n_rot_bonds, has_torsion = meta
        return self._dispatch_flat(
            flat_args,
            num_graphs=num_graphs,
            n_lig=n_lig,
            n_rec=n_rec,
            n_atom=n_atom,
            n_rot_bonds=n_rot_bonds,
            has_torsion=has_torsion,
            capture_intermediates=return_intermediates,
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

        :param inputs: Bucket-padded :class:`AllAtomScoreModelInputs` for ``B >= 1`` poses.
        :param override_score_norm: Optional runtime override for ``so3_score_norm`` and/or
            ``torus_score_norm`` (e.g. for deterministic golden-fixture parity replay).
        :return: Tuple ``(tr_score, rot_score, tor_score)`` of shapes ``(B, 3)``, ``(B, 3)``,
            and ``(B * K,)`` (or ``(0,)`` when rigid).
        """
        flat_args, meta = self._unpack_inputs(
            inputs, override_score_norm=override_score_norm
        )
        num_graphs, n_lig, n_rec, n_atom, n_rot_bonds, has_torsion = meta
        cache_key: tuple[Any, ...] = (
            (n_lig, n_rec, n_atom, n_rot_bonds, has_torsion)
            if num_graphs == 1
            else (num_graphs, n_lig, n_rec, n_atom, n_rot_bonds, has_torsion)
        )
        compiled_fn = self._compiled_cache.get(cache_key)
        if compiled_fn is not None:
            self._compiled_cache.move_to_end(cache_key)
        else:

            def _fn(*args: mx.array):
                return self._dispatch_flat(
                    args,
                    num_graphs=num_graphs,
                    n_lig=n_lig,
                    n_rec=n_rec,
                    n_atom=n_atom,
                    n_rot_bonds=n_rot_bonds,
                    has_torsion=has_torsion,
                    capture_intermediates=False,
                )

            compiled_fn = mx.compile(_fn, inputs=self.state)
            self._compiled_cache[cache_key] = compiled_fn
            if len(self._compiled_cache) > _COMPILED_CACHE_MAXSIZE:
                self._compiled_cache.popitem(last=False)
        return compiled_fn(*flat_args)


__all__ = [
    "AllAtomScoreModelInputs",
    "DiffDockAllAtomScoreModel",
    "ScoreNormOverride",
    "prepare_all_atom_score_inputs",
    "prepare_all_atom_score_inputs_batch",
    "prepare_all_atom_score_inputs_from_graph",
]
