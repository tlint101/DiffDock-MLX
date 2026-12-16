"""Architecture, parameter-count, caching, SO(3) equivariance, mx.compile, and weights tests.

All tests run purely in ``.venv`` with ZERO PyTorch.
"""

from __future__ import annotations

import importlib.util
import json
import subprocess
import sys
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import mlx.core as mx
import numpy as np
import pytest
import yaml
from e3nn_mlx import o3
from mlx.utils import tree_flatten, tree_unflatten

from diffdock_mlx.cli import build_arg_parser
from diffdock_mlx.config import InferenceConfig, ModelConfig, load_inference_config
from diffdock_mlx.convert import (
    build_arg_parser as build_convert_arg_parser,
)
from diffdock_mlx.convert import (
    convert_single_checkpoint,
    pt_key_to_mlx_key,
    sha256_file,
)
from diffdock_mlx.convert import main as convert_main
from diffdock_mlx.featurization import (
    build_confidence_graph,
    build_receptor_graph,
    build_score_graph,
    parse_receptor_pdb,
    prepare_ligand_conformer,
)
from diffdock_mlx.nn.confidence_model import (
    DiffDockConfidenceModel,
    prepare_confidence_inputs,
    prepare_confidence_inputs_batch,
    prepare_confidence_inputs_from_graph,
)
from diffdock_mlx.nn.equivariant import OldAtomEncoder, resolve_lm_config, validate_lig_batch
from diffdock_mlx.nn.pocket_score_model import (
    DiffDockAllAtomScoreModel,
    prepare_all_atom_score_inputs,
)
from diffdock_mlx.nn.score_model import (
    DiffDockScoreModel,
    prepare_score_inputs,
    prepare_score_inputs_batch,
    prepare_score_inputs_from_graph,
)
from diffdock_mlx.nn.weights import (
    DEFAULT_DOWNLOAD_DIR,
    DEFAULT_HF_REPO_ID,
    DEFAULT_HF_REVISION,
    DOWNLOAD_DIR_ENV_VAR,
    HF_REPO_ENV_VAR,
    HF_REVISION_ENV_VAR,
    load_model_parameters,
    load_score_and_confidence_models,
    load_single_model,
    resolve_download_dir,
    resolve_esm2_model_dir,
    resolve_model_dirs,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
CONVERTED_V11_DIR = (
    REPO_ROOT / "models"
    if (REPO_ROOT / "models" / "score_model" / "model.safetensors").is_file()
    else REPO_ROOT / "converted_models/v1.1"
)
PDB_6MOA = REPO_ROOT / "tutorial" / "data" / "6moa_protein_processed.pdb"
LIG_6MOA = REPO_ROOT / "tutorial" / "data" / "6moa_ligand.sdf"

# Official DiffDock-L v1.1 model hyperparameters for self-contained architecture tests.
_FALLBACK_V11_SCORE_PARAMS: dict[str, Any] = {
    "all_atoms": False,
    "asyncronous_noise_schedule": False,
    "cross_distance_embed_dim": 64,
    "cross_max_distance": 80,
    "depthwise_convolution": False,
    "distance_embed_dim": 64,
    "dropout": 0.1,
    "dynamic_max_cross": True,
    "embed_also_ligand": True,
    "embedding_scale": 1000,
    "embedding_type": "sinusoidal",
    "include_miscellaneous_atoms": False,
    "max_radius": 5.0,
    "no_aminoacid_identities": False,
    "no_batch_norm": False,
    "no_differentiate_convolutions": False,
    "no_torsion": False,
    "norm_by_sigma": False,
    "not_fixed_center_conv": False,
    "ns": 48,
    "num_conv_layers": 11,
    "num_prot_emb_layers": 3,
    "nv": 10,
    "odd_parity": False,
    "pdbbind_esm_embeddings_path": "data/esm2_3billion_embeddings.pt",
    "reduce_pseudoscalars": True,
    "scale_by_sigma": True,
    "separate_noise_schedule": False,
    "sh_lmax": 2,
    "sigma_embed_dim": 64,
    "smooth_edges": False,
    "tp_weights_layers": 2,
    "use_second_order_repr": False,
}

_FALLBACK_V11_CONF_PARAMS: dict[str, Any] = {
    "affinity_prediction": False,
    "all_atoms": True,
    "confidence_dropout": 0.0,
    "confidence_no_batchnorm": False,
    "cross_distance_embed_dim": 32,
    "cross_max_distance": 80,
    "distance_embed_dim": 32,
    "dropout": 0.1,
    "dynamic_max_cross": True,
    "embedding_scale": 10000,
    "embedding_type": "sinusoidal",
    "esm_embeddings_path": "data/esm2_3billion_embeddings.pt",
    "max_radius": 5.0,
    "no_batch_norm": False,
    "ns": 24,
    "num_conv_layers": 5,
    "nv": 6,
    "parallel": 1,
    "rmsd_classification_cutoff": [2.0],
    "separate_noise_schedule": False,
    "sigma_embed_dim": 32,
    "use_second_order_repr": False,
}

def _randomize_model_for_eval(model, seed: int) -> None:
    """Populate realistic non-trivial BN running stats + weights and switch to eval()."""
    rng = np.random.default_rng(seed)
    updates: list[tuple[str, mx.array]] = []
    for key, arr in tree_flatten(model.parameters()):
        shape = arr.shape
        if key.endswith("running_var"):
            val = rng.uniform(0.3, 2.5, size=shape).astype(np.float32)
        elif key.endswith("running_mean"):
            val = rng.normal(loc=0.0, scale=0.5, size=shape).astype(np.float32)
        elif key.endswith(("batch_norm.weight", ".layers.1.weight", ".layers.5.weight")):
            val = rng.uniform(0.5, 1.5, size=shape).astype(np.float32)
        elif key.endswith(("batch_norm.bias", ".layers.1.bias", ".layers.5.bias")):
            val = rng.normal(loc=0.0, scale=0.3, size=shape).astype(np.float32)
        else:
            scale = 0.25 / max(1.0, float(np.sqrt(shape[-1])) if len(shape) >= 2 else 1.0)
            val = rng.normal(loc=0.0, scale=scale, size=shape).astype(np.float32)
        updates.append((key, mx.array(val)))
    model.load_weights(updates, strict=True)
    model.eval()


def _make_synthetic_score_graph(
    rng: np.random.Generator,
    *,
    n_lig: int = 12,
    n_rec: int = 24,
    n_rot: int = 3,
    lm_dim: int = 1280,
) -> dict[str, np.ndarray]:
    lig_dims = [119, 4, 12, 12, 8, 10, 6, 6, 2, 8, 2, 2, 2, 2, 2, 2]
    lig_x = np.stack(
        [rng.integers(0, d, size=(n_lig,)) for d in lig_dims], axis=1
    ).astype(np.float32)
    lig_pos = rng.normal(loc=0.0, scale=2.5, size=(n_lig, 3)).astype(np.float32)

    rec_aa = rng.integers(0, 20, size=(n_rec, 1)).astype(np.float32)
    rec_esm = rng.normal(loc=0.0, scale=0.2, size=(n_rec, lm_dim)).astype(np.float32)
    rec_x = np.concatenate([rec_aa, rec_esm], axis=1)
    rec_pos = rng.normal(loc=0.0, scale=7.0, size=(n_rec, 3)).astype(np.float32)

    # Chain covalent edges + some non-covalent edges
    cov_u = np.arange(n_lig - 1, dtype=np.int64)
    cov_v = np.arange(1, n_lig, dtype=np.int64)
    lig_ei = np.stack(
        [np.concatenate([cov_u, cov_v]), np.concatenate([cov_v, cov_u])], axis=0
    )
    lig_ea = np.zeros((lig_ei.shape[1], 4), dtype=np.float32)
    lig_ea[:, 0] = 1.0

    # Receptor k-NN edges (k=6)
    rec_rows, rec_cols = [], []
    for i in range(n_rec):
        d = np.linalg.norm(rec_pos - rec_pos[i], axis=-1)
        d[i] = np.inf
        nbrs = np.argsort(d)[:6]
        rec_rows.append(np.full((6,), i, dtype=np.int64))
        rec_cols.append(nbrs)
    rec_ei = np.stack([np.concatenate(rec_rows), np.concatenate(rec_cols)], axis=0)

    # Cross edges within 15 Å (ensure non-empty)
    lr_rows, lr_cols = [], []
    for i in range(n_lig):
        d = np.linalg.norm(rec_pos - lig_pos[i], axis=-1)
        nbrs = np.where(d < 15.0)[0]
        if nbrs.size == 0:
            nbrs = np.argsort(d)[:4]
        lr_rows.append(np.full((nbrs.size,), i, dtype=np.int64))
        lr_cols.append(nbrs)
    lr_ei = np.stack([np.concatenate(lr_rows), np.concatenate(lr_cols)], axis=0)

    if n_rot > 0:
        tor_bonds = np.stack(
            [np.arange(n_rot, dtype=np.int64), np.arange(1, n_rot + 1, dtype=np.int64)],
            axis=0,
        )
        bond_pos = 0.5 * (lig_pos[tor_bonds[0]] + lig_pos[tor_bonds[1]])
        t_rows, t_cols = [], []
        for b in range(n_rot):
            d = np.linalg.norm(lig_pos - bond_pos[b], axis=-1)
            nbrs = np.where(d < 5.0)[0]
            if nbrs.size == 0:
                nbrs = np.argsort(d)[:4]
            t_rows.append(np.full((nbrs.size,), b, dtype=np.int64))
            t_cols.append(nbrs)
        tor_ei = np.stack([np.concatenate(t_rows), np.concatenate(t_cols)], axis=0)
    else:
        tor_bonds = np.zeros((2, 0), dtype=np.int64)
        tor_ei = np.zeros((2, 0), dtype=np.int64)

    return {
        "lig_x": lig_x,
        "lig_pos": lig_pos,
        "rec_x": rec_x,
        "rec_pos": rec_pos,
        "lig_edge_index": lig_ei,
        "lig_edge_attr": lig_ea,
        "rec_edge_index": rec_ei,
        "lr_edge_index": lr_ei,
        "tor_bonds": tor_bonds,
        "tor_edge_index": tor_ei,
    }


def _make_synthetic_confidence_graph(
    rng: np.random.Generator,
    *,
    n_lig: int = 10,
    n_rec: int = 16,
    atoms_per_res: int = 4,
    empty_la: bool = False,
) -> dict[str, np.ndarray]:
    base = _make_synthetic_score_graph(rng, n_lig=n_lig, n_rec=n_rec, n_rot=0, lm_dim=1280)
    n_atom = n_rec * atoms_per_res
    atom_dims = [38, 119, 23, 38]
    atom_x = np.stack(
        [rng.integers(0, d, size=(n_atom,)) for d in atom_dims], axis=1
    ).astype(np.float32)
    atom_to_res = np.repeat(np.arange(n_rec, dtype=np.int64), atoms_per_res)
    atom_pos = (
        base["rec_pos"][atom_to_res]
        + rng.normal(loc=0.0, scale=1.0, size=(n_atom, 3)).astype(np.float32)
    )

    # atom-atom kNN (k=4)
    a_rows, a_cols = [], []
    for i in range(n_atom):
        d = np.linalg.norm(atom_pos - atom_pos[i], axis=-1)
        d[i] = np.inf
        nbrs = np.argsort(d)[:4]
        a_rows.append(np.full((4,), i, dtype=np.int64))
        a_cols.append(nbrs)
    atom_ei = np.stack([np.concatenate(a_rows), np.concatenate(a_cols)], axis=0)

    # atom-rec 1-to-1
    ar_ei = np.stack([np.arange(n_atom, dtype=np.int64), atom_to_res], axis=0)

    # lig-atom edges
    if empty_la:
        la_ei = np.zeros((2, 0), dtype=np.int64)
    else:
        la_rows, la_cols = [], []
        for i in range(n_lig):
            d = np.linalg.norm(atom_pos - base["lig_pos"][i], axis=-1)
            nbrs = np.where(d < 6.0)[0]
            if nbrs.size == 0:
                nbrs = np.argsort(d)[:3]
            la_rows.append(np.full((nbrs.size,), i, dtype=np.int64))
            la_cols.append(nbrs)
        la_ei = np.stack([np.concatenate(la_rows), np.concatenate(la_cols)], axis=0)

    return {
        "lig_x": base["lig_x"],
        "lig_pos": base["lig_pos"],
        "rec_x": base["rec_x"],
        "rec_pos": base["rec_pos"],
        "atom_x": atom_x,
        "atom_pos": atom_pos,
        "lig_edge_index": base["lig_edge_index"],
        "lig_edge_attr": base["lig_edge_attr"],
        "rec_edge_index": base["rec_edge_index"],
        "atom_edge_index": atom_ei,
        "lr_edge_index": base["lr_edge_index"],
        "la_edge_index": la_ei,
        "ar_edge_index": ar_ei,
    }


def _random_so3_matrix(rng: np.random.Generator) -> np.ndarray:
    a, b, c = rng.uniform(0.0, 2.0 * np.pi, size=(3,))
    rot = np.asarray(
        o3.angles_to_matrix(mx.array(float(a)), mx.array(float(b)), mx.array(float(c))),
        dtype=np.float32,
    )
    assert np.isclose(np.linalg.det(rot), 1.0, atol=1e-5)
    return rot


# ---------------------------------------------------------------------------
# Phase 3 Architecture & Parameter-Count Tests
# ---------------------------------------------------------------------------


def test_nn_architecture_zero_torch_import():
    """Importing all Phase 3 runtime neural-network modules must never import torch."""
    code = (
        "import sys, diffdock_mlx.nn; "
        "assert 'torch' not in sys.modules, 'torch unexpectedly imported'"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr


def test_score_model_architecture_and_param_count():
    """DiffDockScoreModel matches exact v1.1 tensor & parameter counts."""
    model = DiffDockScoreModel.from_config(_FALLBACK_V11_SCORE_PARAMS)
    model.eval()

    flat = tree_flatten(model.parameters())
    total_params = sum(int(v.size) for _, v in flat)

    assert len(flat) == 331
    assert total_params == 30_225_026


def test_confidence_model_architecture_and_param_count():
    """DiffDockConfidenceModel matches exact v1.1 tensor & parameter counts."""
    model = DiffDockConfidenceModel.from_config(_FALLBACK_V11_CONF_PARAMS)
    model.eval()

    assert len(model.conv_layers) == 45
    assert model.num_confidence_outputs == 2

    flat = tree_flatten(model.parameters())
    total_params = sum(int(v.size) for _, v in flat)

    assert len(flat) == 427
    assert total_params == 4_773_026


# ---------------------------------------------------------------------------
# Phase 3 Receptor Embedding Cache Parity & Rigid Ligand Tests
# ---------------------------------------------------------------------------


def test_receptor_embedding_cache_parity():
    """Cached receptor embeddings match uncached < 1e-5 when uncropped & stay safe when cropped."""
    rng = np.random.default_rng(1001)
    model = DiffDockScoreModel(
        ns=16,
        nv=4,
        num_conv_layers=3,
        num_prot_emb_layers=2,
        sh_lmax=2,
        sigma_embed_dim=16,
        distance_embed_dim=16,
        cross_distance_embed_dim=16,
        lm_embedding_dim=32,
        dropout=0.0,
    )
    _randomize_model_for_eval(model, seed=1002)

    g = _make_synthetic_score_graph(rng, n_lig=10, n_rec=20, n_rot=3, lm_dim=32)
    rec_cache = model.maybe_precompute_receptor(
        g["rec_x"], g["rec_pos"], g["rec_edge_index"], bucket_pad=True
    )
    cached_node_before = np.asarray(rec_cache.rec_node_attr).copy()
    cached_edge_before = np.asarray(rec_cache.rec_edge_attr).copy()

    # 1. Uncropped (all_residues_kept=True): cached vs uncached across two timesteps
    for t_val, tr_sig in [(0.8, 8.0), (0.3, 1.5)]:
        inp_uncached = prepare_score_inputs(
            **g,
            t_tr=t_val,
            t_rot=t_val,
            t_tor=t_val,
            tr_sigma=tr_sig,
            so3_score_norm=1.25,
            torus_score_norm=0.75,
            all_residues_kept=True,
            rec_cache=None,
            bucket_pad=True,
        )
        inp_cached = prepare_score_inputs(
            **{**g, "rec_x": None},
            t_tr=t_val,
            t_rot=t_val,
            t_tor=t_val,
            tr_sigma=tr_sig,
            so3_score_norm=1.25,
            torus_score_norm=0.75,
            all_residues_kept=True,
            rec_cache=rec_cache,
            bucket_pad=True,
        )
        assert inp_cached.rec_x.shape == (0, 0)
        tr_u, rot_u, tor_u = model(inp_uncached)
        tr_c, rot_c, tor_c = model(inp_cached)
        tr_cc, rot_cc, tor_cc = model.compiled_forward(inp_cached)
        mx.eval(tr_u, rot_u, tor_u, tr_c, rot_c, tor_c, tr_cc, rot_cc, tor_cc)

        for name, a, b in [
            ("tr_eager", tr_u, tr_c),
            ("rot_eager", rot_u, rot_c),
            ("tor_eager", tor_u, tor_c),
            ("tr_compiled", tr_u, tr_cc),
            ("rot_compiled", rot_u, rot_cc),
            ("tor_compiled", tor_u, tor_cc),
        ]:
            diff = float(np.max(np.abs(np.asarray(a) - np.asarray(b))))
            assert diff < 1e-5, f"Receptor cache mismatch on {name} at t={t_val}: {diff:.3e}"

    # Verify cache tensors were never mutated across timesteps
    np.testing.assert_array_equal(np.asarray(rec_cache.rec_node_attr), cached_node_before)
    np.testing.assert_array_equal(np.asarray(rec_cache.rec_edge_attr), cached_edge_before)

    # 2. Cropped (all_residues_kept=False): passing full rec_cache must automatically bypass cache
    keep_n = 14
    mask = np.zeros((20,), dtype=bool)
    mask[:keep_n] = True
    rec_ei = g["rec_edge_index"]
    keep_e = mask[rec_ei[0]] & mask[rec_ei[1]]
    cropped_rec_ei = rec_ei[:, keep_e]
    lr_ei = g["lr_edge_index"]
    cropped_lr_ei = lr_ei[:, mask[lr_ei[1]]]
    g_cropped = {
        **g,
        "rec_x": g["rec_x"][:keep_n],
        "rec_pos": g["rec_pos"][:keep_n],
        "rec_edge_index": cropped_rec_ei,
        "lr_edge_index": cropped_lr_ei,
    }
    inp_crop_no_cache = prepare_score_inputs(
        **g_cropped,
        t_tr=0.2,
        t_rot=0.2,
        t_tor=0.2,
        tr_sigma=0.8,
        so3_score_norm=1.25,
        torus_score_norm=0.75,
        all_residues_kept=False,
        rec_cache=None,
    )
    inp_crop_with_cache = prepare_score_inputs(
        **g_cropped,
        t_tr=0.2,
        t_rot=0.2,
        t_tor=0.2,
        tr_sigma=0.8,
        so3_score_norm=1.25,
        torus_score_norm=0.75,
        all_residues_kept=False,
        rec_cache=rec_cache,
    )
    tr_a, rot_a, tor_a = model(inp_crop_no_cache)
    tr_b, rot_b, tor_b = model(inp_crop_with_cache)
    mx.eval(tr_a, rot_a, tor_a, tr_b, rot_b, tor_b)
    for a, b in [(tr_a, tr_b), (rot_a, rot_b), (tor_a, tor_b)]:
        assert float(np.max(np.abs(np.asarray(a) - np.asarray(b)))) < 1e-6


def test_rigid_ligand_score_model():
    """Rigid ligands (num_rot_bonds == 0) skip torsion cleanly and return empty (0,) tor_score."""
    rng = np.random.default_rng(2001)
    model = DiffDockScoreModel(
        ns=16,
        nv=4,
        num_conv_layers=3,
        num_prot_emb_layers=2,
        sh_lmax=2,
        sigma_embed_dim=16,
        distance_embed_dim=16,
        cross_distance_embed_dim=16,
        lm_embedding_dim=32,
        dropout=0.0,
    )
    _randomize_model_for_eval(model, seed=2002)

    g = _make_synthetic_score_graph(rng, n_lig=10, n_rec=18, n_rot=0, lm_dim=32)
    inputs = prepare_score_inputs(
        **g,
        t_tr=0.5,
        t_rot=0.5,
        t_tor=0.5,
        tr_sigma=1.4,
        so3_score_norm=1.1,
        torus_score_norm=0.9,
        bucket_pad=True,
    )
    tr_e, rot_e, tor_e = model(inputs)
    tr_c, rot_c, tor_c = model.compiled_forward(inputs)
    mx.eval(tr_e, rot_e, tor_e, tr_c, rot_c, tor_c)

    assert tr_e.shape == (1, 3)
    assert rot_e.shape == (1, 3)
    assert tor_e.shape == (0,)
    assert tor_c.shape == (0,)
    assert np.all(np.isfinite(np.asarray(tr_e)))
    assert np.all(np.isfinite(np.asarray(rot_e)))
    assert float(np.max(np.abs(np.asarray(tr_e) - np.asarray(tr_c)))) < 1e-5
    assert float(np.max(np.abs(np.asarray(rot_e) - np.asarray(rot_c)))) < 1e-5


# ---------------------------------------------------------------------------
# Phase 3 SO(3) Equivariance & Invariance Tests
# ---------------------------------------------------------------------------


def test_score_model_so3_equivariance():
    """Random SO(3) rotations rotate tr/rot scores equivariantly and keep tor_score invariant."""
    rng = np.random.default_rng(3001)
    model = DiffDockScoreModel(
        ns=16,
        nv=4,
        num_conv_layers=3,
        num_prot_emb_layers=2,
        sh_lmax=2,
        sigma_embed_dim=16,
        distance_embed_dim=16,
        cross_distance_embed_dim=16,
        lm_embedding_dim=32,
        dropout=0.0,
    )
    _randomize_model_for_eval(model, seed=3002)

    g = _make_synthetic_score_graph(rng, n_lig=12, n_rec=22, n_rot=4, lm_dim=32)
    rot_mat = _random_so3_matrix(rng)

    g_rot = {
        **g,
        "lig_pos": (g["lig_pos"] @ rot_mat.T).astype(np.float32),
        "rec_pos": (g["rec_pos"] @ rot_mat.T).astype(np.float32),
    }

    inp_orig = prepare_score_inputs(
        **g,
        t_tr=0.45,
        t_rot=0.45,
        t_tor=0.45,
        tr_sigma=1.2,
        so3_score_norm=1.3,
        torus_score_norm=0.8,
        bucket_pad=True,
    )
    inp_rot = prepare_score_inputs(
        **g_rot,
        t_tr=0.45,
        t_rot=0.45,
        t_tor=0.45,
        tr_sigma=1.2,
        so3_score_norm=1.3,
        torus_score_norm=0.8,
        bucket_pad=True,
    )

    tr_0, rot_0, tor_0 = model(inp_orig)
    tr_1, rot_1, tor_1 = model(inp_rot)
    mx.eval(tr_0, rot_0, tor_0, tr_1, rot_1, tor_1)

    tr_0_np, rot_0_np, tor_0_np = np.asarray(tr_0), np.asarray(rot_0), np.asarray(tor_0)
    tr_1_np, rot_1_np, tor_1_np = np.asarray(tr_1), np.asarray(rot_1), np.asarray(tor_1)

    tr_err = float(np.max(np.abs(tr_1_np - (tr_0_np @ rot_mat.T))))
    rot_err = float(np.max(np.abs(rot_1_np - (rot_0_np @ rot_mat.T))))
    tor_err = float(np.max(np.abs(tor_1_np - tor_0_np)))

    assert tr_err < 1e-4, f"tr_score SO(3) equivariance error {tr_err:.3e} >= 1e-4"
    assert rot_err < 1e-4, f"rot_score SO(3) equivariance error {rot_err:.3e} >= 1e-4"
    assert tor_err < 1e-4, f"tor_score SO(3) invariance error {tor_err:.3e} >= 1e-4"


def test_confidence_model_so3_invariance():
    """Random SO(3) rotations keep confidence logits invariant < 1e-4 (and empty la works)."""
    rng = np.random.default_rng(4001)
    model = DiffDockConfidenceModel(
        ns=12,
        nv=4,
        num_conv_layers=3,
        sh_lmax=2,
        sigma_embed_dim=16,
        distance_embed_dim=16,
        cross_distance_embed_dim=16,
        lm_embedding_type="esm",
        num_confidence_outputs=2,
        dropout=0.0,
        confidence_dropout=0.0,
    )
    _randomize_model_for_eval(model, seed=4002)

    g = _make_synthetic_confidence_graph(rng, n_lig=10, n_rec=14, atoms_per_res=4)
    rot_mat = _random_so3_matrix(rng)
    g_rot = {
        **g,
        "lig_pos": (g["lig_pos"] @ rot_mat.T).astype(np.float32),
        "rec_pos": (g["rec_pos"] @ rot_mat.T).astype(np.float32),
        "atom_pos": (g["atom_pos"] @ rot_mat.T).astype(np.float32),
    }

    inp_0 = prepare_confidence_inputs(**g, t_tr=0.0, bucket_pad=True)
    inp_1 = prepare_confidence_inputs(**g_rot, t_tr=0.0, bucket_pad=True)
    c0 = model(inp_0)
    c1 = model(inp_1)
    mx.eval(c0, c1)

    assert c0.shape == (1, 2)
    diff = float(np.max(np.abs(np.asarray(c0) - np.asarray(c1))))
    assert diff < 1e-4, f"Confidence SO(3) invariance error {diff:.3e} >= 1e-4"

    # Also verify empty la edges (ligand far from receptor atoms) runs cleanly without NaNs
    g_empty_la = _make_synthetic_confidence_graph(
        rng, n_lig=8, n_rec=10, atoms_per_res=3, empty_la=True
    )
    c_empty = model(prepare_confidence_inputs(**g_empty_la, t_tr=0.0, bucket_pad=True))
    mx.eval(c_empty)
    assert c_empty.shape == (1, 2)
    assert np.all(np.isfinite(np.asarray(c_empty)))


# ---------------------------------------------------------------------------
# Phase 3 mx.compile Parity & Cache Invalidation Tests
# ---------------------------------------------------------------------------


def test_compiled_forward_matches_eager():
    """Bucket-padded mx.compile forward matches eager < 1e-5 for both models (incl. reload)."""
    rng = np.random.default_rng(5001)

    # 1. Score model (both uncached and cached + post-load_weights cache invalidation)
    score_model = DiffDockScoreModel(
        ns=16,
        nv=4,
        num_conv_layers=3,
        num_prot_emb_layers=2,
        sh_lmax=2,
        sigma_embed_dim=16,
        distance_embed_dim=16,
        cross_distance_embed_dim=16,
        lm_embedding_dim=32,
        dropout=0.0,
    )
    _randomize_model_for_eval(score_model, seed=5002)

    g = _make_synthetic_score_graph(rng, n_lig=11, n_rec=20, n_rot=3, lm_dim=32)
    rec_cache = score_model.maybe_precompute_receptor(
        g["rec_x"], g["rec_pos"], g["rec_edge_index"], bucket_pad=True
    )
    for use_cache in (False, True):
        inp = prepare_score_inputs(
            **g,
            t_tr=0.5,
            t_rot=0.5,
            t_tor=0.5,
            tr_sigma=1.5,
            so3_score_norm=1.2,
            torus_score_norm=0.8,
            all_residues_kept=use_cache,
            rec_cache=rec_cache if use_cache else None,
            bucket_pad=True,
        )
        tr_e, rot_e, tor_e = score_model(inp)
        tr_c, rot_c, tor_c = score_model.compiled_forward(inp)
        mx.eval(tr_e, rot_e, tor_e, tr_c, rot_c, tor_c)
        for name, a, b in [("tr", tr_e, tr_c), ("rot", rot_e, rot_c), ("tor", tor_e, tor_c)]:
            diff = float(np.max(np.abs(np.asarray(a) - np.asarray(b))))
            assert diff < 1e-5, f"Score compiled mismatch ({name}, cache={use_cache}): {diff:.3e}"

    # Mutate weights via load_weights and ensure compiled_forward tracks new weights (not stale)
    _randomize_model_for_eval(score_model, seed=5099)
    inp_after = prepare_score_inputs(
        **g,
        t_tr=0.5,
        t_rot=0.5,
        t_tor=0.5,
        tr_sigma=1.5,
        so3_score_norm=1.2,
        torus_score_norm=0.8,
        bucket_pad=True,
    )
    tr_e2, rot_e2, tor_e2 = score_model(inp_after)
    tr_c2, rot_c2, tor_c2 = score_model.compiled_forward(inp_after)
    mx.eval(tr_e2, rot_e2, tor_e2, tr_c2, rot_c2, tor_c2)
    assert float(np.max(np.abs(np.asarray(tr_e2) - np.asarray(tr_c2)))) < 1e-5
    assert float(np.max(np.abs(np.asarray(rot_e2) - np.asarray(rot_c2)))) < 1e-5
    assert float(np.max(np.abs(np.asarray(tor_e2) - np.asarray(tor_c2)))) < 1e-5

    # 2. Confidence model (bucket-padded compiled vs eager + unpadded vs bucket-padded)
    conf_model = DiffDockConfidenceModel(
        ns=12,
        nv=4,
        num_conv_layers=3,
        sh_lmax=2,
        sigma_embed_dim=16,
        distance_embed_dim=16,
        cross_distance_embed_dim=16,
        lm_embedding_type="esm",
        num_confidence_outputs=2,
        dropout=0.0,
        confidence_dropout=0.0,
    )
    _randomize_model_for_eval(conf_model, seed=5003)

    gc = _make_synthetic_confidence_graph(rng, n_lig=10, n_rec=14, atoms_per_res=4)
    inp_c_unpad = prepare_confidence_inputs(**gc, t_tr=0.0, bucket_pad=False)
    inp_c_pad = prepare_confidence_inputs(**gc, t_tr=0.0, bucket_pad=True)

    c_unpad = conf_model(inp_c_unpad)
    c_eager = conf_model(inp_c_pad)
    c_comp = conf_model.compiled_forward(inp_c_pad)
    mx.eval(c_unpad, c_eager, c_comp)

    assert float(np.max(np.abs(np.asarray(c_unpad) - np.asarray(c_eager)))) < 1e-5
    assert float(np.max(np.abs(np.asarray(c_eager) - np.asarray(c_comp)))) < 1e-5


@pytest.mark.parametrize(
    "unsupported_flag",
    ["norm_by_sigma", "asyncronous_noise_schedule", "separate_noise_schedule"],
)
def test_score_model_unsupported_config_flags_raise(unsupported_flag: str):
    """DiffDockScoreModel.from_config rejects unsupported custom flags early."""
    params = dict(_FALLBACK_V11_SCORE_PARAMS)
    params[unsupported_flag] = True
    with pytest.raises(NotImplementedError, match=unsupported_flag):
        DiffDockScoreModel.from_config(params)


def test_compiled_cache_lru_cap():
    """Both models bound _compiled_cache to <= 16 entries with oldest-entry LRU eviction."""
    rng = np.random.default_rng(6001)
    score_model = DiffDockScoreModel(
        ns=8,
        nv=2,
        num_conv_layers=1,
        num_prot_emb_layers=1,
        sh_lmax=1,
        sigma_embed_dim=8,
        distance_embed_dim=8,
        cross_distance_embed_dim=8,
        lm_embedding_dim=8,
        dropout=0.0,
    )
    score_model.eval()
    for n_rec in range(8, 28):  # 20 distinct n_rec keys > maxsize 16
        g = _make_synthetic_score_graph(rng, n_lig=6, n_rec=n_rec, n_rot=0, lm_dim=8)
        inp = prepare_score_inputs(
            **g,
            t_tr=0.5,
            t_rot=0.5,
            t_tor=0.5,
            tr_sigma=1.5,
            so3_score_norm=1.0,
            torus_score_norm=1.0,
            bucket_pad=True,
        )
        out = score_model.compiled_forward(inp)
        mx.eval(*out)
    assert len(score_model._compiled_cache) == 16
    assert (6, 8, 0, False, False) not in score_model._compiled_cache
    assert (6, 27, 0, False, False) in score_model._compiled_cache

    conf_model = DiffDockConfidenceModel(
        ns=8,
        nv=2,
        num_conv_layers=1,
        sh_lmax=1,
        sigma_embed_dim=8,
        distance_embed_dim=8,
        cross_distance_embed_dim=8,
        lm_embedding_type="esm",
        num_confidence_outputs=2,
        dropout=0.0,
        confidence_dropout=0.0,
    )
    conf_model.eval()
    for n_rec in range(6, 24):  # 18 distinct (n_lig, n_rec, n_atom) keys > maxsize 16
        gc = _make_synthetic_confidence_graph(rng, n_lig=5, n_rec=n_rec, atoms_per_res=2)
        out_c = conf_model.compiled_forward(
            prepare_confidence_inputs(**gc, t_tr=0.0, bucket_pad=True)
        )
        mx.eval(out_c)
    assert len(conf_model._compiled_cache) == 16
    assert (5, 6, 12) not in conf_model._compiled_cache
    assert (5, 23, 46) in conf_model._compiled_cache


# ---------------------------------------------------------------------------
# Converted Weights, Local v1.1 Load/Manifest, Weights Resolution & CLI Tests
# ---------------------------------------------------------------------------


@pytest.mark.slow
def test_local_v11_models_load_strict_and_manifest():
    """Local v1.1 safetensors match manifest SHA-256, load strict=True in eval(), and run cleanly."""
    score_dir = CONVERTED_V11_DIR / "score_model"
    conf_dir = CONVERTED_V11_DIR / "confidence_model"
    if not (
        (score_dir / "model.safetensors").is_file()
        and (conf_dir / "model.safetensors").is_file()
        and PDB_6MOA.is_file()
        and LIG_6MOA.is_file()
    ):
        pytest.skip("Local v1.1 safetensors or tutorial 6moa inputs not present.")

    for model_dir, exp_tensors, exp_params in (
        (score_dir, 331, 30_225_026),
        (conf_dir, 427, 4_773_026),
    ):
        manifest = json.loads((model_dir / "manifest.json").read_text(encoding="utf-8"))
        assert manifest["num_tensors"] == exp_tensors
        assert manifest["num_params"] == exp_params
        assert manifest["sha256"] == sha256_file(model_dir / "model.safetensors")

    score_model, score_cfg, conf_model, conf_cfg = load_score_and_confidence_models(
        score_dir, conf_dir, strict=True
    )
    assert conf_model is not None and conf_cfg is not None
    assert not score_model.training
    assert not conf_model.training

    # Real 6moa receptor + zero-padded ESM-2 placeholder (fast <1s forward without loading ESM-2)
    rec = parse_receptor_pdb(PDB_6MOA, all_atoms=True, center=True)
    full_rec_x = np.concatenate(
        [
            rec.residue_features.astype(np.float32),
            np.zeros((rec.num_residues, 1280), dtype=np.float32),
        ],
        axis=1,
    )
    rec_graph = build_receptor_graph(
        rec,
        receptor_radius=score_cfg.receptor_radius,
        c_alpha_max_neighbors=score_cfg.c_alpha_max_neighbors,
        atom_radius=conf_cfg.atom_radius,
        atom_max_neighbors=conf_cfg.atom_max_neighbors,
        knn_only_graph=score_cfg.knn_only_graph,
    )

    # 1. Flexible 6moa ligand score model forward (eager + compiled)
    lig_flex = prepare_ligand_conformer(LIG_6MOA, remove_hs=score_cfg.remove_hs, seed=42)
    sg_flex = build_score_graph(
        ligand=lig_flex,
        receptor=rec,
        receptor_graph=rec_graph,
        lig_pos=lig_flex.pos,
        tr_sigma=1.5,
        lig_max_radius=score_cfg.max_radius,
        dynamic_max_cross=score_cfg.dynamic_max_cross,
        cross_max_distance=score_cfg.cross_max_distance,
        cross_cutoff_weight=score_cfg.cross_cutoff_weight,
        cross_cutoff_bias=score_cfg.cross_cutoff_bias,
        crop_beyond_cutoff=score_cfg.crop_beyond,
    )
    s_inp = prepare_score_inputs_from_graph(
        step_graph=sg_flex,
        ligand=lig_flex,
        t_tr=0.5,
        t_rot=0.5,
        t_tor=0.5,
        tr_sigma=1.5,
        rot_sigma=0.3,
        tor_sigma=0.3,
        so3_score_norm=1.2,
        torus_score_norm=0.8,
        full_rec_x=full_rec_x,
        bucket_pad=True,
    )
    tr_e, rot_e, tor_e = score_model(s_inp)
    tr_c, rot_c, tor_c = score_model.compiled_forward(s_inp)
    mx.eval(tr_e, rot_e, tor_e, tr_c, rot_c, tor_c)
    assert tr_e.shape == (1, 3) and rot_e.shape == (1, 3)
    assert tor_e.shape == (lig_flex.num_rot_bonds,) and lig_flex.num_rot_bonds == 3
    for a, b in ((tr_e, tr_c), (rot_e, rot_c), (tor_e, tor_c)):
        a_np, b_np = np.asarray(a), np.asarray(b)
        assert np.all(np.isfinite(a_np)) and np.all(np.isfinite(b_np))
        assert float(np.max(np.abs(a_np - b_np))) < 1e-4

    # 2. Rigid caffeine SMILES (0 rotatable bonds -> empty tor_score (0,)) eager + compiled
    lig_rigid = prepare_ligand_conformer(
        "CN1C=NC2=C1C(=O)N(C(=O)N2C)C", remove_hs=score_cfg.remove_hs, seed=42
    )
    assert lig_rigid.num_rot_bonds == 0
    sg_rigid = build_score_graph(
        ligand=lig_rigid,
        receptor=rec,
        receptor_graph=rec_graph,
        lig_pos=lig_rigid.pos,
        tr_sigma=1.5,
        lig_max_radius=score_cfg.max_radius,
        dynamic_max_cross=score_cfg.dynamic_max_cross,
        cross_max_distance=score_cfg.cross_max_distance,
        cross_cutoff_weight=score_cfg.cross_cutoff_weight,
        cross_cutoff_bias=score_cfg.cross_cutoff_bias,
        crop_beyond_cutoff=score_cfg.crop_beyond,
    )
    r_inp = prepare_score_inputs_from_graph(
        step_graph=sg_rigid,
        ligand=lig_rigid,
        t_tr=0.5,
        t_rot=0.5,
        t_tor=0.5,
        tr_sigma=1.5,
        rot_sigma=0.3,
        tor_sigma=0.3,
        so3_score_norm=1.2,
        torus_score_norm=0.8,
        full_rec_x=full_rec_x,
        bucket_pad=True,
    )
    r_tr_e, r_rot_e, r_tor_e = score_model(r_inp)
    r_tr_c, r_rot_c, r_tor_c = score_model.compiled_forward(r_inp)
    mx.eval(r_tr_e, r_rot_e, r_tor_e, r_tr_c, r_rot_c, r_tor_c)
    assert r_tr_e.shape == (1, 3) and r_rot_e.shape == (1, 3)
    assert r_tor_e.shape == (0,) and r_tor_c.shape == (0,)
    for a, b in ((r_tr_e, r_tr_c), (r_rot_e, r_rot_c)):
        a_np, b_np = np.asarray(a), np.asarray(b)
        assert np.all(np.isfinite(a_np)) and np.all(np.isfinite(b_np))
        assert float(np.max(np.abs(a_np - b_np))) < 1e-4

    # 3. All-atom confidence model forward on 6moa (eager + compiled)
    cg = build_confidence_graph(
        ligand=lig_flex,
        receptor=rec,
        receptor_graph=rec_graph,
        lig_pos=lig_flex.pos,
        lig_max_radius=conf_cfg.max_radius,
        dynamic_max_cross=conf_cfg.dynamic_max_cross,
        cross_max_distance=conf_cfg.cross_max_distance,
        cross_cutoff_weight=conf_cfg.cross_cutoff_weight,
        cross_cutoff_bias=conf_cfg.cross_cutoff_bias,
        tr_sigma=0.0,
        crop_beyond_cutoff=conf_cfg.crop_beyond,
    )
    c_inp = prepare_confidence_inputs_from_graph(
        conf_graph=cg,
        ligand=lig_flex,
        t_tr=0.0,
        full_rec_x=full_rec_x,
        bucket_pad=True,
    )
    logits_e = conf_model(c_inp)
    logits_c = conf_model.compiled_forward(c_inp)
    mx.eval(logits_e, logits_c)
    le_np, lc_np = np.asarray(logits_e), np.asarray(logits_c)
    assert le_np.shape == (1, 2) and lc_np.shape == (1, 2)
    assert np.all(np.isfinite(le_np)) and np.all(np.isfinite(lc_np))
    assert float(np.max(np.abs(le_np - lc_np))) < 1e-4


@pytest.mark.slow
def test_batched_score_and_confidence_match_single_pose():
    """Verify GPU pose batching (B>1) matches individual B=1 calls (< 1e-5) across all modes."""
    if not (PDB_6MOA.is_file() and LIG_6MOA.is_file()):
        pytest.skip("tutorial/data/6moa_* inputs not found")

    rec = parse_receptor_pdb(PDB_6MOA, all_atoms=True, center=True)
    lig_flex = prepare_ligand_conformer(LIG_6MOA, remove_hs=True, seed=42)
    lig_rigid = prepare_ligand_conformer("CN1C=NC2=C1C(=O)N(C(=O)N2C)C", remove_hs=True, seed=7)
    assert lig_flex.num_rot_bonds > 0
    assert lig_rigid.num_rot_bonds == 0

    rec_graph = build_receptor_graph(
        rec,
        receptor_radius=15.0,
        c_alpha_max_neighbors=24,
        atom_radius=5.0,
        atom_max_neighbors=8,
        knn_only_graph=True,
    )
    rng = np.random.default_rng(123)
    full_rec_x = np.concatenate(
        [
            rec.residue_features.astype(np.float32),
            rng.normal(scale=0.1, size=(rec.num_residues, 1280)).astype(np.float32),
        ],
        axis=1,
    )

    mx.random.seed(123)
    tiny_score = DiffDockScoreModel.from_config(
        {
            "all_atoms": False,
            "ns": 8,
            "nv": 2,
            "num_conv_layers": 2,
            "num_prot_emb_layers": 1,
            "sh_lmax": 2,
            "sigma_embed_dim": 16,
            "distance_embed_dim": 16,
            "cross_distance_embed_dim": 16,
            "lm_embedding_dim": 1280,
            "dropout": 0.0,
            "embed_also_ligand": True,
            "reduce_pseudoscalars": True,
            "crop_beyond": 20.0,
        }
    )
    tiny_score.eval()
    rec_cache = tiny_score.maybe_precompute_receptor(
        full_rec_x, rec.ca_coords, rec_graph.rec_edge_index, bucket_pad=True
    )

    def _build_score_graphs(lig, pose_list, tr_sigma: float):
        return [
            build_score_graph(
                ligand=lig,
                receptor=rec,
                receptor_graph=rec_graph,
                lig_pos=p,
                tr_sigma=tr_sigma,
                lig_max_radius=5.0,
                dynamic_max_cross=True,
                cross_max_distance=80.0,
                cross_cutoff_weight=3.0,
                cross_cutoff_bias=20.0,
                crop_beyond_cutoff=20.0,
            )
            for p in pose_list
        ]

    # 1. Flexible score model (B=4 uncropped + rec_cache): eager & compiled vs 4x B=1
    uncropped_shifts = [
        np.array([0.0, 0.0, 0.0], dtype=np.float32),
        np.array([1.5, -1.0, 0.5], dtype=np.float32),
        np.array([-1.2, 1.3, -0.8], dtype=np.float32),
        np.array([0.8, 0.6, 1.4], dtype=np.float32),
    ]
    poses_uncropped = [lig_flex.pos + s.reshape(1, 3) for s in uncropped_shifts]
    graphs_uncropped = _build_score_graphs(lig_flex, poses_uncropped, tr_sigma=5.0)
    assert all(g.all_residues_kept for g in graphs_uncropped)

    ref_tr, ref_rot, ref_tor = [], [], []
    for g in graphs_uncropped:
        inp_1 = prepare_score_inputs_from_graph(
            g,
            lig_flex,
            t_tr=0.5,
            t_rot=0.5,
            t_tor=0.5,
            tr_sigma=5.0,
            rot_sigma=0.6,
            tor_sigma=1.0,
            so3_score_norm=1.2,
            torus_score_norm=0.8,
            rec_cache=rec_cache,
            full_rec_x=full_rec_x,
            bucket_pad=True,
        )
        tr_1, rot_1, tor_1 = tiny_score(inp_1)
        mx.eval(tr_1, rot_1, tor_1)
        ref_tr.append(np.asarray(tr_1))
        ref_rot.append(np.asarray(rot_1))
        ref_tor.append(np.asarray(tor_1))
    ref_tr_np = np.concatenate(ref_tr, axis=0)
    ref_rot_np = np.concatenate(ref_rot, axis=0)
    ref_tor_np = np.concatenate(ref_tor, axis=0)

    batch_uncropped = prepare_score_inputs_batch(
        graphs_uncropped,
        lig_flex,
        t_tr=0.5,
        t_rot=0.5,
        t_tor=0.5,
        tr_sigma=5.0,
        rot_sigma=0.6,
        tor_sigma=1.0,
        so3_score_norm=1.2,
        torus_score_norm=0.8,
        rec_cache=rec_cache,
        full_rec_x=full_rec_x,
        bucket_pad=True,
    )
    assert batch_uncropped.num_graphs == 4
    assert batch_uncropped.rec_x.shape == (0, 0)
    for fn in (tiny_score, tiny_score.compiled_forward):
        b_tr, b_rot, b_tor = fn(batch_uncropped)
        mx.eval(b_tr, b_rot, b_tor)
        b_tr_np, b_rot_np, b_tor_np = np.asarray(b_tr), np.asarray(b_rot), np.asarray(b_tor)
        assert b_tr_np.shape == (4, 3)
        assert b_rot_np.shape == (4, 3)
        assert b_tor_np.shape == (4 * lig_flex.num_rot_bonds,)
        assert float(np.max(np.abs(b_tr_np - ref_tr_np))) < 1e-5
        assert float(np.max(np.abs(b_rot_np - ref_rot_np))) < 1e-5
        assert float(np.max(np.abs(b_tor_np - ref_tor_np))) < 1e-5

    # 2. Mixed cropped + uncropped batch (2 uncropped + 2 shifted +25 A -> no rec_cache)
    mixed_shifts = [
        np.array([0.0, 0.0, 0.0], dtype=np.float32),
        np.array([1.5, -1.0, 0.5], dtype=np.float32),
        np.array([25.0, 0.0, 0.0], dtype=np.float32),
        np.array([0.0, 25.0, 0.0], dtype=np.float32),
    ]
    poses_mixed = [lig_flex.pos + s.reshape(1, 3) for s in mixed_shifts]
    graphs_mixed = _build_score_graphs(lig_flex, poses_mixed, tr_sigma=2.0)
    assert sum(g.all_residues_kept for g in graphs_mixed) == 2

    mref_tr, mref_rot, mref_tor = [], [], []
    for g in graphs_mixed:
        inp_1 = prepare_score_inputs_from_graph(
            g,
            lig_flex,
            t_tr=0.3,
            t_rot=0.3,
            t_tor=0.3,
            tr_sigma=2.0,
            rot_sigma=0.4,
            tor_sigma=0.7,
            so3_score_norm=1.1,
            torus_score_norm=0.9,
            rec_cache=rec_cache,
            full_rec_x=full_rec_x,
            bucket_pad=True,
        )
        tr_1, rot_1, tor_1 = tiny_score(inp_1)
        mx.eval(tr_1, rot_1, tor_1)
        mref_tr.append(np.asarray(tr_1))
        mref_rot.append(np.asarray(rot_1))
        mref_tor.append(np.asarray(tor_1))
    mref_tr_np = np.concatenate(mref_tr, axis=0)
    mref_rot_np = np.concatenate(mref_rot, axis=0)
    mref_tor_np = np.concatenate(mref_tor, axis=0)

    batch_mixed = prepare_score_inputs_batch(
        graphs_mixed,
        lig_flex,
        t_tr=0.3,
        t_rot=0.3,
        t_tor=0.3,
        tr_sigma=2.0,
        rot_sigma=0.4,
        tor_sigma=0.7,
        so3_score_norm=1.1,
        torus_score_norm=0.9,
        rec_cache=rec_cache,
        full_rec_x=full_rec_x,
        bucket_pad=True,
    )
    assert batch_mixed.all_residues_kept is False
    for fn in (tiny_score, tiny_score.compiled_forward):
        mb_tr, mb_rot, mb_tor = fn(batch_mixed)
        mx.eval(mb_tr, mb_rot, mb_tor)
        assert float(np.max(np.abs(np.asarray(mb_tr) - mref_tr_np))) < 1e-5
        assert float(np.max(np.abs(np.asarray(mb_rot) - mref_rot_np))) < 1e-5
        assert float(np.max(np.abs(np.asarray(mb_tor) - mref_tor_np))) < 1e-5

    # 3. Rigid ligand (caffeine, K=0): B=3 batched vs 3x B=1
    rigid_poses = [lig_rigid.pos + s.reshape(1, 3) for s in uncropped_shifts[:3]]
    rigid_graphs = _build_score_graphs(lig_rigid, rigid_poses, tr_sigma=5.0)
    rref_tr, rref_rot = [], []
    for g in rigid_graphs:
        inp_1 = prepare_score_inputs_from_graph(
            g,
            lig_rigid,
            t_tr=0.5,
            t_rot=0.5,
            t_tor=0.5,
            tr_sigma=5.0,
            rot_sigma=0.6,
            tor_sigma=1.0,
            so3_score_norm=1.2,
            torus_score_norm=0.8,
            rec_cache=rec_cache,
            full_rec_x=full_rec_x,
            bucket_pad=True,
        )
        tr_1, rot_1, tor_1 = tiny_score(inp_1)
        mx.eval(tr_1, rot_1, tor_1)
        assert tor_1.shape == (0,)
        rref_tr.append(np.asarray(tr_1))
        rref_rot.append(np.asarray(rot_1))
    rref_tr_np = np.concatenate(rref_tr, axis=0)
    rref_rot_np = np.concatenate(rref_rot, axis=0)

    batch_rigid = prepare_score_inputs_batch(
        rigid_graphs,
        lig_rigid,
        t_tr=0.5,
        t_rot=0.5,
        t_tor=0.5,
        tr_sigma=5.0,
        rot_sigma=0.6,
        tor_sigma=1.0,
        so3_score_norm=1.2,
        torus_score_norm=0.8,
        rec_cache=rec_cache,
        full_rec_x=full_rec_x,
        bucket_pad=True,
    )
    for fn in (tiny_score, tiny_score.compiled_forward):
        rb_tr, rb_rot, rb_tor = fn(batch_rigid)
        mx.eval(rb_tr, rb_rot, rb_tor)
        assert rb_tor.shape == (0,)
        assert np.asarray(rb_tr).shape == (3, 3) and np.asarray(rb_rot).shape == (3, 3)
        assert float(np.max(np.abs(np.asarray(rb_tr) - rref_tr_np))) < 1e-5
        assert float(np.max(np.abs(np.asarray(rb_rot) - rref_rot_np))) < 1e-5

    # 4. All-atom confidence model (B=4): eager & compiled vs 4x B=1
    mx.random.seed(456)
    tiny_conf = DiffDockConfidenceModel.from_config(
        {
            "all_atoms": True,
            "ns": 8,
            "nv": 2,
            "num_conv_layers": 3,
            "sh_lmax": 1,
            "sigma_embed_dim": 16,
            "distance_embed_dim": 16,
            "cross_distance_embed_dim": 16,
            "esm_embeddings_path": "dummy.pt",
            "rmsd_classification_cutoff": [2.0],
            "dropout": 0.0,
            "confidence_dropout": 0.0,
        }
    )
    tiny_conf.eval()
    conf_graphs = [
        build_confidence_graph(
            ligand=lig_flex,
            receptor=rec,
            receptor_graph=rec_graph,
            lig_pos=p,
            lig_max_radius=5.0,
            dynamic_max_cross=True,
            cross_max_distance=80.0,
            cross_cutoff_weight=3.0,
            cross_cutoff_bias=20.0,
            tr_sigma=0.0,
            crop_beyond_cutoff=20.0,
        )
        for p in poses_uncropped
    ]
    cref = []
    for cg in conf_graphs:
        c_inp_1 = prepare_confidence_inputs_from_graph(
            cg, lig_flex, t_tr=0.0, full_rec_x=full_rec_x, bucket_pad=True
        )
        c_out_1 = tiny_conf(c_inp_1)
        mx.eval(c_out_1)
        cref.append(np.asarray(c_out_1))
    cref_np = np.concatenate(cref, axis=0)

    batch_conf = prepare_confidence_inputs_batch(
        conf_graphs, lig_flex, t_tr=0.0, full_rec_x=full_rec_x, bucket_pad=True
    )
    for fn in (tiny_conf, tiny_conf.compiled_forward):
        cb_out = fn(batch_conf)
        mx.eval(cb_out)
        cb_np = np.asarray(cb_out)
        assert cb_np.shape == (4, 2)
        assert float(np.max(np.abs(cb_np - cref_np))) < 1e-5

    # 5. Optional real v1.1 weights check if local models/ exist
    score_dir = CONVERTED_V11_DIR / "score_model"
    conf_dir = CONVERTED_V11_DIR / "confidence_model"
    if (score_dir / "model.safetensors").is_file() and (conf_dir / "model.safetensors").is_file():
        real_score, _, real_conf, _ = load_score_and_confidence_models(score_dir, conf_dir)
        zero_rec_x = np.concatenate(
            [
                rec.residue_features.astype(np.float32),
                np.zeros((rec.num_residues, 1280), dtype=np.float32),
            ],
            axis=1,
        )
        real_cache = real_score.maybe_precompute_receptor(
            zero_rec_x, rec.ca_coords, rec_graph.rec_edge_index, bucket_pad=True
        )
        g2 = graphs_uncropped[:2]
        r_single = []
        for g in g2:
            inp_s = prepare_score_inputs_from_graph(
                g,
                lig_flex,
                t_tr=0.5,
                t_rot=0.5,
                t_tor=0.5,
                tr_sigma=5.0,
                rot_sigma=0.6,
                tor_sigma=1.0,
                so3_score_norm=1.2,
                torus_score_norm=0.8,
                rec_cache=real_cache,
                full_rec_x=zero_rec_x,
                bucket_pad=True,
            )
            o_s = real_score.compiled_forward(inp_s)
            mx.eval(*o_s)
            r_single.append(tuple(np.asarray(x) for x in o_s))
        inp_b2 = prepare_score_inputs_batch(
            g2,
            lig_flex,
            t_tr=0.5,
            t_rot=0.5,
            t_tor=0.5,
            tr_sigma=5.0,
            rot_sigma=0.6,
            tor_sigma=1.0,
            so3_score_norm=1.2,
            torus_score_norm=0.8,
            rec_cache=real_cache,
            full_rec_x=zero_rec_x,
            bucket_pad=True,
        )
        b_tr, b_rot, b_tor = real_score.compiled_forward(inp_b2)
        mx.eval(b_tr, b_rot, b_tor)
        np.testing.assert_allclose(
            np.asarray(b_tr), np.concatenate([x[0] for x in r_single], axis=0), rtol=1e-4, atol=1e-4
        )
        np.testing.assert_allclose(
            np.asarray(b_rot), np.concatenate([x[1] for x in r_single], axis=0), rtol=1e-4, atol=1e-4
        )
        np.testing.assert_allclose(
            np.asarray(b_tor), np.concatenate([x[2] for x in r_single], axis=0), rtol=1e-4, atol=1e-4
        )

        cg2 = conf_graphs[:2]
        c_single = []
        for cg in cg2:
            ci = prepare_confidence_inputs_from_graph(
                cg, lig_flex, t_tr=0.0, full_rec_x=zero_rec_x, bucket_pad=True
            )
            co = real_conf.compiled_forward(ci)
            mx.eval(co)
            c_single.append(np.asarray(co))
        ci_b2 = prepare_confidence_inputs_batch(
            cg2, lig_flex, t_tr=0.0, full_rec_x=zero_rec_x, bucket_pad=True
        )
        co_b2 = real_conf.compiled_forward(ci_b2)
        mx.eval(co_b2)
        np.testing.assert_allclose(
            np.asarray(co_b2), np.concatenate(c_single, axis=0), rtol=1e-4, atol=1e-4
        )


def _touch_dummy_model_dir(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    (path / "model.safetensors").write_bytes(b"")
    (path / "model_parameters.yml").write_text("ns: 8\nnv: 2\n", encoding="utf-8")
    return path


def test_weights_resolution_and_offline_hf(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """Verify local bundle, explicit overrides, score-only mode, default HF repo, and HF_HUB_OFFLINE."""
    bundle = tmp_path / "bundle"
    s_bundle = _touch_dummy_model_dir(bundle / "score_model")
    c_bundle = _touch_dummy_model_dir(bundle / "confidence_model")
    s_explicit = _touch_dummy_model_dir(tmp_path / "explicit_score")
    c_explicit = _touch_dummy_model_dir(tmp_path / "explicit_conf")

    # 1. Local bundle directory
    assert resolve_model_dirs({"model_dir": str(bundle)}) == (s_bundle, c_bundle)

    # 2. Explicit score_model_dir / confidence_model_dir override model_dir
    assert resolve_model_dirs(
        {
            "model_dir": str(bundle),
            "score_model_dir": str(s_explicit),
            "confidence_model_dir": str(c_explicit),
        }
    ) == (s_explicit, c_explicit)

    # 3. require_confidence=False skips confidence lookup and HF Hub cleanly
    assert resolve_model_dirs({"model_dir": str(s_explicit)}, require_confidence=False) == (
        s_explicit,
        None,
    )

    # 4. Legacy ./workdir defaults fall through cleanly to DEFAULT_HF_REPO_ID and ./models
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("DIFFDOCK_MLX_HF_REPO", raising=False)
    monkeypatch.delenv("DIFFDOCK_MLX_HF_REVISION", raising=False)
    monkeypatch.delenv(DOWNLOAD_DIR_ENV_VAR, raising=False)
    monkeypatch.delenv("HF_HUB_OFFLINE", raising=False)

    captured: dict[str, Any] = {}

    def _fake_snapshot_download(**kwargs: Any) -> str:
        captured.update(kwargs)
        return str(bundle)

    monkeypatch.setitem(
        sys.modules,
        "huggingface_hub",
        SimpleNamespace(snapshot_download=_fake_snapshot_download),
    )
    resolved_default = resolve_model_dirs(
        {
            "model_dir": "./workdir/v1.1/score_model",
            "confidence_model_dir": "./workdir/v1.1/confidence_model",
        }
    )
    assert resolved_default == (s_bundle, c_bundle)
    assert DEFAULT_HF_REPO_ID == "Tlint101/DiffDock-MLX"
    assert captured["repo_id"] == "Tlint101/DiffDock-MLX"
    assert captured["revision"] == "main"
    assert captured["local_dir"] == "models"
    assert captured["local_files_only"] is False

    # 5. HF_HUB_OFFLINE=1 forwards local_files_only=True; default repo uses "models",
    #    while custom repo/revision isolate into scoped subdirectories.
    captured.clear()
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    resolved_offline_default = resolve_model_dirs({})
    assert resolved_offline_default == (s_bundle, c_bundle)
    assert captured["repo_id"] == DEFAULT_HF_REPO_ID
    assert captured["revision"] == DEFAULT_HF_REVISION
    assert captured["local_files_only"] is True
    assert captured["local_dir"] == str(DEFAULT_DOWNLOAD_DIR)

    captured.clear()
    resolved = resolve_model_dirs({"hf_repo_id": "org/diffdock-l-mlx", "hf_revision": "v1.1"})
    assert resolved == (s_bundle, c_bundle)
    assert captured["repo_id"] == "org/diffdock-l-mlx"
    assert captured["revision"] == "v1.1"
    assert captured["local_files_only"] is True
    assert captured["local_dir"] == str(
        DEFAULT_DOWNLOAD_DIR / "org__diffdock-l-mlx" / "rev__v1.1"
    )

    # 5b. Pre-populated default ./models in CWD is reused offline with zero HF calls
    _touch_dummy_model_dir(tmp_path / "models" / "score_model")
    _touch_dummy_model_dir(tmp_path / "models" / "confidence_model")

    def _forbid_snapshot(**kwargs: Any) -> str:
        raise AssertionError(f"snapshot_download must not be called, got {kwargs}")

    monkeypatch.setitem(
        sys.modules,
        "huggingface_hub",
        SimpleNamespace(snapshot_download=_forbid_snapshot),
    )
    assert resolve_model_dirs({}) == (
        DEFAULT_DOWNLOAD_DIR / "score_model",
        DEFAULT_DOWNLOAD_DIR / "confidence_model",
    )

    # 6. load_model_parameters rejects unsafe YAML tags
    unsafe_dir = tmp_path / "unsafe_yaml"
    unsafe_dir.mkdir()
    (unsafe_dir / "model_parameters.yml").write_text("ns: !!python/tuple [24]\n", encoding="utf-8")
    with pytest.raises(yaml.YAMLError):
        load_model_parameters(unsafe_dir)


def test_weights_download_dir_and_cli_precedence(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    """Verify --download_dir / DIFFDOCK_MLX_DOWNLOAD_DIR offline reuse, HF local_dir, and CLI precedence."""
    monkeypatch.delenv("DIFFDOCK_MLX_HF_REPO", raising=False)
    monkeypatch.delenv(DOWNLOAD_DIR_ENV_VAR, raising=False)

    # 1. Pre-populated download_dir (explicit cfg & env var with ~ expansion) reuses offline without HF call
    fake_home = tmp_path / "home"
    dl_bundle = fake_home / "dl_models"
    s_dl = _touch_dummy_model_dir(dl_bundle / "score_model")
    c_dl = _touch_dummy_model_dir(dl_bundle / "confidence_model")
    monkeypatch.setenv("HOME", str(fake_home))

    def _forbid_download(**kwargs: Any) -> str:
        raise AssertionError(f"snapshot_download must not be called, got {kwargs}")

    monkeypatch.setitem(
        sys.modules,
        "huggingface_hub",
        SimpleNamespace(snapshot_download=_forbid_download),
    )

    assert resolve_model_dirs(
        {
            "model_dir": "./workdir/v1.1/score_model",
            "confidence_model_dir": "./workdir/v1.1/confidence_model",
            "download_dir": "~/dl_models",
        }
    ) == (s_dl, c_dl)

    monkeypatch.setenv(DOWNLOAD_DIR_ENV_VAR, "~/dl_models")
    assert resolve_model_dirs({}) == (s_dl, c_dl)
    monkeypatch.delenv(DOWNLOAD_DIR_ENV_VAR, raising=False)

    score_only_dl = tmp_path / "score_only_dl"
    s_only = _touch_dummy_model_dir(score_only_dl / "score_model")
    assert resolve_model_dirs(
        {"download_dir": str(score_only_dl)}, require_confidence=False
    ) == (s_only, None)

    # 2. Empty download_dir forwards local_dir to snapshot_download (both full & require_confidence=False)
    calls: list[dict[str, Any]] = []

    def _populate_local_dir(**kwargs: Any) -> str:
        calls.append(dict(kwargs))
        target = Path(kwargs["local_dir"])
        _touch_dummy_model_dir(target / "score_model")
        if target.name != "fresh_score_only":
            _touch_dummy_model_dir(target / "confidence_model")
        return str(target)

    monkeypatch.setitem(
        sys.modules,
        "huggingface_hub",
        SimpleNamespace(snapshot_download=_populate_local_dir),
    )

    fresh_dl = tmp_path / "fresh_download"
    assert resolve_model_dirs({"download_dir": str(fresh_dl)}) == (
        fresh_dl / "score_model",
        fresh_dl / "confidence_model",
    )
    assert calls[-1]["local_dir"] == str(fresh_dl)

    # Custom hf_repo_id isolates under <download_dir>/<repo_slug> without shadowing/clobbering default
    custom_dl_target = fresh_dl / "org__diffdock-l-mlx"
    assert resolve_model_dirs(
        {"download_dir": str(fresh_dl), "hf_repo_id": "org/diffdock-l-mlx"}
    ) == (custom_dl_target / "score_model", custom_dl_target / "confidence_model")
    assert calls[-1]["local_dir"] == str(custom_dl_target)

    fresh_score_only = tmp_path / "fresh_score_only"
    assert resolve_model_dirs(
        {"download_dir": str(fresh_score_only)},
        require_confidence=False,
    ) == (fresh_score_only / "score_model", None)
    assert calls[-1]["local_dir"] == str(fresh_score_only)

    # 3. CLI parser --download_dir defaults to None and respects bundled < YAML < CLI precedence
    parser = build_arg_parser()
    assert parser.parse_args([]).download_dir is None
    assert parser.parse_args(["--download_dir", "/tmp/cli_models"]).download_dir == "/tmp/cli_models"

    cfg_yml = tmp_path / "config.yaml"
    cfg_yml.write_text("download_dir: /tmp/yaml_models\n", encoding="utf-8")
    assert load_inference_config().download_dir is None
    assert (
        load_inference_config(
            config_path=cfg_yml, cli_overrides={"download_dir": None}
        ).download_dir
        == "/tmp/yaml_models"
    )
    assert (
        load_inference_config(
            config_path=cfg_yml, cli_overrides={"download_dir": "/tmp/cli_models"}
        ).download_dir
        == "/tmp/cli_models"
    )

    # 4. resolve_download_dir & resolve_esm2_model_dir resolution rules
    assert resolve_download_dir({}) == DEFAULT_DOWNLOAD_DIR
    assert resolve_esm2_model_dir({}) == DEFAULT_DOWNLOAD_DIR / "esm2"
    assert resolve_esm2_model_dir({"download_dir": "~/dl_models"}) == dl_bundle / "esm2"

    monkeypatch.setenv(DOWNLOAD_DIR_ENV_VAR, "~/dl_models")
    assert resolve_download_dir({}) == dl_bundle
    assert resolve_esm2_model_dir({}) == dl_bundle / "esm2"
    monkeypatch.delenv(DOWNLOAD_DIR_ENV_VAR, raising=False)

    # Pre-populated <model_dir>/esm2 is reused; incomplete <model_dir>/esm2 or legacy path falls back
    bundle_with_esm = tmp_path / "bundle_with_esm"
    esm_sub = bundle_with_esm / "esm2"
    esm_sub.mkdir(parents=True)
    for fname in ("config.json", "vocab.txt", "model.safetensors"):
        (esm_sub / fname).write_bytes(b"{}")
    assert resolve_esm2_model_dir({"model_dir": str(bundle_with_esm)}) == esm_sub
    # Explicit download_dir takes priority over <model_dir>/esm2
    assert (
        resolve_esm2_model_dir(
            {"model_dir": str(bundle_with_esm), "download_dir": str(fresh_dl)}
        )
        == fresh_dl / "esm2"
    )
    bundle_no_esm = tmp_path / "bundle_no_esm"
    bundle_no_esm.mkdir()
    assert resolve_esm2_model_dir({"model_dir": str(bundle_no_esm)}) == DEFAULT_DOWNLOAD_DIR / "esm2"
    assert (
        resolve_esm2_model_dir({"model_dir": "./workdir/v1.1/score_model"})
        == DEFAULT_DOWNLOAD_DIR / "esm2"
    )


def test_convert_cli_missing_torch_hint(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
):
    """diffdock-mlx-convert exits non-zero with clear install hint when torch is unavailable."""
    ckpt = tmp_path / "dummy.pt"
    cfg = tmp_path / "model_parameters.yml"
    ckpt.write_bytes(b"")
    cfg.write_text("ns: 8\n", encoding="utf-8")
    out_dir = tmp_path / "out"

    # Subprocess check in real pure-MLX .venv (where torch is absent)
    if importlib.util.find_spec("torch") is None:
        proc = subprocess.run(
            [
                sys.executable,
                "-m",
                "diffdock_mlx.convert",
                "--ckpt",
                str(ckpt),
                "--config",
                str(cfg),
                "--out",
                str(out_dir),
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc.returncode == 1
        assert 'pip install "diffdock-mlx[convert]"' in proc.stderr

    # In-process check (runs in both .venv and .venv-convert)
    monkeypatch.setitem(sys.modules, "torch", None)
    with pytest.raises(SystemExit) as exc_info:
        convert_main(["--ckpt", str(ckpt), "--config", str(cfg), "--out", str(out_dir)])
    assert exc_info.value.code == 1
    assert 'pip install "diffdock-mlx[convert]"' in capsys.readouterr().err


class _FakeTorchTensor:
    """Minimal pure-NumPy stand-in for ``torch.Tensor`` used in zero-PyTorch convert tests."""

    def __init__(self, arr: np.ndarray) -> None:
        self._arr = np.asarray(arr, dtype=np.float32)

    def detach(self) -> _FakeTorchTensor:
        return self

    def cpu(self) -> _FakeTorchTensor:
        return self

    def float(self) -> _FakeTorchTensor:
        return self

    def numpy(self) -> np.ndarray:
        return self._arr


def _make_fake_torch_module(state_dict: dict[str, _FakeTorchTensor]) -> SimpleNamespace:
    def _fake_load(*_args: Any, **_kwargs: Any) -> dict[str, _FakeTorchTensor]:
        return state_dict

    return SimpleNamespace(Tensor=_FakeTorchTensor, load=_fake_load)


def _prepare_tiny_convert_inputs(
    tmp_path: Path,
) -> tuple[Path, Path, dict[str, _FakeTorchTensor], dict[str, np.ndarray]]:
    score_cfg = {
        "all_atoms": False,
        "ns": 8,
        "nv": 2,
        "num_conv_layers": 1,
        "num_prot_emb_layers": 1,
        "sh_lmax": 1,
        "sigma_embed_dim": 8,
        "distance_embed_dim": 8,
        "cross_distance_embed_dim": 8,
        "lm_embedding_dim": 8,
        "dropout": 0.0,
        "embed_also_ligand": True,
        "reduce_pseudoscalars": True,
    }
    tiny_score = DiffDockScoreModel.from_config(score_cfg)
    _randomize_model_for_eval(tiny_score, seed=7101)

    pt_state: dict[str, _FakeTorchTensor] = {}
    expected_mlx: dict[str, np.ndarray] = {}
    for mlx_key, arr in tree_flatten(tiny_score.parameters()):
        pt_key = mlx_key.replace(".layers.", ".")
        assert pt_key_to_mlx_key(pt_key) == mlx_key
        val = np.asarray(arr, dtype=np.float32).copy()
        pt_state[pt_key] = _FakeTorchTensor(val)
        expected_mlx[mlx_key] = val

    pt_file = tmp_path / "tiny_score.pt"
    pt_file.write_bytes(b"synthetic-pt")
    cfg_file = tmp_path / "model_parameters.yml"
    cfg_file.write_text(yaml.safe_dump(score_cfg), encoding="utf-8")
    return pt_file, cfg_file, pt_state, expected_mlx


def test_convert_single_checkpoint_atomic_failure_on_new_dir(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    """Failing verify_mlx=True leaves brand-new dst_dir absent and cleans staging dir."""
    pt_file, cfg_file, valid_state, _ = _prepare_tiny_convert_inputs(tmp_path)
    broken_state = dict(valid_state)
    drop_key = next(k for k in broken_state if not k.startswith("tr_final_layer."))
    del broken_state[drop_key]
    broken_state["unexpected_extra_weight"] = _FakeTorchTensor(np.zeros((2, 2), dtype=np.float32))

    fake_torch = _make_fake_torch_module(broken_state)
    monkeypatch.setattr("diffdock_mlx.convert._require_torch", lambda: fake_torch)

    dst_dir = tmp_path / "new_out"
    with pytest.raises(ValueError):
        convert_single_checkpoint(pt_file, cfg_file, dst_dir, verify_mlx=True)

    assert not dst_dir.exists()
    assert list(tmp_path.glob(".convert_tmp_*")) == []


def test_convert_single_checkpoint_atomic_failure_preserves_existing_dir(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    """Failing verify_mlx=True leaves pre-existing bundle files byte-for-byte intact."""
    pt_file, cfg_file, valid_state, _ = _prepare_tiny_convert_inputs(tmp_path)
    broken_state = dict(valid_state)
    drop_key = next(k for k in broken_state if not k.startswith("tr_final_layer."))
    del broken_state[drop_key]

    fake_torch = _make_fake_torch_module(broken_state)
    monkeypatch.setattr("diffdock_mlx.convert._require_torch", lambda: fake_torch)

    dst_dir = tmp_path / "existing_out"
    dst_dir.mkdir()
    sentinels = {
        "model.safetensors": b"sentinel-safetensors-payload",
        "model_parameters.yml": b"ns: 999\nsentinel: true\n",
        "manifest.json": b'{"sentinel": true}\n',
    }
    for name, payload in sentinels.items():
        (dst_dir / name).write_bytes(payload)

    with pytest.raises(ValueError):
        convert_single_checkpoint(pt_file, cfg_file, dst_dir, verify_mlx=True)

    for name, payload in sentinels.items():
        assert (dst_dir / name).read_bytes() == payload
    assert list(dst_dir.glob(".convert_tmp_*")) == []
    assert list(tmp_path.glob(".convert_tmp_*")) == []


def test_convert_single_checkpoint_atomic_success_and_not_a_directory(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    """Valid verify_mlx=True stages & moves all 3 files atomically; non-dir out_dir raises."""
    pt_file, cfg_file, valid_state, expected_mlx = _prepare_tiny_convert_inputs(tmp_path)
    fake_torch = _make_fake_torch_module(valid_state)
    monkeypatch.setattr("diffdock_mlx.convert._require_torch", lambda: fake_torch)

    # 1. Brand-new output directory (absolute path)
    dst_dir = tmp_path / "converted_out"
    st_path, meta = convert_single_checkpoint(pt_file, cfg_file, dst_dir, verify_mlx=True)

    assert st_path == dst_dir / "model.safetensors"
    assert st_path.is_file()
    assert (dst_dir / "model_parameters.yml").is_file()
    assert (dst_dir / "manifest.json").is_file()
    assert meta["role"] == "score"
    assert meta["model_class"] == "DiffDockScoreModel"
    assert meta["sha256"] == sha256_file(st_path)
    assert json.loads((dst_dir / "manifest.json").read_text(encoding="utf-8")) == meta
    assert list(tmp_path.glob(".convert_tmp_*")) == []
    assert list(dst_dir.glob(".convert_tmp_*")) == []

    reloaded, _ = load_single_model(dst_dir, DiffDockScoreModel, strict=True)
    for key, arr in tree_flatten(reloaded.parameters()):
        np.testing.assert_allclose(np.asarray(arr), expected_mlx[key], atol=1e-6)

    # 2. Relative out_dir preserves un-resolved Path shape and overwrites existing files cleanly
    monkeypatch.chdir(tmp_path)
    rel_dst = Path("rel_converted_out")
    rel_dst.mkdir()
    (rel_dst / "model.safetensors").write_bytes(b"old")
    (rel_dst / "model_parameters.yml").write_bytes(b"old: true\n")
    (rel_dst / "manifest.json").write_bytes(b"{}\n")

    rel_st_path, rel_meta = convert_single_checkpoint(pt_file, cfg_file, rel_dst, verify_mlx=True)
    assert rel_st_path == rel_dst / "model.safetensors"
    assert not rel_st_path.is_absolute()
    assert rel_meta["sha256"] == sha256_file(rel_st_path)
    assert list(rel_dst.glob(".convert_tmp_*")) == []
    assert list(tmp_path.glob(".convert_tmp_*")) == []

    # 3. Existing non-directory out_dir raises NotADirectoryError without touching the file
    file_out = tmp_path / "existing_regular_file"
    file_out.write_bytes(b"do-not-overwrite")
    with pytest.raises(NotADirectoryError):
        convert_single_checkpoint(pt_file, cfg_file, file_out, verify_mlx=True)
    assert file_out.read_bytes() == b"do-not-overwrite"
    assert list(tmp_path.glob(".convert_tmp_*")) == []


def _write_tiny_safetensors_model_dir(
    dst_dir: Path, params: dict[str, Any], model_cls: Any
) -> Path:
    """Create a minimal synthetic MLX model leaf dir via ``mx.save_safetensors`` + YAML."""
    dst_dir.mkdir(parents=True, exist_ok=True)
    model = model_cls.from_config(params)
    arrays = dict(tree_flatten(model.parameters()))
    mx.save_safetensors(str(dst_dir / "model.safetensors"), arrays)
    (dst_dir / "model_parameters.yml").write_text(
        yaml.safe_dump(params, sort_keys=True), encoding="utf-8"
    )
    return dst_dir


def _tiny_loader_model_configs() -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    blind_score_cfg: dict[str, Any] = {
        "all_atoms": False,
        "ns": 8,
        "nv": 2,
        "num_conv_layers": 1,
        "num_prot_emb_layers": 1,
        "sh_lmax": 1,
        "sigma_embed_dim": 8,
        "distance_embed_dim": 8,
        "cross_distance_embed_dim": 8,
        "lm_embedding_dim": 8,
        "dropout": 0.0,
        "embed_also_ligand": True,
        "reduce_pseudoscalars": True,
    }
    pocket_score_cfg: dict[str, Any] = {
        "all_atoms": True,
        "ns": 8,
        "nv": 2,
        "num_conv_layers": 1,
        "sh_lmax": 1,
        "sigma_embed_dim": 8,
        "distance_embed_dim": 8,
        "cross_distance_embed_dim": 8,
        "lm_embedding_dim": 8,
        "esm_embeddings_path": "dummy.pt",
        "use_old_atom_encoder": False,
        "dropout": 0.0,
    }
    conf_cfg: dict[str, Any] = {
        "all_atoms": True,
        "ns": 8,
        "nv": 2,
        "num_conv_layers": 1,
        "sh_lmax": 1,
        "sigma_embed_dim": 8,
        "distance_embed_dim": 8,
        "cross_distance_embed_dim": 8,
        "lm_embedding_dim": 8,
        "esm_embeddings_path": "dummy.pt",
        "rmsd_classification_cutoff": [2.0],
        "dropout": 0.0,
        "confidence_dropout": 0.0,
    }
    return blind_score_cfg, pocket_score_cfg, conf_cfg


def test_load_score_and_confidence_models_pocket_bundle_resolution(tmp_path: Path):
    """Explicit bundle paths resolve pocket-first (combined, pocket-only, and flat pocket)."""
    blind_cfg, pocket_cfg, conf_cfg = _tiny_loader_model_configs()
    pocket_conf_cfg = {**conf_cfg, "rmsd_classification_cutoff": [2.0, 5.0]}

    # 1. Combined bundle with blind score+conf and pocket score (no pocket conf initially)
    combined = tmp_path / "models"
    _write_tiny_safetensors_model_dir(combined / "score_model", blind_cfg, DiffDockScoreModel)
    _write_tiny_safetensors_model_dir(
        combined / "confidence_model", conf_cfg, DiffDockConfidenceModel
    )
    _write_tiny_safetensors_model_dir(
        combined / "pocket" / "score_model", pocket_cfg, DiffDockAllAtomScoreModel
    )

    sm, scfg, cm, ccfg = load_score_and_confidence_models(combined, docking_type="pocket")
    assert isinstance(sm, DiffDockAllAtomScoreModel)
    assert scfg.all_atoms is True
    assert cm is None and ccfg is None

    sm_cfg, scfg_cfg, cm_cfg, ccfg_cfg = load_score_and_confidence_models(
        combined, cfg={"type": "pocket"}
    )
    assert isinstance(sm_cfg, DiffDockAllAtomScoreModel)
    assert scfg_cfg.all_atoms is True
    assert cm_cfg is None and ccfg_cfg is None

    sm_kw, scfg_kw, cm_kw, ccfg_kw = load_score_and_confidence_models(
        score_dir=combined, cfg={"type": "pocket"}
    )
    assert isinstance(sm_kw, DiffDockAllAtomScoreModel)
    assert scfg_kw.all_atoms is True
    assert cm_kw is None and ccfg_kw is None

    # Adding pocket/confidence_model loads the pocket confidence checkpoint (not blind)
    _write_tiny_safetensors_model_dir(
        combined / "pocket" / "confidence_model", pocket_conf_cfg, DiffDockConfidenceModel
    )
    sm2, scfg2, cm2, ccfg2 = load_score_and_confidence_models(combined, docking_type="pocket")
    assert isinstance(sm2, DiffDockAllAtomScoreModel)
    assert scfg2.all_atoms is True
    assert isinstance(cm2, DiffDockConfidenceModel)
    assert ccfg2 is not None and ccfg2.rmsd_classification_cutoff == [2.0, 5.0]

    sm3, _, cm3, ccfg3 = load_score_and_confidence_models(
        combined, docking_type="pocket", load_confidence=False
    )
    assert isinstance(sm3, DiffDockAllAtomScoreModel)
    assert cm3 is None and ccfg3 is None

    # 2. Pocket-only bundle (only pocket/score_model, no root score_model) with docking_type=None
    pocket_only = tmp_path / "pocket_only_bundle"
    _write_tiny_safetensors_model_dir(
        pocket_only / "pocket" / "score_model", pocket_cfg, DiffDockAllAtomScoreModel
    )
    sm_po, scfg_po, cm_po, ccfg_po = load_score_and_confidence_models(pocket_only)
    assert isinstance(sm_po, DiffDockAllAtomScoreModel)
    assert scfg_po.all_atoms is True
    assert cm_po is None and ccfg_po is None

    _write_tiny_safetensors_model_dir(
        pocket_only / "pocket" / "confidence_model", pocket_conf_cfg, DiffDockConfidenceModel
    )
    sm_po2, _, cm_po2, ccfg_po2 = load_score_and_confidence_models(pocket_only)
    assert isinstance(sm_po2, DiffDockAllAtomScoreModel)
    assert isinstance(cm_po2, DiffDockConfidenceModel)
    assert ccfg_po2 is not None and ccfg_po2.rmsd_classification_cutoff == [2.0, 5.0]

    # 3. Flat pocket bundle (score_model with all_atoms=True, no confidence_model)
    flat_pocket = tmp_path / "flat_pocket_bundle"
    _write_tiny_safetensors_model_dir(
        flat_pocket / "score_model", pocket_cfg, DiffDockAllAtomScoreModel
    )
    sm_fp, scfg_fp, cm_fp, ccfg_fp = load_score_and_confidence_models(flat_pocket)
    assert isinstance(sm_fp, DiffDockAllAtomScoreModel)
    assert scfg_fp.all_atoms is True
    assert cm_fp is None and ccfg_fp is None


def test_load_score_and_confidence_models_blind_missing_confidence_and_leaf_compat(
    tmp_path: Path,
):
    """Blind bundles fail fast when confidence_model/ is missing; direct leaf dirs stay compatible."""
    blind_cfg, pocket_cfg, _ = _tiny_loader_model_configs()

    blind_bundle = tmp_path / "blind_no_conf"
    blind_leaf = _write_tiny_safetensors_model_dir(
        blind_bundle / "score_model", blind_cfg, DiffDockScoreModel
    )

    # Missing confidence_model/ with load_confidence=True must raise FileNotFoundError
    with pytest.raises(FileNotFoundError, match="confidence_model"):
        load_score_and_confidence_models(blind_bundle, load_confidence=True)
    with pytest.raises(FileNotFoundError, match="confidence_model"):
        load_score_and_confidence_models(blind_bundle, docking_type="blind", load_confidence=True)

    # Incomplete confidence_model/ directory also fails fast
    (blind_bundle / "confidence_model").mkdir()
    with pytest.raises(FileNotFoundError, match="confidence_model"):
        load_score_and_confidence_models(blind_bundle, load_confidence=True)

    # load_confidence=False succeeds cleanly with conf_model=None
    sm, scfg, cm, ccfg = load_score_and_confidence_models(blind_bundle, load_confidence=False)
    assert isinstance(sm, DiffDockScoreModel)
    assert scfg.all_atoms is False
    assert cm is None and ccfg is None

    # Non-existent explicit bundle raises FileNotFoundError
    missing = tmp_path / "does_not_exist"
    with pytest.raises(FileNotFoundError):
        load_score_and_confidence_models(missing)
    with pytest.raises(FileNotFoundError):
        load_score_and_confidence_models(missing, docking_type="pocket")

    # Single leaf score_dir without conf_dir still succeeds with conf_model=None
    sm_leaf, scfg_leaf, cm_leaf, ccfg_leaf = load_score_and_confidence_models(blind_leaf)
    assert isinstance(sm_leaf, DiffDockScoreModel)
    assert scfg_leaf.all_atoms is False
    assert cm_leaf is None and ccfg_leaf is None

    pocket_leaf = _write_tiny_safetensors_model_dir(
        tmp_path / "pocket_leaf", pocket_cfg, DiffDockAllAtomScoreModel
    )
    sm_pleaf, scfg_pleaf, cm_pleaf, ccfg_pleaf = load_score_and_confidence_models(pocket_leaf)
    assert isinstance(sm_pleaf, DiffDockAllAtomScoreModel)
    assert scfg_pleaf.all_atoms is True
    assert cm_pleaf is None and ccfg_pleaf is None


def test_load_score_and_confidence_models_docking_type_normalization(tmp_path: Path):
    """Blank docking_type normalizes to None (falling back to cfg); invalid values raise ValueError."""
    blind_cfg, pocket_cfg, _ = _tiny_loader_model_configs()

    bundle = tmp_path / "combined_norm"
    blind_leaf = _write_tiny_safetensors_model_dir(
        bundle / "score_model", blind_cfg, DiffDockScoreModel
    )
    _write_tiny_safetensors_model_dir(
        bundle / "pocket" / "score_model", pocket_cfg, DiffDockAllAtomScoreModel
    )

    # 1. Explicit leaf dir with blank docking_type="" / "   " normalizes to None and succeeds
    for blank in ("", "   "):
        sm, scfg, cm, ccfg = load_score_and_confidence_models(blind_leaf, docking_type=blank)
        assert isinstance(sm, DiffDockScoreModel)
        assert scfg.all_atoms is False
        assert cm is None and ccfg is None

    # 2. Config-driven pocket mode with blank docking_type falls back to cfg ("pocket")
    for blank in ("", "   "):
        sm, scfg, cm, ccfg = load_score_and_confidence_models(
            cfg={"type": "pocket", "model_dir": str(bundle)},
            docking_type=blank,
        )
        assert isinstance(sm, DiffDockAllAtomScoreModel)
        assert scfg.all_atoms is True
        assert cm is None and ccfg is None

    # 3. Explicit bundle + cfg={"type": "pocket"} with blank docking_type falls back to cfg
    sm_eb, scfg_eb, cm_eb, ccfg_eb = load_score_and_confidence_models(
        bundle, cfg={"type": "pocket"}, docking_type=""
    )
    assert isinstance(sm_eb, DiffDockAllAtomScoreModel)
    assert scfg_eb.all_atoms is True
    assert cm_eb is None and ccfg_eb is None

    # 4. Whitespace/mixed-case docking_type is normalized cleanly
    sm_pad, scfg_pad, _, _ = load_score_and_confidence_models(bundle, docking_type="  PoCkEt  ")
    assert isinstance(sm_pad, DiffDockAllAtomScoreModel)
    assert scfg_pad.all_atoms is True

    # 5. Invalid non-empty docking_type raises ValueError across both explicit & config-driven paths
    with pytest.raises(ValueError, match="Unsupported docking type"):
        load_score_and_confidence_models(blind_leaf, docking_type="invalid")
    with pytest.raises(ValueError, match="Unsupported docking type"):
        load_score_and_confidence_models(
            cfg={"type": "pocket", "model_dir": str(bundle)}, docking_type="invalid"
        )


def test_weights_load_score_and_confidence_docking_type_override(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    """docking_type override applies before resolve_model_dirs for cfg=None, InferenceConfig, dict, and namespace."""
    blind_cfg, pocket_cfg, conf_cfg = _tiny_loader_model_configs()
    pocket_conf_cfg = {**conf_cfg, "rmsd_classification_cutoff": [2.0, 5.0]}

    dl_dir = tmp_path / "combined_dl"
    blind_leaf = _write_tiny_safetensors_model_dir(
        dl_dir / "score_model", blind_cfg, DiffDockScoreModel
    )
    _write_tiny_safetensors_model_dir(
        dl_dir / "confidence_model", conf_cfg, DiffDockConfidenceModel
    )
    _write_tiny_safetensors_model_dir(
        dl_dir / "pocket" / "score_model", pocket_cfg, DiffDockAllAtomScoreModel
    )
    _write_tiny_safetensors_model_dir(
        dl_dir / "pocket" / "confidence_model", pocket_conf_cfg, DiffDockConfidenceModel
    )

    monkeypatch.setenv(DOWNLOAD_DIR_ENV_VAR, str(dl_dir))
    monkeypatch.delenv(HF_REPO_ENV_VAR, raising=False)
    monkeypatch.delenv(HF_REVISION_ENV_VAR, raising=False)

    # 1. cfg=None with docking_type="pocket" resolves pocket weights instead of blind
    sm0, scfg0, cm0, ccfg0 = load_score_and_confidence_models(docking_type="pocket")
    assert isinstance(sm0, DiffDockAllAtomScoreModel)
    assert scfg0.all_atoms is True
    assert isinstance(cm0, DiffDockConfidenceModel)
    assert ccfg0 is not None and ccfg0.rmsd_classification_cutoff == [2.0, 5.0]

    # 2. Blind InferenceConfig + docking_type="pocket" resolves pocket weights without mutating cfg
    blind_icfg = InferenceConfig(type="blind", download_dir=str(dl_dir))
    sm1, scfg1, cm1, ccfg1 = load_score_and_confidence_models(
        blind_icfg, docking_type="pocket"
    )
    assert blind_icfg.type == "blind"
    assert isinstance(sm1, DiffDockAllAtomScoreModel)
    assert scfg1.all_atoms is True
    assert isinstance(cm1, DiffDockConfidenceModel)
    assert ccfg1 is not None and ccfg1.rmsd_classification_cutoff == [2.0, 5.0]

    # 3. Blind InferenceConfig pointing to combined model_dir + docking_type="pocket"
    blind_bundle_icfg = InferenceConfig(type="blind", model_dir=str(dl_dir))
    sm2, scfg2, cm2, ccfg2 = load_score_and_confidence_models(
        cfg=blind_bundle_icfg, docking_type="pocket"
    )
    assert blind_bundle_icfg.type == "blind"
    assert isinstance(sm2, DiffDockAllAtomScoreModel)
    assert scfg2.all_atoms is True
    assert isinstance(cm2, DiffDockConfidenceModel)
    assert ccfg2 is not None and ccfg2.rmsd_classification_cutoff == [2.0, 5.0]

    # 4. Mapping and SimpleNamespace configs + docking_type="pocket" (non-mutating)
    cfg_dict = {"type": "blind", "download_dir": str(dl_dir)}
    sm3, scfg3, _, _ = load_score_and_confidence_models(cfg_dict, docking_type="pocket")
    assert cfg_dict["type"] == "blind"
    assert isinstance(sm3, DiffDockAllAtomScoreModel) and scfg3.all_atoms is True

    cfg_ns = SimpleNamespace(type="blind", download_dir=str(dl_dir))
    sm4, scfg4, _, _ = load_score_and_confidence_models(cfg_ns, docking_type="pocket")
    assert cfg_ns.type == "blind"
    assert isinstance(sm4, DiffDockAllAtomScoreModel) and scfg4.all_atoms is True

    # 5. Reverse override: Pocket InferenceConfig + docking_type="blind" resolves blind weights
    pocket_icfg = InferenceConfig(type="pocket", model_dir=str(dl_dir))
    sm5, scfg5, cm5, ccfg5 = load_score_and_confidence_models(
        pocket_icfg, docking_type="blind"
    )
    assert pocket_icfg.type == "pocket"
    assert isinstance(sm5, DiffDockScoreModel)
    assert scfg5.all_atoms is False
    assert isinstance(cm5, DiffDockConfidenceModel)
    assert ccfg5 is not None and ccfg5.rmsd_classification_cutoff == [2.0]

    # 6. Score-only pocket download_dir with cfg=None, docking_type="pocket" -> conf_model=None
    score_only_dl = tmp_path / "score_only_pocket_dl"
    _write_tiny_safetensors_model_dir(
        score_only_dl / "score_model", blind_cfg, DiffDockScoreModel
    )
    _write_tiny_safetensors_model_dir(
        score_only_dl / "pocket" / "score_model", pocket_cfg, DiffDockAllAtomScoreModel
    )
    monkeypatch.setenv(DOWNLOAD_DIR_ENV_VAR, str(score_only_dl))
    sm6, scfg6, cm6, ccfg6 = load_score_and_confidence_models(docking_type="pocket")
    assert isinstance(sm6, DiffDockAllAtomScoreModel)
    assert scfg6.all_atoms is True
    assert cm6 is None and ccfg6 is None

    # 7. Explicit mismatched score_model_dir still fails validation under docking_type="pocket"
    with pytest.raises(ValueError, match="Docking type 'pocket' requires"):
        load_score_and_confidence_models(
            cfg={"type": "blind", "score_model_dir": str(blind_leaf)},
            docking_type="pocket",
            load_confidence=False,
        )


def test_weights_hf_repo_and_revision_cache_isolation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    """Custom hf_repo_id and non-default hf_revision isolate under scoped subdirs for blind & pocket."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv(DOWNLOAD_DIR_ENV_VAR, raising=False)
    monkeypatch.delenv(HF_REPO_ENV_VAR, raising=False)
    monkeypatch.delenv(HF_REVISION_ENV_VAR, raising=False)
    monkeypatch.delenv("HF_HUB_OFFLINE", raising=False)

    # Pre-populate default ./models/ with both blind and pocket weights + sentinel markers.
    def_blind_s = _touch_dummy_model_dir(tmp_path / "models" / "score_model")
    def_blind_c = _touch_dummy_model_dir(tmp_path / "models" / "confidence_model")
    (def_blind_s / "model.safetensors").write_bytes(b"default-blind-score")
    (def_blind_c / "model.safetensors").write_bytes(b"default-blind-conf")

    def_pocket_s = _touch_dummy_model_dir(tmp_path / "models" / "pocket" / "score_model")
    def_pocket_c = _touch_dummy_model_dir(tmp_path / "models" / "pocket" / "confidence_model")
    (def_pocket_s / "model.safetensors").write_bytes(b"default-pocket-score")
    (def_pocket_c / "model.safetensors").write_bytes(b"default-pocket-conf")

    def _forbid_snapshot(**kwargs: Any) -> str:
        raise AssertionError(f"snapshot_download must not be called, got {kwargs}")

    # 1. Default repo + default revision (implicit or explicit with whitespace) reuse ./models offline
    monkeypatch.setitem(
        sys.modules,
        "huggingface_hub",
        SimpleNamespace(snapshot_download=_forbid_snapshot),
    )
    assert resolve_model_dirs({}) == (
        DEFAULT_DOWNLOAD_DIR / "score_model",
        DEFAULT_DOWNLOAD_DIR / "confidence_model",
    )
    assert resolve_model_dirs(
        {
            "hf_repo_id": f"  {DEFAULT_HF_REPO_ID}  ",
            "hf_revision": f"  {DEFAULT_HF_REVISION}  ",
        }
    ) == (
        DEFAULT_DOWNLOAD_DIR / "score_model",
        DEFAULT_DOWNLOAD_DIR / "confidence_model",
    )
    assert resolve_model_dirs({"type": "pocket"}) == (
        DEFAULT_DOWNLOAD_DIR / "pocket" / "score_model",
        DEFAULT_DOWNLOAD_DIR / "pocket" / "confidence_model",
    )
    assert resolve_model_dirs(
        {
            "type": "pocket",
            "hf_repo_id": DEFAULT_HF_REPO_ID,
            "hf_revision": DEFAULT_HF_REVISION,
        }
    ) == (
        DEFAULT_DOWNLOAD_DIR / "pocket" / "score_model",
        DEFAULT_DOWNLOAD_DIR / "pocket" / "confidence_model",
    )

    # Fake snapshot downloader populating scoped local_dir according to repo/allow_patterns
    calls: list[dict[str, Any]] = []

    def _fake_snapshot_download(**kwargs: Any) -> str:
        calls.append(dict(kwargs))
        dst = Path(str(kwargs["local_dir"]))
        repo_id = str(kwargs["repo_id"])
        rev = str(kwargs["revision"])
        allow = kwargs.get("allow_patterns") or []
        marker = f"{repo_id}@{rev}".encode()

        if repo_id == DEFAULT_HF_REPO_ID and allow == ["pocket/**"]:
            s_dir = _touch_dummy_model_dir(dst / "pocket" / "score_model")
            c_dir = _touch_dummy_model_dir(dst / "pocket" / "confidence_model")
            (s_dir / "model.safetensors").write_bytes(b"pocket-score:" + marker)
            (c_dir / "model.safetensors").write_bytes(b"pocket-conf:" + marker)
        elif repo_id == "custom-org/nested-rl":
            s_dir = _touch_dummy_model_dir(dst / "pocket" / "score_model")
            (s_dir / "model.safetensors").write_bytes(b"nested-pocket:" + marker)
        elif repo_id == "custom-org/flat-rl":
            s_dir = _touch_dummy_model_dir(dst / "score_model")
            (s_dir / "model.safetensors").write_bytes(b"flat-pocket:" + marker)
        else:
            s_dir = _touch_dummy_model_dir(dst / "score_model")
            c_dir = _touch_dummy_model_dir(dst / "confidence_model")
            (s_dir / "model.safetensors").write_bytes(b"blind-score:" + marker)
            (c_dir / "model.safetensors").write_bytes(b"blind-conf:" + marker)
        return str(dst)

    monkeypatch.setitem(
        sys.modules,
        "huggingface_hub",
        SimpleNamespace(snapshot_download=_fake_snapshot_download),
    )

    # 2. Blind: custom hf_repo_id isolates under models/<repo_slug> (not shadowed by models/)
    s_cb, c_cb = resolve_model_dirs({"hf_repo_id": "org/custom-blind"})
    assert s_cb == DEFAULT_DOWNLOAD_DIR / "org__custom-blind" / "score_model"
    assert c_cb == DEFAULT_DOWNLOAD_DIR / "org__custom-blind" / "confidence_model"
    assert len(calls) == 1
    assert calls[-1]["local_dir"] == "models/org__custom-blind"
    assert calls[-1]["revision"] == DEFAULT_HF_REVISION
    # Second call reuses isolated dir offline with zero network calls
    assert resolve_model_dirs({"hf_repo_id": "org/custom-blind"}) == (s_cb, c_cb)
    assert len(calls) == 1

    # 3. Blind: default repo + non-default revision isolates under models/rev__<rev_slug>
    s_br, c_br = resolve_model_dirs({"hf_revision": "v1.1"})
    assert s_br == DEFAULT_DOWNLOAD_DIR / "rev__v1.1" / "score_model"
    assert c_br == DEFAULT_DOWNLOAD_DIR / "rev__v1.1" / "confidence_model"
    assert len(calls) == 2
    assert calls[-1]["repo_id"] == DEFAULT_HF_REPO_ID
    assert calls[-1]["revision"] == "v1.1"
    assert calls[-1]["local_dir"] == "models/rev__v1.1"
    assert resolve_model_dirs({"hf_revision": "v1.1"}) == (s_br, c_br)
    assert len(calls) == 2

    # 4. Blind: custom repo + non-default revision (with slashes) isolates under <repo_slug>/rev__<rev_slug>
    s_cbr, c_cbr = resolve_model_dirs(
        {"hf_repo_id": "org/custom-blind", "hf_revision": "refs/pr/42"}
    )
    assert s_cbr == DEFAULT_DOWNLOAD_DIR / "org__custom-blind" / "rev__refs__pr__42" / "score_model"
    assert (
        c_cbr
        == DEFAULT_DOWNLOAD_DIR / "org__custom-blind" / "rev__refs__pr__42" / "confidence_model"
    )
    assert len(calls) == 3
    assert calls[-1]["local_dir"] == "models/org__custom-blind/rev__refs__pr__42"
    assert resolve_model_dirs(
        {"hf_repo_id": "org/custom-blind", "hf_revision": "refs/pr/42"}
    ) == (s_cbr, c_cbr)
    assert len(calls) == 3

    # 5. Pocket: default repo + non-default revision isolates under models/rev__v1.1/pocket
    #    (even though blind models/rev__v1.1/score_model AND default models/pocket/ BOTH exist!)
    s_pr, c_pr = resolve_model_dirs({"type": "pocket", "hf_revision": "v1.1"})
    assert s_pr == DEFAULT_DOWNLOAD_DIR / "rev__v1.1" / "pocket" / "score_model"
    assert c_pr == DEFAULT_DOWNLOAD_DIR / "rev__v1.1" / "pocket" / "confidence_model"
    assert len(calls) == 4
    assert calls[-1]["repo_id"] == DEFAULT_HF_REPO_ID
    assert calls[-1]["revision"] == "v1.1"
    assert calls[-1]["allow_patterns"] == ["pocket/**"]
    assert calls[-1]["local_dir"] == "models/rev__v1.1"
    assert resolve_model_dirs({"type": "pocket", "hf_revision": "v1.1"}) == (s_pr, c_pr)
    assert len(calls) == 4

    # 6. Pocket: custom repo + default revision stays under models/pocket/<repo_slug>
    s_pf, c_pf = resolve_model_dirs({"type": "pocket", "hf_repo_id": "custom-org/flat-rl"})
    assert s_pf == DEFAULT_DOWNLOAD_DIR / "pocket" / "custom-org__flat-rl" / "score_model"
    assert c_pf is None
    assert len(calls) == 5
    assert calls[-1]["local_dir"] == "models/pocket/custom-org__flat-rl"
    assert resolve_model_dirs({"type": "pocket", "hf_repo_id": "custom-org/flat-rl"}) == (
        s_pf,
        None,
    )
    assert len(calls) == 5

    # 7. Pocket: custom repo + non-default revision isolates under models/pocket/<repo_slug>/rev__<rev>
    #    (not shadowed by models/pocket/ or models/pocket/<repo_slug>/)
    s_pfr, c_pfr = resolve_model_dirs(
        {"type": "pocket", "hf_repo_id": "custom-org/flat-rl", "hf_revision": "v2.0"}
    )
    assert (
        s_pfr
        == DEFAULT_DOWNLOAD_DIR / "pocket" / "custom-org__flat-rl" / "rev__v2.0" / "score_model"
    )
    assert c_pfr is None
    assert len(calls) == 6
    assert calls[-1]["local_dir"] == "models/pocket/custom-org__flat-rl/rev__v2.0"
    assert resolve_model_dirs(
        {"type": "pocket", "hf_repo_id": "custom-org/flat-rl", "hf_revision": "v2.0"}
    ) == (s_pfr, None)
    assert len(calls) == 6

    s_pnr, c_pnr = resolve_model_dirs(
        {"type": "pocket", "hf_repo_id": "custom-org/nested-rl", "hf_revision": "v2.0"}
    )
    assert (
        s_pnr
        == DEFAULT_DOWNLOAD_DIR
        / "pocket"
        / "custom-org__nested-rl"
        / "rev__v2.0"
        / "pocket"
        / "score_model"
    )
    assert c_pnr is None
    assert len(calls) == 7

    # 8. Pocket explicit score_model_dir without confidence_model_dir does not shadow non-default rev
    explicit_p_score = _touch_dummy_model_dir(tmp_path / "explicit_pocket_score")
    assert resolve_model_dirs(
        {"type": "pocket", "score_model_dir": str(explicit_p_score), "hf_revision": "v9.9"},
        require_confidence=True,
    ) == (explicit_p_score, None)
    assert resolve_model_dirs(
        {"type": "pocket", "score_model_dir": str(explicit_p_score), "hf_revision": "v1.1"},
        require_confidence=True,
    ) == (explicit_p_score, DEFAULT_DOWNLOAD_DIR / "rev__v1.1" / "pocket" / "confidence_model")
    assert len(calls) == 7

    # 9. Environment variables DIFFDOCK_MLX_HF_REPO / DIFFDOCK_MLX_HF_REVISION also isolate
    monkeypatch.setenv(HF_REPO_ENV_VAR, "env-org/env-blind")
    monkeypatch.setenv(HF_REVISION_ENV_VAR, "env-rev")
    s_env, c_env = resolve_model_dirs({})
    assert s_env == DEFAULT_DOWNLOAD_DIR / "env-org__env-blind" / "rev__env-rev" / "score_model"
    assert (
        c_env == DEFAULT_DOWNLOAD_DIR / "env-org__env-blind" / "rev__env-rev" / "confidence_model"
    )
    assert len(calls) == 8
    monkeypatch.delenv(HF_REPO_ENV_VAR, raising=False)
    monkeypatch.delenv(HF_REVISION_ENV_VAR, raising=False)

    # 10. Default ./models/ blind & pocket sentinels were NEVER clobbered
    assert (def_blind_s / "model.safetensors").read_bytes() == b"default-blind-score"
    assert (def_blind_c / "model.safetensors").read_bytes() == b"default-blind-conf"
    assert (def_pocket_s / "model.safetensors").read_bytes() == b"default-pocket-score"
    assert (def_pocket_c / "model.safetensors").read_bytes() == b"default-pocket-conf"

    # 11. Whitespace-only or invalid repo_id / revision raises ValueError
    with pytest.raises(ValueError, match="repo ID"):
        resolve_model_dirs({"hf_repo_id": "   "})
    with pytest.raises(ValueError, match="revision"):
        resolve_model_dirs({"hf_revision": "   "})
    with pytest.raises(ValueError, match="Invalid Hugging Face repo ID"):
        resolve_model_dirs({"hf_revision": "..."})


def test_convert_cli_incompatible_flags_and_help_text(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
):
    """convert.py rejects mutually exclusive --workdir/--ckpt flags via parser.error and documents yaml.full_load."""
    parser = build_convert_arg_parser()

    # 1. --role defaults internally to None so --workdir --role auto can be detected & rejected
    parsed_workdir = parser.parse_args(["--workdir", "w", "--out", "o"])
    assert parsed_workdir.role is None
    parsed_ckpt = parser.parse_args(["--ckpt", "m.pt", "--out", "o"])
    assert parsed_ckpt.role is None

    # 2. Help text documents yaml.full_load fallback (conversion-only, never runtime) & --role default
    help_text = " ".join(parser.format_help().split())
    assert "yaml.full_load" in help_text
    assert "weights_only=False" in help_text
    assert "never used at runtime" in help_text
    assert "(default: auto)" in help_text

    # 2b. Importing diffdock_mlx.nn.weights and diffdock_mlx.convert loads zero mlx.core / torch
    code = (
        "import sys, diffdock_mlx.nn.weights, diffdock_mlx.convert; "
        "bad = [m for m in ('mlx', 'mlx.core', 'torch') if m in sys.modules]; "
        "assert not bad, f'Eager imports detected: {bad}'"
    )
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)
    assert proc.returncode == 0, proc.stderr

    # 3. Missing or conflicting mode flags raise SystemExit(2)
    for bad_argv, expected_substr in [
        (["--out", "o"], "--workdir"),
        (["--workdir", "w", "--ckpt", "m.pt", "--out", "o"], "not both"),
        # Incompatible --workdir combinations (including explicit --role auto!)
        (["--workdir", "w", "--out", "o", "--config", "c.yml"], "--config"),
        (["--workdir", "w", "--out", "o", "--role", "score"], "--role"),
        (["--workdir", "w", "--out", "o", "--role", "auto"], "--role"),
        (["--workdir", "w", "--out", "o", "--config", "c.yml", "--role", "confidence"], "--config and --role"),
        # Incompatible --ckpt combinations
        (["--ckpt", "m.pt", "--out", "o", "--score-ckpt", "s.pt"], "--score-ckpt"),
        (["--ckpt", "m.pt", "--out", "o", "--confidence-ckpt", "c.pt"], "--confidence-ckpt"),
        (
            ["--ckpt", "m.pt", "--out", "o", "--score-ckpt", "s.pt", "--confidence-ckpt", "c.pt"],
            "--score-ckpt and --confidence-ckpt",
        ),
    ]:
        with pytest.raises(SystemExit) as exc_info:
            convert_main(bad_argv)
        assert exc_info.value.code == 2
        err = capsys.readouterr().err
        assert expected_substr in err

    # 4. Valid --ckpt mode defaults omitted --role to "auto" and forwards explicit --role
    seen_single: list[dict[str, Any]] = []

    def _stub_convert_single(
        pt_path: Path,
        params_yml: Path,
        out_dir: Path,
        *,
        role: str = "auto",
        use_ema: bool = True,
        allow_unsafe_pickle: bool = False,
        verify_mlx: bool = True,
    ) -> tuple[Path, dict[str, Any]]:
        seen_single.append(
            {
                "pt_path": pt_path,
                "params_yml": params_yml,
                "out_dir": out_dir,
                "role": role,
                "use_ema": use_ema,
                "allow_unsafe_pickle": allow_unsafe_pickle,
                "verify_mlx": verify_mlx,
            }
        )
        return out_dir / "model.safetensors", {
            "model_class": "DiffDockScoreModel",
            "role": "score",
            "num_tensors": 1,
            "num_params": 1,
            "sha256": "0" * 64,
        }

    seen_workdir: list[dict[str, Any]] = []

    def _stub_convert_workdir(
        workdir: Path,
        out_dir: Path,
        *,
        score_ckpt: str | None = None,
        confidence_ckpt: str | None = None,
        use_ema: bool = True,
        allow_unsafe_pickle: bool = False,
        verify_mlx: bool = True,
    ) -> dict[str, dict[str, Any]]:
        seen_workdir.append(
            {
                "workdir": workdir,
                "out_dir": out_dir,
                "score_ckpt": score_ckpt,
                "confidence_ckpt": confidence_ckpt,
                "use_ema": use_ema,
                "allow_unsafe_pickle": allow_unsafe_pickle,
                "verify_mlx": verify_mlx,
            }
        )
        return {
            "score_model": {
                "model_class": "DiffDockScoreModel",
                "num_tensors": 1,
                "num_params": 1,
                "sha256": "0" * 64,
            }
        }

    monkeypatch.setattr("diffdock_mlx.convert.convert_single_checkpoint", _stub_convert_single)
    monkeypatch.setattr("diffdock_mlx.convert.convert_workdir", _stub_convert_workdir)

    ckpt_path = tmp_path / "m.pt"
    out_path = tmp_path / "out"
    convert_main(["--ckpt", str(ckpt_path), "--out", str(out_path)])
    assert seen_single[-1]["role"] == "auto"
    assert seen_single[-1]["params_yml"] == ckpt_path.parent / "model_parameters.yml"

    convert_main(
        [
            "--ckpt",
            str(ckpt_path),
            "--config",
            str(tmp_path / "custom.yml"),
            "--role",
            "score",
            "--out",
            str(out_path),
            "--allow-unsafe-pickle",
        ]
    )
    assert seen_single[-1]["role"] == "score"
    assert seen_single[-1]["params_yml"] == tmp_path / "custom.yml"
    assert seen_single[-1]["allow_unsafe_pickle"] is True

    convert_main(
        [
            "--workdir",
            str(tmp_path / "wd"),
            "--out",
            str(out_path),
            "--score-ckpt",
            "s.pt",
            "--confidence-ckpt",
            "c.pt",
        ]
    )
    assert seen_workdir[-1]["score_ckpt"] == "s.pt"
    assert seen_workdir[-1]["confidence_ckpt"] == "c.pt"
    capsys.readouterr()


def test_weights_single_yaml_parse_and_broken_pocket_model_dir_diagnostics(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    """Broken pocket --model_dir fails fast on the exact subdir; load_score_and_confidence_models parses score YAML once."""
    import diffdock_mlx.nn.weights as weights_mod

    def _forbid_snapshot(**kwargs: Any) -> str:
        raise AssertionError(f"snapshot_download must not be called, got {kwargs}")

    monkeypatch.setitem(
        sys.modules,
        "huggingface_hub",
        SimpleNamespace(snapshot_download=_forbid_snapshot),
    )

    # 1. Broken pocket/score_model/ (empty dir) must fail fast on pocket/score_model even if blind score_model exists
    broken_nested = tmp_path / "broken_nested"
    _touch_dummy_model_dir(broken_nested / "score_model")
    (broken_nested / "pocket" / "score_model").mkdir(parents=True)
    with pytest.raises(FileNotFoundError, match=r"pocket/score_model/model\.safetensors"):
        resolve_model_dirs({"type": "pocket", "model_dir": str(broken_nested)})

    # Incomplete pocket/score_model/ with weights but missing YAML fails on exact YAML path
    (broken_nested / "pocket" / "score_model" / "model.safetensors").write_bytes(b"")
    with pytest.raises(FileNotFoundError, match=r"pocket/score_model/model_parameters\.yml"):
        resolve_model_dirs({"type": "pocket", "model_dir": str(broken_nested)})

    # 2. Broken flat score_model/ (no pocket/ subdir) fails fast on score_model/model.safetensors
    broken_flat = tmp_path / "broken_flat"
    (broken_flat / "score_model").mkdir(parents=True)
    with pytest.raises(FileNotFoundError, match=r"broken_flat/score_model/model\.safetensors"):
        resolve_model_dirs({"type": "pocket", "model_dir": str(broken_flat)})

    # 3. Empty --model_dir fails fast reporting missing score_model/ subdir
    empty_bundle = tmp_path / "empty_bundle"
    empty_bundle.mkdir()
    with pytest.raises(FileNotFoundError, match=r"empty_bundle/score_model"):
        resolve_model_dirs({"type": "pocket", "model_dir": str(empty_bundle)})

    # 4. Explicit score_model_dir + model_dir picks pocket/confidence_model before flat confidence_model
    explicit_score = _touch_dummy_model_dir(tmp_path / "explicit_score_leaf")
    conf_bundle = tmp_path / "conf_bundle"
    flat_conf = _touch_dummy_model_dir(conf_bundle / "confidence_model")
    assert resolve_model_dirs(
        {
            "type": "pocket",
            "model_dir": str(conf_bundle),
            "score_model_dir": str(explicit_score),
        }
    ) == (explicit_score, flat_conf)
    nested_conf = _touch_dummy_model_dir(conf_bundle / "pocket" / "confidence_model")
    assert resolve_model_dirs(
        {
            "type": "pocket",
            "model_dir": str(conf_bundle),
            "score_model_dir": str(explicit_score),
        }
    ) == (explicit_score, nested_conf)

    # 5. load_score_and_confidence_models parses score model_parameters.yml ONCE; load_single_model honors params
    blind_cfg, pocket_cfg, conf_cfg = _tiny_loader_model_configs()
    blind_bundle = tmp_path / "blind_single_parse"
    blind_s = _write_tiny_safetensors_model_dir(
        blind_bundle / "score_model", blind_cfg, DiffDockScoreModel
    )
    blind_c = _write_tiny_safetensors_model_dir(
        blind_bundle / "confidence_model", conf_cfg, DiffDockConfidenceModel
    )
    flat_pocket_bundle = tmp_path / "flat_pocket_single_parse"
    flat_ps = _write_tiny_safetensors_model_dir(
        flat_pocket_bundle / "score_model", pocket_cfg, DiffDockAllAtomScoreModel
    )
    combined_bundle = tmp_path / "combined_single_parse"
    _write_tiny_safetensors_model_dir(
        combined_bundle / "score_model", blind_cfg, DiffDockScoreModel
    )
    nested_ps = _write_tiny_safetensors_model_dir(
        combined_bundle / "pocket" / "score_model", pocket_cfg, DiffDockAllAtomScoreModel
    )

    parse_counts: dict[Path, int] = {}
    orig_load_params = weights_mod.load_model_parameters

    def _counting_load_params(model_dir: str | Path) -> ModelConfig:
        key = Path(model_dir).expanduser().resolve()
        parse_counts[key] = parse_counts.get(key, 0) + 1
        return orig_load_params(model_dir)

    monkeypatch.setattr(weights_mod, "load_model_parameters", _counting_load_params)

    # 5a. Config-driven blind bundle (score + confidence)
    sm, scfg, cm, ccfg = load_score_and_confidence_models(
        cfg={"type": "blind", "model_dir": str(blind_bundle)}, load_confidence=True
    )
    assert isinstance(sm, DiffDockScoreModel) and isinstance(cm, DiffDockConfidenceModel)
    assert scfg.all_atoms is False and ccfg is not None
    assert parse_counts == {blind_s.resolve(): 1, blind_c.resolve(): 1}

    # 5b. Auto-detected flat pocket bundle (explicit bundle path, docking_type=None)
    parse_counts.clear()
    sm_fp, scfg_fp, cm_fp, ccfg_fp = load_score_and_confidence_models(flat_pocket_bundle)
    assert isinstance(sm_fp, DiffDockAllAtomScoreModel) and scfg_fp.all_atoms is True
    assert cm_fp is None and ccfg_fp is None
    assert parse_counts == {flat_ps.resolve(): 1}

    # 5c. Combined bundle with docking_type="pocket"
    parse_counts.clear()
    sm_cp, scfg_cp, _, _ = load_score_and_confidence_models(
        combined_bundle, docking_type="pocket"
    )
    assert isinstance(sm_cp, DiffDockAllAtomScoreModel) and scfg_cp.all_atoms is True
    assert parse_counts == {nested_ps.resolve(): 1}

    # 5d. load_single_model with pre-parsed ModelConfig or Mapping skips YAML read; bad type raises
    parse_counts.clear()
    m_from_cfg, p_from_cfg = load_single_model(blind_s, DiffDockScoreModel, params=scfg)
    assert isinstance(m_from_cfg, DiffDockScoreModel) and p_from_cfg is scfg
    m_from_map, p_from_map = load_single_model(blind_s, DiffDockScoreModel, params=blind_cfg)
    assert isinstance(m_from_map, DiffDockScoreModel) and p_from_map.ns == 8
    assert parse_counts == {}

    with pytest.raises(TypeError, match="params must be"):
        load_single_model(blind_s, DiffDockScoreModel, params=123)  # type: ignore[arg-type]


def test_convert_dedup_single_sanitize_buffers_and_lazy_resolve_model_class(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    """Verify convert.py consolidated buffer filters, YAML key sanitization, single sanitize, and lazy class resolution."""
    from enum import Enum, IntEnum

    import diffdock_mlx.convert as convert_mod

    # 1. Buffer-suffix consolidation across is_stripped_pt_buffer, pt_key_to_mlx_key, remap_state_dict, _is_trainable_ema_key
    class _NumelStub:
        def __init__(self, n: int) -> None:
            self._n = n

        def numel(self) -> int:
            return self._n

    stripped_keys = (
        "conv_layers.0.batch_norm.num_batches_tracked",
        "conv_layers.0.tp.weight",
        "conv_layers.0.tp.output_mask",
        "lig_distance_expansion.offset",
        "conv_layers.0.tp._compiled_main_left_right.w3j",
        "final_tp_tor._compiled_main_left_right.w3j",
        "final_tp_sc_tor.output_mask",
    )
    for key in stripped_keys:
        assert convert_mod.is_stripped_pt_buffer(key), key
        assert pt_key_to_mlx_key(key) is None, key
        assert not convert_mod._is_trainable_ema_key(key, _NumelStub(0)), key

    # Non-empty .tp.weight is trainable in EMA accounting (even though stripped for shared_weights=False)
    assert convert_mod._is_trainable_ema_key("conv_layers.0.tp.weight", _NumelStub(16))
    # BN running stats are kept in safetensors, excluded from EMA trainable params
    for bn_key in ("conv_layers.0.batch_norm.running_mean", "conv_layers.0.batch_norm.running_var"):
        assert not convert_mod.is_stripped_pt_buffer(bn_key)
        assert pt_key_to_mlx_key(bn_key) == bn_key
        assert not convert_mod._is_trainable_ema_key(bn_key, _NumelStub(8))
    # Regular learned weights are both kept and trainable
    assert not convert_mod.is_stripped_pt_buffer("tr_final_layer.0.weight")
    assert pt_key_to_mlx_key("tr_final_layer.0.weight") == "tr_final_layer.layers.0.weight"
    assert convert_mod._is_trainable_ema_key("tr_final_layer.0.weight", _NumelStub(64))

    # remap_state_dict strips .num_batches_tracked and buffers cleanly via pt_key_to_mlx_key
    remapped = convert_mod.remap_state_dict(
        {
            "tr_final_layer.0.weight": _FakeTorchTensor(np.ones((2, 2), dtype=np.float32)),
            "conv_layers.0.batch_norm.num_batches_tracked": _FakeTorchTensor(np.array(7)),
            "conv_layers.0.tp.output_mask": _FakeTorchTensor(np.ones(4, dtype=np.float32)),
        }
    )
    assert list(remapped.keys()) == ["tr_final_layer.layers.0.weight"]

    # 2. _sanitize_yaml_key handles scalars, Enum/IntEnum, np.generic, Path, and containers safely
    class _Mode(Enum):
        FAST = "fast"

    class _Level(IntEnum):
        TWO = 2

    sanitized_map = convert_mod.sanitize_yaml_data(
        {
            None: 0,
            True: 1,
            _Mode.FAST: 2,
            _Level.TWO: 3,
            np.int64(9): 4,
            np.float64(1.5): 5,
            Path("a/b"): 6,
            (1, 2): 7,
        }
    )
    assert sanitized_map[None] == 0
    assert sanitized_map[True] == 1
    assert sanitized_map["fast"] == 2
    assert sanitized_map[2] == 3
    assert sanitized_map[9] == 4 and type(next(k for k in sanitized_map if k == 9)) is int
    assert sanitized_map[1.5] == 5 and type(next(k for k in sanitized_map if k == 1.5)) is float
    assert sanitized_map["a/b"] == 6
    assert sanitized_map["[1, 2]"] == 7
    assert "!!python/" not in yaml.safe_dump(sanitized_map)

    # 3. convert_single_checkpoint calls sanitize_yaml_data ONCE (not twice); direct _write_sanitized_model_config still sanitizes
    pt_file, cfg_file, valid_state, _ = _prepare_tiny_convert_inputs(tmp_path)
    fake_torch = _make_fake_torch_module(valid_state)
    monkeypatch.setattr(convert_mod, "_require_torch", lambda: fake_torch)

    sanitize_calls = 0
    sanitize_depth = 0
    orig_sanitize = convert_mod.sanitize_yaml_data

    def _counting_sanitize(value: Any) -> Any:
        nonlocal sanitize_calls, sanitize_depth
        if sanitize_depth == 0:
            sanitize_calls += 1
        sanitize_depth += 1
        try:
            return orig_sanitize(value)
        finally:
            sanitize_depth -= 1

    monkeypatch.setattr(convert_mod, "sanitize_yaml_data", _counting_sanitize)

    dst_once = tmp_path / "out_single_sanitize"
    _, meta_once = convert_single_checkpoint(pt_file, cfg_file, dst_once, verify_mlx=False)
    assert meta_once["model_class"] == "DiffDockScoreModel"
    assert sanitize_calls == 1

    # Direct _write_sanitized_model_config still sanitizes unsanitized tuples by default
    direct_yml = tmp_path / "direct_sanitized.yml"
    convert_mod._write_sanitized_model_config({"ns": 8, "bounds": (1.0, 2.0)}, direct_yml)
    assert sanitize_calls == 2
    assert yaml.safe_load(direct_yml.read_text(encoding="utf-8"))["bounds"] == [1.0, 2.0]

    # 4. Lazy _resolve_model_class dispatches all 3 classes and rejects invalid roles
    assert convert_mod._resolve_model_class("score", {"all_atoms": False}) is DiffDockScoreModel
    assert (
        convert_mod._resolve_model_class("score", {"all_atoms": True})
        is DiffDockAllAtomScoreModel
    )
    assert (
        convert_mod._resolve_model_class("score", {"all_atom": True})
        is DiffDockAllAtomScoreModel
    )
    assert convert_mod._resolve_model_class("confidence", {}) is DiffDockConfidenceModel
    with pytest.raises(ValueError, match="Unsupported model role"):
        convert_mod._resolve_model_class("unknown", {})

    # 5. Subprocess check: convert_single_checkpoint(..., verify_mlx=False) imports ZERO mlx / nn model modules
    sub_code = f"""
import sys
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import diffdock_mlx.convert as conv

class _T:
    def __init__(self, a): self._a = np.asarray(a, dtype=np.float32)
    def detach(self): return self
    def cpu(self): return self
    def float(self): return self
    def numpy(self): return self._a

fake_torch = SimpleNamespace(
    Tensor=_T,
    load=lambda *_a, **_k: {{"tr_final_layer.0.weight": _T(np.ones((2, 2), dtype=np.float32))}},
)
conv._require_torch = lambda: fake_torch
pt = Path({str(tmp_path / "sub_lazy.pt")!r})
pt.write_bytes(b"x")
yml = Path({str(tmp_path / "sub_lazy.yml")!r})
yml.write_text("all_atoms: true\\nns: 8\\n", encoding="utf-8")
_, meta = conv.convert_single_checkpoint(pt, yml, Path({str(tmp_path / "sub_lazy_out")!r}), verify_mlx=False)
assert meta["model_class"] == "DiffDockAllAtomScoreModel", meta
forbidden = (
    "mlx",
    "mlx.core",
    "e3nn_mlx",
    "diffdock_mlx.nn.score_model",
    "diffdock_mlx.nn.pocket_score_model",
    "diffdock_mlx.nn.confidence_model",
)
bad = [m for m in forbidden if m in sys.modules]
assert not bad, f"Unexpected MLX imports during verify_mlx=False: {{bad}}"
"""
    proc = subprocess.run([sys.executable, "-c", sub_code], capture_output=True, text=True, check=False)
    assert proc.returncode == 0, proc.stderr


def test_resolve_lm_config_all_cases():
    """resolve_lm_config unifies LM mode/width across dicts, ModelConfig, and overrides."""
    assert resolve_lm_config({}) == (None, 0)
    assert resolve_lm_config({"esm_embeddings_model": "esm2_t33_650M_UR50D"}) == ("esm", 1280)
    assert resolve_lm_config(
        ModelConfig.from_dict({"esm_embeddings_model": "esm2_t33_650M_UR50D"})
    ) == ("esm", 1280)
    assert resolve_lm_config(
        ModelConfig.from_dict(
            {"esm_embeddings_model": "esm2_t33_650M_UR50D", "lm_embedding_dim": 16}
        )
    ) == ("esm", 16)
    assert resolve_lm_config({"esm_embeddings_path": "dummy.pt"}) == ("esm", 1280)
    assert resolve_lm_config(ModelConfig.from_dict({"esm_embeddings_path": "dummy.pt"})) == (
        "esm",
        1280,
    )
    assert resolve_lm_config(
        ModelConfig.from_dict({"pdbbind_esm_embeddings_path": "dummy.pt"})
    ) == ("precomputed", 1280)
    assert resolve_lm_config({"moad_esm_embeddings_path": "dummy.pt"}) == ("esm", 1280)
    assert resolve_lm_config({"pdbsidechain_esm_embeddings_path": "dummy.pt"}) == ("esm", 1280)

    # no_aminoacid_identities=True and lm_embedding_type=False both disable LM embeddings
    assert resolve_lm_config(
        {
            "no_aminoacid_identities": True,
            "esm_embeddings_path": "dummy.pt",
            "lm_embedding_type": "esm",
            "lm_embedding_dim": 1280,
        }
    ) == (None, 0)
    assert resolve_lm_config(
        ModelConfig.from_dict(
            {"no_aminoacid_identities": True, "esm_embeddings_model": "esm2_t33_650M_UR50D"}
        )
    ) == (None, 0)
    assert resolve_lm_config(
        {"lm_embedding_type": False, "esm_embeddings_path": "dummy.pt", "lm_embedding_dim": 1280}
    ) == (None, 0)
    assert resolve_lm_config(
        ModelConfig.from_dict({"lm_embedding_type": False, "esm_embeddings_path": "dummy.pt"})
    ) == (None, 0)

    # Explicit lm_embedding_dim handling with and without lm_embedding_type
    assert resolve_lm_config({"lm_embedding_type": "esm", "lm_embedding_dim": 0}) == ("esm", 0)
    assert resolve_lm_config({"lm_embedding_dim": 8}) == (None, 8)
    assert resolve_lm_config({"lm_embedding_dim": 0}) == (None, 0)
    assert resolve_lm_config({"lm_embedding_dim": -4}) == (None, 0)

    # DiffDockScoreModel.from_config honors unified resolve_lm_config
    base_cg: dict[str, Any] = {
        "ns": 8,
        "nv": 2,
        "num_conv_layers": 1,
        "num_prot_emb_layers": 0,
        "sh_lmax": 1,
        "sigma_embed_dim": 8,
        "distance_embed_dim": 8,
        "cross_distance_embed_dim": 8,
        "dropout": 0.0,
    }
    assert DiffDockScoreModel.from_config({**base_cg, "lm_embedding_dim": 8}).lm_embedding_dim == 8
    assert (
        DiffDockScoreModel.from_config(
            ModelConfig.from_dict({**base_cg, "esm_embeddings_model": "esm2_t33_650M_UR50D"})
        ).lm_embedding_dim
        == 1280
    )
    assert (
        DiffDockScoreModel.from_config(
            {**base_cg, "lm_embedding_type": False, "esm_embeddings_path": "dummy.pt"}
        ).lm_embedding_dim
        == 0
    )


def test_confidence_and_pocket_lm_config_fixes():
    """Confidence & pocket models handle esm_embeddings_model, False, no_aa_ids, and dim=0."""
    base_kwargs: dict[str, Any] = {
        "ns": 8,
        "nv": 2,
        "num_conv_layers": 1,
        "sh_lmax": 1,
        "sigma_embed_dim": 8,
        "distance_embed_dim": 8,
        "cross_distance_embed_dim": 8,
        "dropout": 0.0,
    }

    # 1. DiffDockConfidenceModel.from_config enables LM for esm_embeddings_model (dict & ModelConfig)
    conf_esm_dict: dict[str, Any] = {
        **base_kwargs,
        "all_atoms": True,
        "esm_embeddings_model": "esm2_t33_650M_UR50D",
        "rmsd_classification_cutoff": [2.0],
        "confidence_dropout": 0.0,
    }
    for params in (conf_esm_dict, ModelConfig.from_dict(conf_esm_dict)):
        cm = DiffDockConfidenceModel.from_config(params)
        assert cm.lm_embedding_type == "esm"
        assert cm.lm_embedding_dim == 1280
        assert isinstance(cm.rec_node_embedding, OldAtomEncoder)
        assert cm.rec_node_embedding.lm_embedding_dim == 1280
        assert hasattr(cm.rec_node_embedding, "lm_embedding_layer")

    # Pocket model from_config with esm_embeddings_model + OldAtomEncoder also normalizes to "esm"
    pocket_esm_dict: dict[str, Any] = {
        **base_kwargs,
        "all_atoms": True,
        "esm_embeddings_model": "esm2_t33_650M_UR50D",
        "use_old_atom_encoder": True,
    }
    for params in (pocket_esm_dict, ModelConfig.from_dict(pocket_esm_dict)):
        pm = DiffDockAllAtomScoreModel.from_config(params)
        assert pm.lm_embedding_type == "esm"
        assert pm.lm_embedding_dim == 1280
        assert isinstance(pm.rec_node_embedding, OldAtomEncoder)
        assert hasattr(pm.rec_node_embedding, "lm_embedding_layer")

    # 2. Direct DiffDockConfidenceModel.__init__ honors lm_embedding_type=False and no_aminoacid_identities=True
    cm_false = DiffDockConfidenceModel(
        **base_kwargs,
        lm_embedding_type=False,  # type: ignore[arg-type]
        lm_embedding_dim=1280,
    )
    assert cm_false.lm_embedding_type is None
    assert cm_false.lm_embedding_dim == 0
    assert not hasattr(cm_false.rec_node_embedding, "lm_embedding_layer")

    cm_no_aa = DiffDockConfidenceModel(
        **base_kwargs,
        lm_embedding_type="esm",
        lm_embedding_dim=1280,
        no_aminoacid_identities=True,
    )
    assert cm_no_aa.lm_embedding_type is None
    assert cm_no_aa.lm_embedding_dim == 0
    assert not hasattr(cm_no_aa.rec_node_embedding, "lm_embedding_layer")

    # 3. Both models with OldAtomEncoder reject lm_embedding_type="esm", lm_embedding_dim=0 (no 1280 override)
    with pytest.raises(ValueError, match="lm_embedding_dim must be positive"):
        DiffDockConfidenceModel(
            **base_kwargs,
            use_old_atom_encoder=True,
            lm_embedding_type="esm",
            lm_embedding_dim=0,
        )
    with pytest.raises(ValueError, match="lm_embedding_dim must be positive"):
        DiffDockConfidenceModel.from_config(
            {
                **base_kwargs,
                "use_old_atom_encoder": True,
                "lm_embedding_type": "esm",
                "lm_embedding_dim": 0,
            }
        )
    with pytest.raises(ValueError, match="lm_embedding_dim must be positive"):
        DiffDockAllAtomScoreModel(
            **base_kwargs,
            use_old_atom_encoder=True,
            lm_embedding_type="esm",
            lm_embedding_dim=0,
        )
    with pytest.raises(ValueError, match="lm_embedding_dim must be positive"):
        DiffDockAllAtomScoreModel.from_config(
            {
                **base_kwargs,
                "use_old_atom_encoder": True,
                "lm_embedding_type": "esm",
                "lm_embedding_dim": 0,
            }
        )

    # 4. Both models construct cleanly when lm_embedding_type=None, lm_embedding_dim=0
    cm_none = DiffDockConfidenceModel(
        **base_kwargs,
        use_old_atom_encoder=True,
        lm_embedding_type=None,
        lm_embedding_dim=0,
    )
    assert cm_none.lm_embedding_type is None
    assert cm_none.lm_embedding_dim == 0
    assert not hasattr(cm_none.rec_node_embedding, "lm_embedding_layer")

    pm_none = DiffDockAllAtomScoreModel(
        **base_kwargs,
        use_old_atom_encoder=True,
        lm_embedding_type=None,
        lm_embedding_dim=0,
    )
    assert pm_none.lm_embedding_type is None
    assert pm_none.lm_embedding_dim == 0
    assert not hasattr(pm_none.rec_node_embedding, "lm_embedding_layer")


def test_validate_lig_batch_helper():
    """validate_lig_batch rejects missing or misshaped lig_batch and returns valid arrays."""
    with pytest.raises(
        ValueError,
        match=r"lig_batch is required when num_graphs > 1 \(got num_graphs=2, lig_batch=None\)",
    ):
        validate_lig_batch(None, num_graphs=2, n_lig=8)

    with pytest.raises(
        ValueError,
        match=r"lig_batch must have shape \(8,\) when num_graphs=2, got \(7,\)",
    ):
        validate_lig_batch(mx.zeros((7,), dtype=mx.int32), num_graphs=2, n_lig=8)

    with pytest.raises(
        ValueError,
        match=r"lig_batch must have shape \(8,\) when num_graphs=2, got \(8, 1\)",
    ):
        validate_lig_batch(mx.zeros((8, 1), dtype=mx.int32), num_graphs=2, n_lig=8)

    valid = mx.array([0, 0, 0, 0, 1, 1, 1, 1], dtype=mx.int32)
    assert validate_lig_batch(valid, num_graphs=2, n_lig=8) is valid


def test_unpack_inputs_lig_batch_and_num_graphs_guards():
    """All 3 models validate num_graphs >= 1 and lig_batch presence/shape in _unpack_inputs."""
    rng = np.random.default_rng(4213)
    n_lig = 8
    n_rec = 12
    n_rot = 2
    lm_dim = 8
    atoms_per_res = 3

    base = _make_synthetic_score_graph(rng, n_lig=n_lig, n_rec=n_rec, n_rot=n_rot, lm_dim=lm_dim)
    n_atom = n_rec * atoms_per_res
    atom_dims = [38, 119, 23, 38]
    atom_x = np.stack(
        [rng.integers(0, d, size=(n_atom,)) for d in atom_dims], axis=1
    ).astype(np.float32)
    atom_to_res = np.repeat(np.arange(n_rec, dtype=np.int64), atoms_per_res)
    atom_pos = (
        base["rec_pos"][atom_to_res]
        + rng.normal(loc=0.0, scale=0.8, size=(n_atom, 3)).astype(np.float32)
    )
    atom_rows = np.repeat(np.arange(n_atom, dtype=np.int64), 2)
    atom_cols = np.concatenate(
        [
            np.stack([(i + 1) % n_atom, (i + 2) % n_atom]).astype(np.int64)
            for i in range(n_atom)
        ]
    )
    atom_ei = np.stack([atom_rows, atom_cols], axis=0)
    ar_ei = np.stack([np.arange(n_atom, dtype=np.int64), atom_to_res], axis=0)
    la_ei = np.stack(
        [
            np.arange(n_lig, dtype=np.int64),
            np.arange(n_lig, dtype=np.int64) % n_atom,
        ],
        axis=0,
    )

    score_model = DiffDockScoreModel(
        ns=8,
        nv=2,
        num_conv_layers=1,
        num_prot_emb_layers=1,
        sh_lmax=1,
        sigma_embed_dim=8,
        distance_embed_dim=8,
        cross_distance_embed_dim=8,
        lm_embedding_dim=lm_dim,
        dropout=0.0,
    )
    _randomize_model_for_eval(score_model, seed=101)
    score_inp = prepare_score_inputs(
        lig_x=base["lig_x"],
        lig_pos=base["lig_pos"],
        rec_x=base["rec_x"],
        rec_pos=base["rec_pos"],
        lig_edge_index=base["lig_edge_index"],
        lig_edge_attr=base["lig_edge_attr"],
        rec_edge_index=base["rec_edge_index"],
        lr_edge_index=base["lr_edge_index"],
        tor_bonds=base["tor_bonds"],
        tor_edge_index=base["tor_edge_index"],
        t_tr=0.5,
        t_rot=0.5,
        t_tor=0.5,
        tr_sigma=1.0,
        so3_score_norm=1.0,
        torus_score_norm=1.0,
    )

    pocket_model = DiffDockAllAtomScoreModel(
        ns=8,
        nv=2,
        num_conv_layers=1,
        sh_lmax=1,
        sigma_embed_dim=8,
        distance_embed_dim=8,
        cross_distance_embed_dim=8,
        lm_embedding_type="esm",
        lm_embedding_dim=lm_dim,
        dropout=0.0,
    )
    _randomize_model_for_eval(pocket_model, seed=202)
    pocket_inp = prepare_all_atom_score_inputs(
        lig_x=base["lig_x"],
        lig_pos=base["lig_pos"],
        rec_x=base["rec_x"],
        rec_pos=base["rec_pos"],
        atom_x=atom_x,
        atom_pos=atom_pos,
        lig_edge_index=base["lig_edge_index"],
        lig_edge_attr=base["lig_edge_attr"],
        rec_edge_index=base["rec_edge_index"],
        atom_edge_index=atom_ei,
        lr_edge_index=base["lr_edge_index"],
        la_edge_index=la_ei,
        ar_edge_index=ar_ei,
        tor_bonds=base["tor_bonds"],
        tor_edge_index=base["tor_edge_index"],
        t_tr=0.5,
        tr_sigma=1.0,
        so3_score_norm=1.0,
        torus_score_norm=1.0,
    )

    conf_model = DiffDockConfidenceModel(
        ns=8,
        nv=2,
        num_conv_layers=1,
        sh_lmax=1,
        sigma_embed_dim=8,
        distance_embed_dim=8,
        cross_distance_embed_dim=8,
        lm_embedding_type="esm",
        lm_embedding_dim=lm_dim,
        dropout=0.0,
        confidence_dropout=0.0,
    )
    _randomize_model_for_eval(conf_model, seed=303)
    conf_inp = prepare_confidence_inputs(
        lig_x=base["lig_x"],
        lig_pos=base["lig_pos"],
        rec_x=base["rec_x"],
        rec_pos=base["rec_pos"],
        atom_x=atom_x,
        atom_pos=atom_pos,
        lig_edge_index=base["lig_edge_index"],
        lig_edge_attr=base["lig_edge_attr"],
        rec_edge_index=base["rec_edge_index"],
        atom_edge_index=atom_ei,
        lr_edge_index=base["lr_edge_index"],
        la_edge_index=la_ei,
        ar_edge_index=ar_ei,
    )

    valid_lig_batch = mx.array([0, 0, 0, 0, 1, 1, 1, 1], dtype=mx.int32)
    wrong_len_batch = mx.zeros((n_lig - 1,), dtype=mx.int32)
    wrong_rank_batch = mx.zeros((n_lig, 1), dtype=mx.int32)

    cases: list[tuple[Any, Any, bool]] = [
        (score_model, score_inp, True),
        (pocket_model, pocket_inp, True),
        (conf_model, conf_inp, False),
    ]

    for model, base_inp, is_score in cases:
        # 1. Valid num_graphs=1 with lig_batch=None works cleanly (eager + compiled)
        out1_eager = model(base_inp)
        out1_comp = model.compiled_forward(base_inp)
        if is_score:
            mx.eval(*out1_eager, *out1_comp)
            assert out1_eager[0].shape == (1, 3)
            assert out1_eager[1].shape == (1, 3)
            for a, b in zip(out1_eager, out1_comp, strict=True):
                assert np.all(np.isfinite(np.asarray(a)))
                np.testing.assert_allclose(np.asarray(a), np.asarray(b), atol=1e-5, rtol=1e-5)
        else:
            mx.eval(out1_eager, out1_comp)
            assert out1_eager.shape[0] == 1
            assert np.all(np.isfinite(np.asarray(out1_eager)))
            np.testing.assert_allclose(
                np.asarray(out1_eager), np.asarray(out1_comp), atol=1e-5, rtol=1e-5
            )

        # 2. Valid num_graphs=2 with lig_batch of shape (n_lig,) works cleanly (eager + compiled)
        valid_b2 = replace(base_inp, num_graphs=2, lig_batch=valid_lig_batch)
        out2_eager = model(valid_b2)
        out2_comp = model.compiled_forward(valid_b2)
        if is_score:
            mx.eval(*out2_eager, *out2_comp)
            assert out2_eager[0].shape == (2, 3)
            assert out2_eager[1].shape == (2, 3)
            for a, b in zip(out2_eager, out2_comp, strict=True):
                assert np.all(np.isfinite(np.asarray(a)))
                np.testing.assert_allclose(np.asarray(a), np.asarray(b), atol=1e-5, rtol=1e-5)
        else:
            mx.eval(out2_eager, out2_comp)
            assert out2_eager.shape[0] == 2
            assert np.all(np.isfinite(np.asarray(out2_eager)))
            np.testing.assert_allclose(
                np.asarray(out2_eager), np.asarray(out2_comp), atol=1e-5, rtol=1e-5
            )

        cache_keys_before = list(model._compiled_cache.keys())

        # 3. num_graphs=2 with lig_batch=None raises ValueError (eager + compiled)
        missing_batch = replace(base_inp, num_graphs=2, lig_batch=None)
        with pytest.raises(ValueError, match="lig_batch is required when num_graphs > 1"):
            model(missing_batch)
        with pytest.raises(ValueError, match="lig_batch is required when num_graphs > 1"):
            model.compiled_forward(missing_batch)

        # 4. num_graphs=2 with wrong lig_batch shapes raises ValueError (eager + compiled)
        for bad_batch in (wrong_len_batch, wrong_rank_batch):
            bad_inp = replace(base_inp, num_graphs=2, lig_batch=bad_batch)
            with pytest.raises(ValueError, match=rf"lig_batch must have shape \({n_lig},\)"):
                model(bad_inp)
            with pytest.raises(ValueError, match=rf"lig_batch must have shape \({n_lig},\)"):
                model.compiled_forward(bad_inp)

        # 5. num_graphs=0 (and negative) raises ValueError (eager + compiled)
        for bad_n in (0, -1):
            bad_ng = replace(base_inp, num_graphs=bad_n, lig_batch=None)
            with pytest.raises(ValueError, match="num_graphs must be >= 1"):
                model(bad_ng)
            with pytest.raises(ValueError, match="num_graphs must be >= 1"):
                model.compiled_forward(bad_ng)

        # Validation failures must not add entries to _compiled_cache
        assert list(model._compiled_cache.keys()) == cache_keys_before


def _make_tiny_three_model_suite(
    seed: int = 8101,
    *,
    dropout: float = 0.0,
    fixed_center_conv: bool = True,
    n_lig: int = 8,
    n_rec: int = 12,
    n_rot: int = 2,
    lm_dim: int = 8,
    atoms_per_res: int = 3,
):
    """Build tiny randomized (score, pocket_score, confidence) models and matching single inputs."""
    rng = np.random.default_rng(seed)
    base = _make_synthetic_score_graph(
        rng, n_lig=n_lig, n_rec=n_rec, n_rot=n_rot, lm_dim=lm_dim
    )
    n_atom = n_rec * atoms_per_res
    atom_dims = [38, 119, 23, 38]
    atom_x = np.stack(
        [rng.integers(0, d, size=(n_atom,)) for d in atom_dims], axis=1
    ).astype(np.float32)
    atom_to_res = np.repeat(np.arange(n_rec, dtype=np.int64), atoms_per_res)
    atom_pos = (
        base["rec_pos"][atom_to_res]
        + rng.normal(loc=0.0, scale=0.8, size=(n_atom, 3)).astype(np.float32)
    )
    atom_rows = np.repeat(np.arange(n_atom, dtype=np.int64), 2)
    atom_cols = np.concatenate(
        [
            np.stack([(i + 1) % n_atom, (i + 2) % n_atom]).astype(np.int64)
            for i in range(n_atom)
        ]
    )
    atom_ei = np.stack([atom_rows, atom_cols], axis=0)
    ar_ei = np.stack([np.arange(n_atom, dtype=np.int64), atom_to_res], axis=0)
    la_ei = np.stack(
        [np.arange(n_lig, dtype=np.int64), np.arange(n_lig, dtype=np.int64) % n_atom],
        axis=0,
    )

    score_model = DiffDockScoreModel(
        ns=8,
        nv=2,
        num_conv_layers=1,
        num_prot_emb_layers=1,
        sh_lmax=1,
        sigma_embed_dim=8,
        distance_embed_dim=8,
        cross_distance_embed_dim=8,
        lm_embedding_dim=lm_dim,
        dropout=dropout,
        fixed_center_conv=fixed_center_conv,
    )
    _randomize_model_for_eval(score_model, seed=seed + 1)
    score_inp = prepare_score_inputs(
        lig_x=base["lig_x"],
        lig_pos=base["lig_pos"],
        rec_x=base["rec_x"],
        rec_pos=base["rec_pos"],
        lig_edge_index=base["lig_edge_index"],
        lig_edge_attr=base["lig_edge_attr"],
        rec_edge_index=base["rec_edge_index"],
        lr_edge_index=base["lr_edge_index"],
        tor_bonds=base["tor_bonds"],
        tor_edge_index=base["tor_edge_index"],
        t_tr=0.5,
        t_rot=0.5,
        t_tor=0.5,
        tr_sigma=1.0,
        so3_score_norm=1.0,
        torus_score_norm=1.0,
    )

    pocket_model = DiffDockAllAtomScoreModel(
        ns=8,
        nv=2,
        num_conv_layers=1,
        sh_lmax=1,
        sigma_embed_dim=8,
        distance_embed_dim=8,
        cross_distance_embed_dim=8,
        lm_embedding_type="esm",
        lm_embedding_dim=lm_dim,
        dropout=dropout,
        fixed_center_conv=fixed_center_conv,
    )
    _randomize_model_for_eval(pocket_model, seed=seed + 2)
    pocket_inp = prepare_all_atom_score_inputs(
        lig_x=base["lig_x"],
        lig_pos=base["lig_pos"],
        rec_x=base["rec_x"],
        rec_pos=base["rec_pos"],
        atom_x=atom_x,
        atom_pos=atom_pos,
        lig_edge_index=base["lig_edge_index"],
        lig_edge_attr=base["lig_edge_attr"],
        rec_edge_index=base["rec_edge_index"],
        atom_edge_index=atom_ei,
        lr_edge_index=base["lr_edge_index"],
        la_edge_index=la_ei,
        ar_edge_index=ar_ei,
        tor_bonds=base["tor_bonds"],
        tor_edge_index=base["tor_edge_index"],
        t_tr=0.5,
        tr_sigma=1.0,
        so3_score_norm=1.0,
        torus_score_norm=1.0,
    )

    conf_model = DiffDockConfidenceModel(
        ns=8,
        nv=2,
        num_conv_layers=1,
        sh_lmax=1,
        sigma_embed_dim=8,
        distance_embed_dim=8,
        cross_distance_embed_dim=8,
        lm_embedding_type="esm",
        lm_embedding_dim=lm_dim,
        dropout=dropout,
        confidence_dropout=dropout,
    )
    _randomize_model_for_eval(conf_model, seed=seed + 3)
    conf_inp = prepare_confidence_inputs(
        lig_x=base["lig_x"],
        lig_pos=base["lig_pos"],
        rec_x=base["rec_x"],
        rec_pos=base["rec_pos"],
        atom_x=atom_x,
        atom_pos=atom_pos,
        lig_edge_index=base["lig_edge_index"],
        lig_edge_attr=base["lig_edge_attr"],
        rec_edge_index=base["rec_edge_index"],
        atom_edge_index=atom_ei,
        lr_edge_index=base["lr_edge_index"],
        la_edge_index=la_ei,
        ar_edge_index=ar_ei,
    )

    return (
        (score_model, score_inp, (n_lig, n_rec, n_rot, False, True)),
        (pocket_model, pocket_inp, (n_lig, n_rec, n_atom, n_rot, True)),
        (conf_model, conf_inp, (n_lig, n_rec, n_atom)),
    )


def test_compiled_forward_training_mode_eager_fallback():
    """In train() mode, compiled_forward runs eagerly with BN/Dropout updates and adds zero cache entries."""
    suite = _make_tiny_three_model_suite(seed=8201, dropout=0.5)
    b2_batch = mx.array([0, 0, 0, 0, 1, 1, 1, 1], dtype=mx.int32)

    for model, base_inp, base_key in suite:
        # confidence_predictor contains 1D BatchNorm, which requires batch_size >= 2 in train()
        if isinstance(model, DiffDockConfidenceModel):
            inp = replace(base_inp, num_graphs=2, lig_batch=b2_batch)
            expected_key: tuple[Any, ...] = (2, *base_key)
        else:
            inp = base_inp
            expected_key = base_key

        model.train()
        assert model.training is True
        assert len(model._compiled_cache) == 0

        bn_layer = model.conv_layers[0].batch_norm
        assert bn_layer is not None
        rm_before = np.asarray(bn_layer.running_mean).copy()
        rv_before = np.asarray(bn_layer.running_var).copy()

        mx.random.seed(111)
        out_train_1 = model.compiled_forward(inp)
        if isinstance(out_train_1, tuple):
            mx.eval(*out_train_1, bn_layer.running_mean, bn_layer.running_var)
            arr_1 = np.asarray(out_train_1[0]).copy()
        else:
            mx.eval(out_train_1, bn_layer.running_mean, bn_layer.running_var)
            arr_1 = np.asarray(out_train_1).copy()

        # Zero compiled cache entries added while training=True
        assert len(model._compiled_cache) == 0
        # EquivariantBatchNorm running stats updated eagerly
        assert not np.allclose(np.asarray(bn_layer.running_mean), rm_before)
        assert not np.allclose(np.asarray(bn_layer.running_var), rv_before)

        # Dropout RNG state executes eagerly (different seed -> different stochastic output)
        mx.random.seed(222)
        out_train_2 = model.compiled_forward(inp)
        if isinstance(out_train_2, tuple):
            mx.eval(*out_train_2)
            arr_2 = np.asarray(out_train_2[0]).copy()
        else:
            mx.eval(out_train_2)
            arr_2 = np.asarray(out_train_2).copy()
        assert len(model._compiled_cache) == 0
        assert not np.allclose(arr_1, arr_2)

        # Switching to eval() compiles and caches under the exact expected key
        model.eval()
        out_eval_c = model.compiled_forward(inp)
        out_eval_e = model(inp)
        if isinstance(out_eval_c, tuple):
            mx.eval(*out_eval_c, *out_eval_e)
            for a, b in zip(out_eval_c, out_eval_e, strict=True):
                np.testing.assert_allclose(np.asarray(a), np.asarray(b), atol=1e-5, rtol=1e-5)
        else:
            mx.eval(out_eval_c, out_eval_e)
            np.testing.assert_allclose(
                np.asarray(out_eval_c), np.asarray(out_eval_e), atol=1e-5, rtol=1e-5
            )
        assert list(model._compiled_cache.keys()) == [expected_key]


def test_compiled_cache_invalidation_and_update_preserves_cache():
    """load_weights/train/eval/update_modules/set_dtype invalidate _compiled_cache; update() preserves it."""
    suite = _make_tiny_three_model_suite(seed=8301, dropout=0.0)
    bias_keys = (
        "tr_final_layer.layers.3.bias",
        "tr_final_layer.layers.3.bias",
        "confidence_predictor.layers.8.bias",
    )

    for (model, inp, expected_key), bias_key in zip(suite, bias_keys, strict=True):
        model.eval()
        out_before = model.compiled_forward(inp)
        if isinstance(out_before, tuple):
            mx.eval(*out_before)
            before_arr = np.asarray(out_before[0]).copy()
        else:
            mx.eval(out_before)
            before_arr = np.asarray(out_before).copy()

        assert list(model._compiled_cache.keys()) == [expected_key]
        cached_fn_before = model._compiled_cache[expected_key]

        # 1. model.update() MUST NOT clear _compiled_cache, and live weights take effect immediately
        params_map = dict(tree_flatten(model.parameters()))
        shifted_bias = params_map[bias_key] + mx.array(2.5, dtype=mx.float32)
        model.update(tree_unflatten([(bias_key, shifted_bias)]))
        assert list(model._compiled_cache.keys()) == [expected_key]
        assert model._compiled_cache[expected_key] is cached_fn_before

        out_after_c = model.compiled_forward(inp)
        out_after_e = model(inp)
        if isinstance(out_after_c, tuple):
            mx.eval(*out_after_c, *out_after_e)
            after_c = np.asarray(out_after_c[0])
            after_e = np.asarray(out_after_e[0])
        else:
            mx.eval(out_after_c, out_after_e)
            after_c = np.asarray(out_after_c)
            after_e = np.asarray(out_after_e)
        np.testing.assert_allclose(after_c, after_e, atol=1e-5, rtol=1e-5)
        assert not np.allclose(after_c, before_arr)

        # 2. load_weights() clears _compiled_cache
        model.load_weights(tree_flatten(model.parameters()), strict=True)
        assert len(model._compiled_cache) == 0

        # 3. train() clears _compiled_cache
        out_re = model.compiled_forward(inp)
        mx.eval(*(out_re if isinstance(out_re, tuple) else (out_re,)))
        assert len(model._compiled_cache) == 1
        model.train()
        assert len(model._compiled_cache) == 0

        # 4. eval() clears _compiled_cache
        model.eval()
        out_re = model.compiled_forward(inp)
        mx.eval(*(out_re if isinstance(out_re, tuple) else (out_re,)))
        assert len(model._compiled_cache) == 1
        model.eval()
        assert len(model._compiled_cache) == 0

        # 5. update_modules() clears _compiled_cache
        out_re = model.compiled_forward(inp)
        mx.eval(*(out_re if isinstance(out_re, tuple) else (out_re,)))
        assert len(model._compiled_cache) == 1
        model.update_modules({"lig_edge_embedding": model.lig_edge_embedding})
        assert len(model._compiled_cache) == 0

        # 6. set_dtype() clears _compiled_cache
        out_re = model.compiled_forward(inp)
        mx.eval(*(out_re if isinstance(out_re, tuple) else (out_re,)))
        assert len(model._compiled_cache) == 1
        model.set_dtype(mx.float32)
        assert len(model._compiled_cache) == 0


def test_score_readout_zero_vector_no_nan_guard():
    """Zero tr_pred / rot_pred readout vectors produce finite zeros (no 0/0 NaN) in eager & compiled."""
    (score_model, score_inp, _), (pocket_model, pocket_inp, _), _ = (
        _make_tiny_three_model_suite(seed=8401, dropout=0.0)
    )
    valid_b2_batch = mx.array([0, 0, 0, 0, 1, 1, 1, 1], dtype=mx.int32)

    for model, base_inp in ((score_model, score_inp), (pocket_model, pocket_inp)):
        # 1. Verify non-zero readout parity against direct formula pred / norm * mlp([norm, sigma])
        tr_nz, rot_nz, _, inter_nz = model(base_inp, return_intermediates=True)
        mx.eval(tr_nz, rot_nz, inter_nz["global_pred"])
        assert np.all(np.isfinite(np.asarray(tr_nz)))
        assert np.all(np.isfinite(np.asarray(rot_nz)))
        assert float(np.linalg.norm(np.asarray(tr_nz))) > 0.0
        assert float(np.linalg.norm(np.asarray(rot_nz))) > 0.0

        # 2. Zero out final_conv weights so global_pred is identically 0 -> tr_norm == rot_norm == 0
        zero_updates = [
            (k, mx.zeros_like(v))
            for k, v in tree_flatten(model.parameters())
            if k.startswith("final_conv.") and not k.endswith("running_var")
        ]
        model.update(tree_unflatten(zero_updates))
        model.eval()

        for inp in (base_inp, replace(base_inp, num_graphs=2, lig_batch=valid_b2_batch)):
            tr_e, rot_e, tor_e, inter_e = model(inp, return_intermediates=True)
            tr_c, rot_c, tor_c = model.compiled_forward(inp)
            mx.eval(tr_e, rot_e, tor_e, inter_e["global_pred"], tr_c, rot_c, tor_c)

            assert np.all(np.asarray(inter_e["global_pred"]) == 0.0)
            for arr in (tr_e, rot_e, tor_e, tr_c, rot_c, tor_c):
                assert np.all(np.isfinite(np.asarray(arr)))
            np.testing.assert_array_equal(np.asarray(tr_e), np.zeros_like(np.asarray(tr_e)))
            np.testing.assert_array_equal(np.asarray(rot_e), np.zeros_like(np.asarray(rot_e)))
            np.testing.assert_array_equal(np.asarray(tr_c), np.zeros_like(np.asarray(tr_c)))
            np.testing.assert_array_equal(np.asarray(rot_c), np.zeros_like(np.asarray(rot_c)))


def test_fixed_center_conv_false_heterogeneous_batch_indexing():
    """fixed_center_conv=False derives per-graph first-atom indices from lig_batch for heterogeneous sizes."""
    rng = np.random.default_rng(8501)
    lm_dim = 8
    atoms_per_res = 2
    lig_sizes = (3, 5, 2)  # Heterogeneous ligand sizes (sum=10, first indices [0, 3, 8])
    rec_sizes = (8, 10, 9)
    rot_counts = (1, 2, 1)

    single_graphs: list[dict[str, np.ndarray]] = []
    for n_lig_g, n_rec_g, n_rot_g in zip(lig_sizes, rec_sizes, rot_counts, strict=True):
        g = _make_synthetic_score_graph(
            rng, n_lig=n_lig_g, n_rec=n_rec_g, n_rot=n_rot_g, lm_dim=lm_dim
        )
        n_atom_g = n_rec_g * atoms_per_res
        atom_x_g = np.stack(
            [rng.integers(0, d, size=(n_atom_g,)) for d in (38, 119, 23, 38)], axis=1
        ).astype(np.float32)
        atom_to_res = np.repeat(np.arange(n_rec_g, dtype=np.int64), atoms_per_res)
        atom_pos_g = (
            g["rec_pos"][atom_to_res]
            + rng.normal(loc=0.0, scale=0.8, size=(n_atom_g, 3)).astype(np.float32)
        )
        atom_rows = np.repeat(np.arange(n_atom_g, dtype=np.int64), 2)
        atom_cols = np.concatenate(
            [
                np.stack([(i + 1) % n_atom_g, (i + 2) % n_atom_g]).astype(np.int64)
                for i in range(n_atom_g)
            ]
        )
        g["atom_x"] = atom_x_g
        g["atom_pos"] = atom_pos_g
        g["atom_edge_index"] = np.stack([atom_rows, atom_cols], axis=0)
        g["ar_edge_index"] = np.stack([np.arange(n_atom_g, dtype=np.int64), atom_to_res], axis=0)
        g["la_edge_index"] = np.stack(
            [
                np.arange(n_lig_g, dtype=np.int64),
                np.arange(n_lig_g, dtype=np.int64) % n_atom_g,
            ],
            axis=0,
        )
        single_graphs.append(g)

    # Collate the 3 disjoint heterogeneous graphs manually
    lig_off = rec_off = atom_off = tor_off = 0
    batch_ids: list[np.ndarray] = []
    lig_ei_p, rec_ei_p, atom_ei_p, lr_ei_p, la_ei_p, ar_ei_p = [], [], [], [], [], []
    tor_b_p, tor_ei_p = [], []
    for b_idx, g in enumerate(single_graphs):
        n_l = int(g["lig_pos"].shape[0])
        n_r = int(g["rec_pos"].shape[0])
        n_a = int(g["atom_pos"].shape[0])
        n_k = int(g["tor_bonds"].shape[1])
        batch_ids.append(np.full((n_l,), b_idx, dtype=np.int32))
        lig_ei_p.append(g["lig_edge_index"] + lig_off)
        rec_ei_p.append(g["rec_edge_index"] + rec_off)
        atom_ei_p.append(g["atom_edge_index"] + atom_off)
        lr_ei_p.append(np.stack([g["lr_edge_index"][0] + lig_off, g["lr_edge_index"][1] + rec_off]))
        la_ei_p.append(np.stack([g["la_edge_index"][0] + lig_off, g["la_edge_index"][1] + atom_off]))
        ar_ei_p.append(np.stack([g["ar_edge_index"][0] + atom_off, g["ar_edge_index"][1] + rec_off]))
        tor_b_p.append(g["tor_bonds"] + lig_off)
        tor_ei_p.append(
            np.stack([g["tor_edge_index"][0] + tor_off, g["tor_edge_index"][1] + lig_off])
        )
        lig_off += n_l
        rec_off += n_r
        atom_off += n_a
        tor_off += n_k

    lig_batch_mx = mx.array(np.concatenate(batch_ids, axis=0))

    score_model = DiffDockScoreModel(
        ns=8,
        nv=2,
        num_conv_layers=1,
        num_prot_emb_layers=1,
        sh_lmax=1,
        sigma_embed_dim=8,
        distance_embed_dim=8,
        cross_distance_embed_dim=8,
        lm_embedding_dim=lm_dim,
        dropout=0.0,
        fixed_center_conv=False,
    )
    _randomize_model_for_eval(score_model, seed=8502)

    pocket_model = DiffDockAllAtomScoreModel(
        ns=8,
        nv=2,
        num_conv_layers=1,
        sh_lmax=1,
        sigma_embed_dim=8,
        distance_embed_dim=8,
        cross_distance_embed_dim=8,
        lm_embedding_type="esm",
        lm_embedding_dim=lm_dim,
        dropout=0.0,
        fixed_center_conv=False,
    )
    _randomize_model_for_eval(pocket_model, seed=8503)

    # 1. DiffDockScoreModel heterogeneous batch vs individual single-graph runs
    single_score_outs = []
    for g in single_graphs:
        inp_1 = prepare_score_inputs(
            lig_x=g["lig_x"],
            lig_pos=g["lig_pos"],
            rec_x=g["rec_x"],
            rec_pos=g["rec_pos"],
            lig_edge_index=g["lig_edge_index"],
            lig_edge_attr=g["lig_edge_attr"],
            rec_edge_index=g["rec_edge_index"],
            lr_edge_index=g["lr_edge_index"],
            tor_bonds=g["tor_bonds"],
            tor_edge_index=g["tor_edge_index"],
            t_tr=0.4,
            t_rot=0.4,
            t_tor=0.4,
            tr_sigma=1.2,
            so3_score_norm=0.9,
            torus_score_norm=0.7,
        )
        tr_1, rot_1, tor_1, inter_1 = score_model(inp_1, return_intermediates=True)
        mx.eval(tr_1, rot_1, tor_1, inter_1["global_pred"])
        single_score_outs.append((tr_1, rot_1, tor_1, inter_1["global_pred"]))

    batch_score_inp = prepare_score_inputs(
        lig_x=np.concatenate([g["lig_x"] for g in single_graphs], axis=0),
        lig_pos=np.concatenate([g["lig_pos"] for g in single_graphs], axis=0),
        rec_x=np.concatenate([g["rec_x"] for g in single_graphs], axis=0),
        rec_pos=np.concatenate([g["rec_pos"] for g in single_graphs], axis=0),
        lig_edge_index=np.concatenate(lig_ei_p, axis=1),
        lig_edge_attr=np.concatenate([g["lig_edge_attr"] for g in single_graphs], axis=0),
        rec_edge_index=np.concatenate(rec_ei_p, axis=1),
        lr_edge_index=np.concatenate(lr_ei_p, axis=1),
        tor_bonds=np.concatenate(tor_b_p, axis=1),
        tor_edge_index=np.concatenate(tor_ei_p, axis=1),
        t_tr=0.4,
        t_rot=0.4,
        t_tor=0.4,
        tr_sigma=1.2,
        so3_score_norm=0.9,
        torus_score_norm=0.7,
        num_graphs=len(single_graphs),
        lig_batch=lig_batch_mx,
    )
    tr_be, rot_be, tor_be, inter_be = score_model(batch_score_inp, return_intermediates=True)
    tr_bc, rot_bc, tor_bc = score_model.compiled_forward(batch_score_inp)
    mx.eval(tr_be, rot_be, tor_be, inter_be["global_pred"], tr_bc, rot_bc, tor_bc)

    exp_tr = np.concatenate([np.asarray(x[0]) for x in single_score_outs], axis=0)
    exp_rot = np.concatenate([np.asarray(x[1]) for x in single_score_outs], axis=0)
    exp_tor = np.concatenate([np.asarray(x[2]) for x in single_score_outs], axis=0)
    exp_gp = np.concatenate([np.asarray(x[3]) for x in single_score_outs], axis=0)
    np.testing.assert_allclose(np.asarray(inter_be["global_pred"]), exp_gp, atol=1e-5, rtol=1e-5)
    np.testing.assert_allclose(np.asarray(tr_be), exp_tr, atol=1e-5, rtol=1e-5)
    np.testing.assert_allclose(np.asarray(rot_be), exp_rot, atol=1e-5, rtol=1e-5)
    np.testing.assert_allclose(np.asarray(tor_be), exp_tor, atol=1e-5, rtol=1e-5)
    np.testing.assert_allclose(np.asarray(tr_bc), exp_tr, atol=1e-5, rtol=1e-5)
    np.testing.assert_allclose(np.asarray(rot_bc), exp_rot, atol=1e-5, rtol=1e-5)
    np.testing.assert_allclose(np.asarray(tor_bc), exp_tor, atol=1e-5, rtol=1e-5)

    # 2. DiffDockAllAtomScoreModel heterogeneous batch vs individual single-graph runs
    single_pocket_outs = []
    for g in single_graphs:
        inp_1 = prepare_all_atom_score_inputs(
            lig_x=g["lig_x"],
            lig_pos=g["lig_pos"],
            rec_x=g["rec_x"],
            rec_pos=g["rec_pos"],
            atom_x=g["atom_x"],
            atom_pos=g["atom_pos"],
            lig_edge_index=g["lig_edge_index"],
            lig_edge_attr=g["lig_edge_attr"],
            rec_edge_index=g["rec_edge_index"],
            atom_edge_index=g["atom_edge_index"],
            lr_edge_index=g["lr_edge_index"],
            la_edge_index=g["la_edge_index"],
            ar_edge_index=g["ar_edge_index"],
            tor_bonds=g["tor_bonds"],
            tor_edge_index=g["tor_edge_index"],
            t_tr=0.4,
            tr_sigma=1.2,
            so3_score_norm=0.9,
            torus_score_norm=0.7,
        )
        tr_1, rot_1, tor_1, inter_1 = pocket_model(inp_1, return_intermediates=True)
        mx.eval(tr_1, rot_1, tor_1, inter_1["global_pred"])
        single_pocket_outs.append((tr_1, rot_1, tor_1, inter_1["global_pred"]))

    batch_pocket_inp = prepare_all_atom_score_inputs(
        lig_x=np.concatenate([g["lig_x"] for g in single_graphs], axis=0),
        lig_pos=np.concatenate([g["lig_pos"] for g in single_graphs], axis=0),
        rec_x=np.concatenate([g["rec_x"] for g in single_graphs], axis=0),
        rec_pos=np.concatenate([g["rec_pos"] for g in single_graphs], axis=0),
        atom_x=np.concatenate([g["atom_x"] for g in single_graphs], axis=0),
        atom_pos=np.concatenate([g["atom_pos"] for g in single_graphs], axis=0),
        lig_edge_index=np.concatenate(lig_ei_p, axis=1),
        lig_edge_attr=np.concatenate([g["lig_edge_attr"] for g in single_graphs], axis=0),
        rec_edge_index=np.concatenate(rec_ei_p, axis=1),
        atom_edge_index=np.concatenate(atom_ei_p, axis=1),
        lr_edge_index=np.concatenate(lr_ei_p, axis=1),
        la_edge_index=np.concatenate(la_ei_p, axis=1),
        ar_edge_index=np.concatenate(ar_ei_p, axis=1),
        tor_bonds=np.concatenate(tor_b_p, axis=1),
        tor_edge_index=np.concatenate(tor_ei_p, axis=1),
        t_tr=0.4,
        tr_sigma=1.2,
        so3_score_norm=0.9,
        torus_score_norm=0.7,
        num_graphs=len(single_graphs),
        lig_batch=lig_batch_mx,
    )
    ptr_be, prot_be, ptor_be, pinter_be = pocket_model(
        batch_pocket_inp, return_intermediates=True
    )
    ptr_bc, prot_bc, ptor_bc = pocket_model.compiled_forward(batch_pocket_inp)
    mx.eval(ptr_be, prot_be, ptor_be, pinter_be["global_pred"], ptr_bc, prot_bc, ptor_bc)

    pexp_tr = np.concatenate([np.asarray(x[0]) for x in single_pocket_outs], axis=0)
    pexp_rot = np.concatenate([np.asarray(x[1]) for x in single_pocket_outs], axis=0)
    pexp_tor = np.concatenate([np.asarray(x[2]) for x in single_pocket_outs], axis=0)
    pexp_gp = np.concatenate([np.asarray(x[3]) for x in single_pocket_outs], axis=0)
    np.testing.assert_allclose(np.asarray(pinter_be["global_pred"]), pexp_gp, atol=1e-5, rtol=1e-5)
    np.testing.assert_allclose(np.asarray(ptr_be), pexp_tr, atol=1e-5, rtol=1e-5)
    np.testing.assert_allclose(np.asarray(prot_be), pexp_rot, atol=1e-5, rtol=1e-5)
    np.testing.assert_allclose(np.asarray(ptor_be), pexp_tor, atol=1e-5, rtol=1e-5)
    np.testing.assert_allclose(np.asarray(ptr_bc), pexp_tr, atol=1e-5, rtol=1e-5)
    np.testing.assert_allclose(np.asarray(prot_bc), pexp_rot, atol=1e-5, rtol=1e-5)
    np.testing.assert_allclose(np.asarray(ptor_bc), pexp_tor, atol=1e-5, rtol=1e-5)


@pytest.mark.parametrize("bad_layers", [0, -1])
def test_num_conv_layers_lt_one_raises_value_error(bad_layers: int):
    """All 3 models reject num_conv_layers < 1 with ValueError in __init__ and from_config."""
    base_cfg: dict[str, Any] = {
        "ns": 8,
        "nv": 2,
        "num_conv_layers": bad_layers,
        "sh_lmax": 1,
        "sigma_embed_dim": 8,
        "distance_embed_dim": 8,
        "cross_distance_embed_dim": 8,
        "dropout": 0.0,
    }
    for model_cls in (DiffDockScoreModel, DiffDockAllAtomScoreModel, DiffDockConfidenceModel):
        with pytest.raises(ValueError, match="num_conv_layers must be >= 1"):
            model_cls(**base_cfg)
        with pytest.raises(ValueError, match="num_conv_layers must be >= 1"):
            model_cls.from_config(base_cfg)


def test_local_blind_and_pocket_models_strict_key_parity():
    """Local blind and pocket checkpoints load strict=True with 1-to-1 safetensors key parity."""
    models_root = REPO_ROOT / "models"
    specs = [
        (models_root / "score_model", DiffDockScoreModel, 331, 11),
        (models_root / "confidence_model", DiffDockConfidenceModel, 427, 45),
        (models_root / "pocket" / "score_model", DiffDockAllAtomScoreModel, 517, 54),
        (models_root / "pocket" / "confidence_model", DiffDockConfidenceModel, 427, 45),
    ]
    present = [s for s in specs if (s[0] / "model.safetensors").is_file()]
    if not present:
        pytest.skip("No local blind or pocket checkpoints present under ./models/.")

    for model_dir, expected_cls, exp_tensors, exp_conv_len in present:
        model, _ = load_single_model(model_dir, expected_cls, strict=True)
        assert isinstance(model, expected_cls)
        assert not model.training
        assert len(model.conv_layers) == exp_conv_len

        model_params = dict(tree_flatten(model.parameters()))
        disk_weights = mx.load(str(model_dir / "model.safetensors"))
        assert isinstance(disk_weights, dict)
        assert len(model_params) == exp_tensors
        assert set(model_params.keys()) == set(disk_weights.keys())
        for k, arr in model_params.items():
            assert arr.shape == disk_weights[k].shape

        if expected_cls in (DiffDockScoreModel, DiffDockAllAtomScoreModel):
            assert model.lig_max_radius == 5.0
        if model_dir == models_root / "confidence_model":
            assert model.skip_bn_if_empty is False
            assert model.rec_node_embedding.lm_embedding_dim == 1280
            assert hasattr(model.rec_node_embedding, "lm_embedding_layer")
        elif model_dir == models_root / "pocket" / "confidence_model":
            assert model.skip_bn_if_empty is True
            assert model.faster is True


def test_nn_weights_exports_public_hf_helpers_and_lazy_imports(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify weights.__all__, public HF helpers, nn/convert export hygiene, and zero eager mlx."""
    import diffdock_mlx.convert as convert_mod
    import diffdock_mlx.nn as nn_pkg
    import diffdock_mlx.nn.equivariant as equivariant_mod
    import diffdock_mlx.nn.weights as weights_mod

    # 1. Subprocess check: importing diffdock_mlx.nn & diffdock_mlx.nn.weights loads zero mlx/torch
    lazy_probe = (
        "import sys\n"
        "import diffdock_mlx.nn as nn_pkg\n"
        "import diffdock_mlx.nn.weights as weights_mod\n"
        "assert weights_mod.__all__\n"
        "for sym in weights_mod.__all__:\n"
        "    assert getattr(weights_mod, sym) is not None\n"
        "for sym in (\n"
        "    'DEFAULT_HF_REVISION', 'is_offline_mode', 'is_esm2_model_dir',\n"
        "    'repo_id_slug', 'resolve_download_dir', 'resolve_esm2_model_dir',\n"
        "):\n"
        "    assert getattr(nn_pkg, sym) is getattr(weights_mod, sym)\n"
        "forbidden = ('mlx', 'mlx.core', 'torch', 'fair_esm', 'esm')\n"
        "loaded = [m for m in forbidden if m in sys.modules]\n"
        "assert not loaded, f'Unexpected eager imports: {loaded}'\n"
    )
    proc = subprocess.run(
        [sys.executable, "-c", lazy_probe],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"Lazy import check failed:\n{proc.stderr}"

    # 2. weights.__all__ completeness & resolution
    expected_weights_exports = {
        "DEFAULT_DOWNLOAD_DIR",
        "DEFAULT_HF_REPO_ID",
        "DEFAULT_HF_REVISION",
        "DOWNLOAD_DIR_ENV_VAR",
        "HF_REPO_ENV_VAR",
        "HF_REVISION_ENV_VAR",
        "is_esm2_model_dir",
        "is_offline_mode",
        "load_model_parameters",
        "load_score_and_confidence_models",
        "load_single_model",
        "repo_id_slug",
        "resolve_download_dir",
        "resolve_esm2_model_dir",
        "resolve_model_dirs",
    }
    assert expected_weights_exports.issubset(set(weights_mod.__all__))
    for sym in weights_mod.__all__:
        assert getattr(weights_mod, sym) is not None

    # 3. Public HF helper behavior
    monkeypatch.delenv("HF_HUB_OFFLINE", raising=False)
    assert weights_mod.is_offline_mode() is False
    for truthy in ("1", "true", "YES", " True "):
        monkeypatch.setenv("HF_HUB_OFFLINE", truthy)
        assert weights_mod.is_offline_mode() is True
    for falsy in ("", "0", "false", "no"):
        monkeypatch.setenv("HF_HUB_OFFLINE", falsy)
        assert weights_mod.is_offline_mode() is False

    esm_dir = tmp_path / "esm2_bundle"
    assert weights_mod.is_esm2_model_dir(esm_dir) is False
    esm_dir.mkdir()
    (esm_dir / "config.json").write_text("{}", encoding="utf-8")
    (esm_dir / "vocab.txt").write_text("<cls>\n", encoding="utf-8")
    assert weights_mod.is_esm2_model_dir(esm_dir) is False
    (esm_dir / "model.safetensors").write_bytes(b"stub")
    assert weights_mod.is_esm2_model_dir(esm_dir) is True
    assert weights_mod.is_esm2_model_dir(str(esm_dir)) is True

    assert weights_mod.repo_id_slug("facebook/esm2_t33_650M_UR50D") == (
        "facebook__esm2_t33_650M_UR50D"
    )
    assert weights_mod.repo_id_slug("  refs/pr/42  ") == "refs__pr__42"
    assert ".." not in weights_mod.repo_id_slug("org/a..b")
    for bad_repo in ("", "   ", "...", "---"):
        with pytest.raises(ValueError, match="Invalid Hugging Face repo ID"):
            weights_mod.repo_id_slug(bad_repo)

    # 4. nn.__all__ / _LAZY_EXPORTS sync & convert.__all__ trim (keeping underlying functions intact)
    assert set(nn_pkg.__all__) == set(nn_pkg._LAZY_EXPORTS.keys())
    for required_nn_sym in (
        "FasterTensorProduct",
        "DEFAULT_HF_REVISION",
        "load_single_model",
        "resolve_download_dir",
        "resolve_esm2_model_dir",
        "is_offline_mode",
        "is_esm2_model_dir",
        "repo_id_slug",
    ):
        assert required_nn_sym in nn_pkg.__all__
        assert getattr(nn_pkg, required_nn_sym) is not None
    assert nn_pkg.FasterTensorProduct is equivariant_mod.FasterTensorProduct
    for excluded_nn_sym in (
        "ScoreNormOverride",
        "sinusoidal_embedding",
        "make_fc_block",
        "make_fully_connected_tp",
    ):
        assert excluded_nn_sym not in nn_pkg.__all__
    for kept_equiv_sym in ("sinusoidal_embedding", "make_fc_block", "make_fully_connected_tp"):
        assert callable(getattr(equivariant_mod, kept_equiv_sym))

    for trimmed_convert_sym in ("extract_state_dict", "is_stripped_pt_buffer", "remap_state_dict"):
        assert trimmed_convert_sym not in convert_mod.__all__
        assert callable(getattr(convert_mod, trimmed_convert_sym))
