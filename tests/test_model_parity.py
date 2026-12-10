"""Architecture, parameter-count, caching, SO(3) equivariance, mx.compile, and weights tests.

Pure-MLX checks run unconditionally in ``.venv`` (zero PyTorch); optional checkpoint
conversion tests marked ``@pytest.mark.pytorch`` verify the ``[convert]`` extra.
"""

from __future__ import annotations

import importlib.util
import json
import pickle
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import mlx.core as mx
import numpy as np
import pytest
import yaml
from e3nn_mlx import o3
from mlx.utils import tree_flatten

from diffdock_mlx.cli import build_arg_parser
from diffdock_mlx.config import load_inference_config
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
from diffdock_mlx.nn.score_model import (
    DiffDockScoreModel,
    prepare_score_inputs,
    prepare_score_inputs_batch,
    prepare_score_inputs_from_graph,
)
from diffdock_mlx.nn.weights import (
    DEFAULT_DOWNLOAD_DIR,
    DEFAULT_HF_REPO_ID,
    DOWNLOAD_DIR_ENV_VAR,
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

    # 5. HF_HUB_OFFLINE=1 forwards local_files_only=True and default local_dir="models"
    captured.clear()
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    resolved = resolve_model_dirs({"hf_repo_id": "org/diffdock-l-mlx", "hf_revision": "v1.1"})
    assert resolved == (s_bundle, c_bundle)
    assert captured["repo_id"] == "org/diffdock-l-mlx"
    assert captured["revision"] == "v1.1"
    assert captured["local_files_only"] is True
    assert captured["local_dir"] == str(DEFAULT_DOWNLOAD_DIR)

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
    assert resolve_model_dirs(
        {"download_dir": str(fresh_dl), "hf_repo_id": "org/diffdock-l-mlx"}
    ) == (fresh_dl / "score_model", fresh_dl / "confidence_model")
    assert calls[-1]["local_dir"] == str(fresh_dl)

    fresh_score_only = tmp_path / "fresh_score_only"
    assert resolve_model_dirs(
        {"download_dir": str(fresh_score_only), "hf_repo_id": "org/diffdock-l-mlx"},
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


@pytest.mark.pytorch
def test_convert_synthetic_checkpoints_pytorch(tmp_path: Path):
    """Standalone diffdock-mlx-convert converts tiny synthetic .pt (raw + EMA wrapped) with weights_only=True."""
    torch = pytest.importorskip("torch")
    rng = np.random.default_rng(7001)

    def _build_synthetic_pt_state(
        model, *, include_tor_buffer: bool
    ) -> tuple[dict[str, Any], list[Any], dict[str, np.ndarray], dict[str, np.ndarray]]:
        raw_pt: dict[str, Any] = {}
        ema_shadow: list[Any] = []
        raw_expected: dict[str, np.ndarray] = {}
        ema_expected: dict[str, np.ndarray] = {}

        for mlx_key, arr in tree_flatten(model.parameters()):
            pt_key = mlx_key.replace(".layers.", ".")
            assert pt_key_to_mlx_key(pt_key) == mlx_key
            if mlx_key.endswith("running_var"):
                val = rng.uniform(0.5, 2.0, size=arr.shape).astype(np.float32)
            else:
                val = rng.normal(0.0, 0.2, size=arr.shape).astype(np.float32)
            raw_pt[pt_key] = torch.from_numpy(val.copy())
            raw_expected[mlx_key] = val

            if mlx_key.endswith((".running_mean", ".running_var")):
                ema_expected[mlx_key] = val
                if mlx_key.endswith(".running_mean"):
                    raw_pt[pt_key.replace(".running_mean", ".num_batches_tracked")] = torch.tensor(
                        17, dtype=torch.int64
                    )
            else:
                shifted = (val + 0.5).astype(np.float32)
                ema_shadow.append(torch.from_numpy(shifted.copy()))
                ema_expected[mlx_key] = shifted

        # Inject PyTorch / e3nn non-parameter buffers that conversion must strip
        raw_pt["conv_layers.0.tp.weight"] = torch.empty(0, dtype=torch.float32)
        raw_pt["conv_layers.0.tp.output_mask"] = torch.ones(4, dtype=torch.float32)
        raw_pt["conv_layers.0.tp._compiled_main_left_right.w3j"] = torch.zeros(
            1, dtype=torch.float32
        )
        raw_pt["lig_distance_expansion.offset"] = torch.linspace(0.0, 5.0, 8, dtype=torch.float32)
        if include_tor_buffer:
            raw_pt["final_tp_tor._compiled_main_left_right.w3j"] = torch.zeros(
                1, dtype=torch.float32
            )
        return raw_pt, ema_shadow, raw_expected, ema_expected

    # 1. Tiny synthetic score model: raw state_dict + wrapped last_model.pt (EMA vs --no-ema)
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
    raw_pt, ema_shadow, raw_exp, ema_exp = _build_synthetic_pt_state(
        tiny_score, include_tor_buffer=True
    )

    score_yml = tmp_path / "score_params.yml"
    score_yml.write_text(yaml.safe_dump(score_cfg), encoding="utf-8")

    # 1a. Raw state_dict via CLI (safe weights_only=True)
    raw_ckpt = tmp_path / "best_score.pt"
    torch.save(raw_pt, raw_ckpt)
    raw_out = tmp_path / "out_score_raw"
    convert_main(["--ckpt", str(raw_ckpt), "--config", str(score_yml), "--out", str(raw_out)])
    meta_raw = json.loads((raw_out / "manifest.json").read_text(encoding="utf-8"))
    assert meta_raw["role"] == "score"
    assert meta_raw["sha256"] == sha256_file(raw_out / "model.safetensors")
    reloaded_raw, _ = load_single_model(raw_out, DiffDockScoreModel, strict=True)
    for k, arr in tree_flatten(reloaded_raw.parameters()):
        np.testing.assert_allclose(np.asarray(arr), raw_exp[k], atol=1e-6)

    # 1b. Wrapped last_model.pt with ema_weights.shadow_params (default EMA vs --no-ema)
    wrapped_ckpt = tmp_path / "last_model.pt"
    torch.save(
        {
            "model": raw_pt,
            "ema_weights": {"decay": 0.999, "num_updates": 7, "shadow_params": ema_shadow},
        },
        wrapped_ckpt,
    )
    ema_out = tmp_path / "out_score_ema"
    convert_main(["--ckpt", str(wrapped_ckpt), "--config", str(score_yml), "--out", str(ema_out)])
    reloaded_ema, _ = load_single_model(ema_out, DiffDockScoreModel, strict=True)
    for k, arr in tree_flatten(reloaded_ema.parameters()):
        np.testing.assert_allclose(np.asarray(arr), ema_exp[k], atol=1e-6)

    no_ema_out = tmp_path / "out_score_no_ema"
    convert_main(
        [
            "--ckpt",
            str(wrapped_ckpt),
            "--config",
            str(score_yml),
            "--out",
            str(no_ema_out),
            "--no-ema",
        ]
    )
    reloaded_no_ema, _ = load_single_model(no_ema_out, DiffDockScoreModel, strict=True)
    for k, arr in tree_flatten(reloaded_no_ema.parameters()):
        np.testing.assert_allclose(np.asarray(arr), raw_exp[k], atol=1e-6)

    # 2. Tiny synthetic confidence model (omits use_old_atom_encoder -> OldAtomEncoder default)
    conf_cfg = {
        "all_atoms": True,
        "ns": 8,
        "nv": 2,
        "num_conv_layers": 1,
        "sh_lmax": 1,
        "sigma_embed_dim": 8,
        "distance_embed_dim": 8,
        "cross_distance_embed_dim": 8,
        "esm_embeddings_path": "dummy.pt",
        "rmsd_classification_cutoff": [2.0],
        "dropout": 0.0,
        "confidence_dropout": 0.0,
    }
    tiny_conf = DiffDockConfidenceModel.from_config(conf_cfg)
    conf_pt_state, _, conf_exp, _ = _build_synthetic_pt_state(tiny_conf, include_tor_buffer=False)
    conf_yml = tmp_path / "conf_params.yml"
    conf_yml.write_text(yaml.safe_dump(conf_cfg), encoding="utf-8")
    conf_ckpt = tmp_path / "best_conf.pt"
    torch.save(conf_pt_state, conf_ckpt)
    conf_out = tmp_path / "out_conf"
    convert_main(["--ckpt", str(conf_ckpt), "--config", str(conf_yml), "--out", str(conf_out)])
    meta_conf = json.loads((conf_out / "manifest.json").read_text(encoding="utf-8"))
    assert meta_conf["role"] == "confidence"
    reloaded_conf, _ = load_single_model(conf_out, DiffDockConfidenceModel, strict=True)
    for k, arr in tree_flatten(reloaded_conf.parameters()):
        np.testing.assert_allclose(np.asarray(arr), conf_exp[k], atol=1e-6)

    # 3. Safe weights_only=True rejects pickled non-tensor arbitrary objects by default
    unsafe_ckpt = tmp_path / "unsafe.pt"
    torch.save({"bad": Path("unsafe")}, unsafe_ckpt)
    with pytest.raises((pickle.UnpicklingError, RuntimeError)):
        convert_single_checkpoint(
            unsafe_ckpt, score_yml, tmp_path / "out_unsafe", allow_unsafe_pickle=False
        )
