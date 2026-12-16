"""Comprehensive DiffDock-Pocket / RLDiff unit, architecture, and Metal GPU E2E tests.

All tests run purely in ``.venv`` with ZERO PyTorch. Live Metal GPU E2E tests are marked
``@pytest.mark.slow`` and auto-skip cleanly when neither ``models/pocket/`` nor
``converted_models/pocket/`` is present.
"""

from __future__ import annotations

import ast
import csv
import math
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
import yaml
from rdkit import Chem
from rdkit.Chem import AllChem

try:
    import mlx.core as mx
    from e3nn_mlx import o3
    from mlx.utils import tree_flatten

    _HAS_MLX = True
except ImportError:  # pragma: no cover - PyTorch-only [convert] environment
    mx = None  # type: ignore[assignment]
    o3 = None  # type: ignore[assignment]
    tree_flatten = None  # type: ignore[assignment]
    _HAS_MLX = False

from diffdock_mlx.config import (
    POCKET_DEFAULT_INFERENCE_ARGS,
    VALID_DOCKING_TYPES,
    ModelConfig,
    load_inference_config,
    load_model_config,
)
from diffdock_mlx.convert import (
    _validate_supported_config,
    _write_sanitized_model_config,
    detect_model_role,
    sanitize_yaml_data,
)
from diffdock_mlx.io.sdf import (
    BatchResultsCSVWriter,
    PoseResult,
    load_batch_csv,
    load_batch_dataframe,
)

if _HAS_MLX:
    from diffdock_mlx.featurization import (
        build_all_atom_score_graph,
        build_receptor_graph,
        crop_receptor_to_pocket,
        extract_ref_ligand_xyz,
        parse_receptor_pdb,
        prepare_ligand_conformer,
        resolve_pocket_center,
    )
    from diffdock_mlx.featurization.protein import ReceptorData

REPO_ROOT = Path(__file__).resolve().parents[1]
CONVERTED_POCKET_DIR = (
    REPO_ROOT / "models" / "pocket"
    if (REPO_ROOT / "models" / "pocket" / "score_model" / "model.safetensors").is_file()
    else REPO_ROOT / "converted_models" / "pocket"
)
PDB_6MOA = REPO_ROOT / "tutorial" / "data" / "6moa_protein_processed.pdb"
LIG_6MOA = REPO_ROOT / "tutorial" / "data" / "6moa_ligand.sdf"

requires_mlx = pytest.mark.skipif(not _HAS_MLX, reason="Requires MLX runtime environment")

# Official OPIG RLDiff / DiffDock-Pocket hyperparameters for self-contained unit tests
_FALLBACK_POCKET_SCORE_PARAMS: dict[str, Any] = {
    "all_atoms": True,
    "asyncronous_noise_schedule": False,
    "atom_max_neighbors": 8,
    "atom_radius": 5.0,
    "c_alpha_max_neighbors": 24,
    "cross_distance_embed_dim": 64,
    "cross_max_distance": 80.0,
    "distance_embed_dim": 64,
    "dropout": 0.1,
    "dynamic_max_cross": True,
    "embedding_scale": 1000.0,
    "embedding_type": "sinusoidal",
    "esm_embeddings_path": "data/esm2_3billion_embeddings.pt",
    "flexible_sidechains": False,
    "include_miscellaneous_atoms": True,
    "knn_only_graph": True,
    "max_radius": 5.0,
    "no_aminoacid_identities": False,
    "no_batch_norm": False,
    "no_torsion": False,
    "norm_by_sigma": False,
    "not_fixed_center_conv": False,
    "ns": 60,
    "num_conv_layers": 6,
    "nv": 10,
    "odd_parity": False,
    "pocket_buffer": 10.0,
    "pocket_cutoff": 5.0,
    "pocket_reduction": True,
    "rec_distance_expansion_max": 30.0,
    "receptor_radius": 15.0,
    "rot_sigma_max": 1.55,
    "rot_sigma_min": 0.03,
    "scale_by_sigma": True,
    "separate_noise_schedule": False,
    "sh_lmax": 1,
    "sigma_embed_dim": 64,
    "smooth_edges": False,
    "tor_sigma_max": 3.14,
    "tor_sigma_min": 0.0314,
    "tr_sigma_max": 5.0,
    "tr_sigma_min": 0.1,
    "use_old_atom_encoder": False,
    "use_second_order_repr": False,
}

_FALLBACK_POCKET_CONF_PARAMS: dict[str, Any] = {
    "affinity_prediction": False,
    "all_atoms": True,
    "atom_max_neighbors": 8,
    "atom_radius": 5.0,
    "c_alpha_max_neighbors": 24,
    "confidence_dropout": 0.0,
    "confidence_no_batchnorm": False,
    "cross_distance_embed_dim": 32,
    "cross_max_distance": 80.0,
    "distance_embed_dim": 32,
    "dropout": 0.1,
    "dynamic_max_cross": True,
    "embedding_scale": 10000.0,
    "embedding_type": "sinusoidal",
    "esm_embeddings_path": "data/esm2_3billion_embeddings.pt",
    "flexible_sidechains": True,
    "max_radius": 5.0,
    "no_batch_norm": False,
    "ns": 24,
    "num_conv_layers": 5,
    "nv": 6,
    "parallel": 1,
    "rec_distance_expansion_max": 30.0,
    "receptor_radius": 15.0,
    "rmsd_classification_cutoff": 2.0,
    "sc_rmsd_classification_cutoff": 1.0,
    "separate_noise_schedule": False,
    "sh_lmax": 1,
    "sigma_embed_dim": 32,
    "use_second_order_repr": False,
}

_FALLBACK_BLIND_SCORE_PARAMS: dict[str, Any] = {
    "all_atoms": False,
    "cross_distance_embed_dim": 8,
    "cross_max_distance": 80.0,
    "distance_embed_dim": 8,
    "dropout": 0.0,
    "embed_also_ligand": True,
    "lm_embedding_dim": 8,
    "ns": 8,
    "num_conv_layers": 1,
    "num_prot_emb_layers": 1,
    "nv": 2,
    "reduce_pseudoscalars": True,
    "sh_lmax": 1,
    "sigma_embed_dim": 8,
}


# ---------------------------------------------------------------------------
# Shared test helpers
# ---------------------------------------------------------------------------


def _randomize_model_for_eval(model: Any, seed: int) -> None:
    """Populate realistic non-trivial weights + BN running stats and switch to ``eval()``."""
    rng = np.random.default_rng(seed)
    updates: list[tuple[str, Any]] = []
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


def _random_so3_matrix(rng: np.random.Generator) -> np.ndarray:
    a, b, c = rng.uniform(0.0, 2.0 * np.pi, size=(3,))
    rot = np.asarray(
        o3.angles_to_matrix(mx.array(float(a)), mx.array(float(b)), mx.array(float(c))),
        dtype=np.float32,
    )
    assert np.isclose(np.linalg.det(rot), 1.0, atol=1e-5)
    return rot


def _make_synthetic_pocket_graph(
    rng: np.random.Generator,
    *,
    n_lig: int = 10,
    n_rec: int = 14,
    atoms_per_res: int = 4,
    n_rot: int = 3,
    lm_dim: int = 16,
    empty_la: bool = False,
) -> dict[str, np.ndarray]:
    """Construct a self-contained synthetic all-atom pocket graph for unit testing."""
    lig_dims = [119, 4, 12, 12, 8, 10, 6, 6, 2, 8, 2, 2, 2, 2, 2, 2]
    lig_x = np.stack(
        [rng.integers(0, d, size=(n_lig,)) for d in lig_dims], axis=1
    ).astype(np.float32)
    lig_pos = rng.normal(loc=0.0, scale=2.2, size=(n_lig, 3)).astype(np.float32)

    rec_aa = rng.integers(0, 20, size=(n_rec, 1)).astype(np.float32)
    rec_esm = rng.normal(loc=0.0, scale=0.2, size=(n_rec, lm_dim)).astype(np.float32)
    rec_x = np.concatenate([rec_aa, rec_esm], axis=1)
    rec_pos = rng.normal(loc=0.0, scale=6.0, size=(n_rec, 3)).astype(np.float32)

    n_atom = n_rec * atoms_per_res
    atom_dims = [38, 119, 23, 38]
    atom_x = np.stack(
        [rng.integers(0, d, size=(n_atom,)) for d in atom_dims], axis=1
    ).astype(np.float32)
    atom_to_res = np.repeat(np.arange(n_rec, dtype=np.int64), atoms_per_res)
    atom_pos = (
        rec_pos[atom_to_res]
        + rng.normal(loc=0.0, scale=1.0, size=(n_atom, 3)).astype(np.float32)
    )

    cov_u = np.arange(n_lig - 1, dtype=np.int64)
    cov_v = np.arange(1, n_lig, dtype=np.int64)
    lig_ei = np.stack(
        [np.concatenate([cov_u, cov_v]), np.concatenate([cov_v, cov_u])], axis=0
    )
    lig_ea = np.zeros((lig_ei.shape[1], 4), dtype=np.float32)
    lig_ea[:, 0] = 1.0

    rec_rows, rec_cols = [], []
    for i in range(n_rec):
        d = np.linalg.norm(rec_pos - rec_pos[i], axis=-1)
        d[i] = np.inf
        nbrs = np.argsort(d)[: min(6, n_rec - 1)]
        rec_rows.append(np.full((nbrs.size,), i, dtype=np.int64))
        rec_cols.append(nbrs)
    rec_ei = np.stack([np.concatenate(rec_rows), np.concatenate(rec_cols)], axis=0)

    a_rows, a_cols = [], []
    for i in range(n_atom):
        d = np.linalg.norm(atom_pos - atom_pos[i], axis=-1)
        d[i] = np.inf
        nbrs = np.argsort(d)[:4]
        a_rows.append(np.full((4,), i, dtype=np.int64))
        a_cols.append(nbrs)
    atom_ei = np.stack([np.concatenate(a_rows), np.concatenate(a_cols)], axis=0)

    ar_ei = np.stack([np.arange(n_atom, dtype=np.int64), atom_to_res], axis=0)

    lr_rows, lr_cols = [], []
    for i in range(n_lig):
        d = np.linalg.norm(rec_pos - lig_pos[i], axis=-1)
        nbrs = np.where(d < 15.0)[0]
        if nbrs.size == 0:
            nbrs = np.argsort(d)[:4]
        lr_rows.append(np.full((nbrs.size,), i, dtype=np.int64))
        lr_cols.append(nbrs)
    lr_ei = np.stack([np.concatenate(lr_rows), np.concatenate(lr_cols)], axis=0)

    if empty_la:
        la_ei = np.zeros((2, 0), dtype=np.int64)
    else:
        la_rows, la_cols = [], []
        for i in range(n_lig):
            d = np.linalg.norm(atom_pos - lig_pos[i], axis=-1)
            nbrs = np.where(d < 6.0)[0]
            if nbrs.size == 0:
                nbrs = np.argsort(d)[:3]
            la_rows.append(np.full((nbrs.size,), i, dtype=np.int64))
            la_cols.append(nbrs)
        la_ei = np.stack([np.concatenate(la_rows), np.concatenate(la_cols)], axis=0)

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
        "atom_x": atom_x,
        "atom_pos": atom_pos,
        "lig_edge_index": lig_ei,
        "lig_edge_attr": lig_ea,
        "rec_edge_index": rec_ei,
        "atom_edge_index": atom_ei,
        "lr_edge_index": lr_ei,
        "la_edge_index": la_ei,
        "ar_edge_index": ar_ei,
        "tor_bonds": tor_bonds,
        "tor_edge_index": tor_ei,
    }


def _create_synthetic_hetatm_pdb(src_pdb: Path, dst_pdb: Path) -> Path:
    """Append synthetic near/distant HETATM records + HOH water onto ``6moa`` PDB."""
    lines = src_pdb.read_text(encoding="utf-8").splitlines()
    body = [ln for ln in lines if not ln.startswith("END")]
    het_lines = [
        # Near-pocket water -> MUST be excluded
        "HETATM 9001  O   HOH A 901       8.040  62.700  -4.890  1.00 20.00           O  ",
        "TER    9002      HOH A 901                                                      ",
        # Near-pocket ZN ion on non-polymer chain Z -> MUST be kept
        "HETATM 9002 ZN    ZN Z 902       9.500  63.000  -5.000  1.00 20.00          ZN  ",
        # Near-pocket ATP fragment (P, O, C kept; H stripped)
        "HETATM 9003  PG  ATP Z 903       7.500  61.500  -3.500  1.00 20.00           P  ",
        "HETATM 9004  O1G ATP Z 903       7.100  60.200  -3.100  1.00 20.00           O  ",
        "HETATM 9005  C1' ATP Z 903       8.200  61.900  -2.200  1.00 20.00           C  ",
        "HETATM 9006  H1' ATP Z 903       8.800  62.600  -2.000  1.00 20.00           H  ",
        # Near-pocket CAD with element 'CD' -> mapped to 'C' and kept
        "HETATM 9007  CD  CAD Z 904       8.500  62.000  -4.000  1.00 20.00          CD  ",
        # Distant MG ion (> 30 A from pocket CAs) -> MUST be excluded by < 10 A cutoff
        "HETATM 9008 MG    MG Z 905      50.000  62.700  -4.890  1.00 20.00          MG  ",
        "END                                                                             ",
    ]
    dst_pdb.write_text("\n".join(body + het_lines) + "\n", encoding="utf-8")
    return dst_pdb


def _write_tiny_model_leaf(dst_dir: Path, params: dict[str, Any], model_cls: Any) -> Path:
    """Create a valid minimal MLX model leaf directory (``model.safetensors`` + YAML)."""
    from safetensors.numpy import save_file

    dst_dir.mkdir(parents=True, exist_ok=True)
    model = model_cls.from_config(params)
    arrays = {
        k: np.ascontiguousarray(np.asarray(v, dtype=np.float32))
        for k, v in tree_flatten(model.parameters())
    }
    save_file(arrays, str(dst_dir / "model.safetensors"))
    (dst_dir / "model_parameters.yml").write_text(
        yaml.safe_dump(params, sort_keys=True), encoding="utf-8"
    )
    return dst_dir


def _require_pocket_weights() -> Path:
    if not (CONVERTED_POCKET_DIR / "score_model" / "model.safetensors").is_file():
        pytest.skip(
            "Local pocket weights not found under models/pocket/ or converted_models/pocket/"
        )
    return CONVERTED_POCKET_DIR


def _apply_irrep_transform(x: np.ndarray, irreps: Any, rot: np.ndarray, parity: int) -> np.ndarray:
    """Apply an O(3) transformation (rotation ``rot`` and parity ``+1``/``-1``) to ``x``."""
    chunks: list[np.ndarray] = []
    for part, sl in zip(irreps, irreps.slices(), strict=True):
        block = x[..., sl]
        sign = 1.0 if (parity > 0 or part.ir.p == 1) else -1.0
        if part.ir.l == 0:
            chunks.append((sign * block).astype(np.float32))
        elif part.ir.l == 1:
            reshaped = block.reshape(*block.shape[:-1], part.mul, 3)
            rotated = sign * (reshaped @ rot.T)
            chunks.append(rotated.reshape(block.shape).astype(np.float32))
        else:
            raise ValueError(f"Helper only handles l <= 1, got {part.ir}")
    return np.concatenate(chunks, axis=-1)


# ---------------------------------------------------------------------------
# 1. FasterTensorProduct & Zero-Edge BN-Skip
# ---------------------------------------------------------------------------


@requires_mlx
def test_faster_tensor_product_o3_equivariance_and_compile() -> None:
    """FasterTensorProduct satisfies O(3) equivariance, mx.compile parity, and validation."""
    from diffdock_mlx.nn.equivariant import FasterTensorProduct

    sh_irreps = o3.Irreps.spherical_harmonics(lmax=1)
    rng = np.random.default_rng(101)
    rot_mat = _random_so3_matrix(rng)

    configs = [
        ("12x0e", "12x0e + 4x1o"),
        ("12x0e + 4x1o", "12x0e + 4x1o + 4x1e"),
        ("12x0e + 4x1o + 4x1e", "12x0e + 4x1o + 4x1e + 12x0o"),
        ("12x0e + 4x1o + 4x1e + 12x0o", "12x0e + 4x1o + 4x1e + 12x0o"),
        ("12x0e + 4x1o + 4x1e + 12x0o", "2x1o + 2x1e"),
    ]

    for in_spec, out_spec in configs:
        ftp = FasterTensorProduct(in_spec, sh_irreps, out_spec)
        assert tree_flatten(ftp.parameters()) == []
        assert ftp.state == {}

        in_ir = o3.Irreps(in_spec)
        out_ir = o3.Irreps(out_spec)
        n_edges = 19
        x_np = rng.normal(0.0, 0.8, size=(n_edges, in_ir.dim)).astype(np.float32)
        vec_np = rng.normal(0.0, 1.5, size=(n_edges, 3)).astype(np.float32)
        w_np = rng.normal(0.0, 0.5, size=(n_edges, ftp.weight_numel)).astype(np.float32)

        sh_orig = o3.spherical_harmonics(
            sh_irreps, mx.array(vec_np), normalize=True, normalization="component"
        )
        y_eager = ftp(mx.array(x_np), sh_orig, mx.array(w_np))
        compiled_fn = mx.compile(lambda a, b, c, _ftp=ftp: _ftp(a, b, c))
        y_comp = compiled_fn(mx.array(x_np), sh_orig, mx.array(w_np))
        mx.eval(y_eager, y_comp)

        comp_diff = float(np.max(np.abs(np.asarray(y_eager) - np.asarray(y_comp))))
        assert comp_diff < 1e-5, f"FasterTensorProduct compile mismatch ({in_spec}): {comp_diff:.3e}"

        # Test both proper rotation (parity=+1) and improper rotation / inversion (parity=-1)
        for parity in (+1, -1):
            x_t = _apply_irrep_transform(x_np, in_ir, rot_mat, parity)
            vec_t = (parity * (vec_np @ rot_mat.T)).astype(np.float32)
            sh_t = o3.spherical_harmonics(
                sh_irreps, mx.array(vec_t), normalize=True, normalization="component"
            )
            y_t = ftp(mx.array(x_t), sh_t, mx.array(w_np))
            mx.eval(y_t)
            y_expected = _apply_irrep_transform(np.asarray(y_eager), out_ir, rot_mat, parity)
            err = float(np.max(np.abs(np.asarray(y_t) - y_expected)))
            assert err < 1e-4, f"O(3) equivariance failed ({in_spec}, parity={parity}): {err:.3e}"

    # Validation guards
    with pytest.raises(ValueError, match="sh_irreps"):
        FasterTensorProduct("4x0e", "1x0e + 1x1o + 1x2e", "4x0e")
    with pytest.raises(ValueError, match="l in"):
        FasterTensorProduct("4x0e + 2x2e", sh_irreps, "4x0e")
    with pytest.raises(ValueError, match="l in"):
        FasterTensorProduct("4x0e", sh_irreps, "4x0e + 2x2e")


@requires_mlx
def test_zero_edge_bn_skip_empty_and_masked_buckets() -> None:
    """Zero real edges (empty OR all-zero edge_mask) produce 0.0 BN bias leak in eager & compile."""
    from diffdock_mlx.nn.equivariant import OldTensorProductConvLayer, TensorProductConvLayer

    sh_irreps = o3.Irreps.spherical_harmonics(lmax=1)
    n_src, n_dst, n_edge_feat, bucket = 6, 5, 8, 64

    def _populate_large_bn_bias(layer: Any) -> None:
        updates = []
        for k, arr in tree_flatten(layer.parameters()):
            if k.endswith("batch_norm.bias"):
                updates.append((k, mx.full(arr.shape, 3.75, dtype=mx.float32)))
            elif k.endswith("batch_norm.weight"):
                updates.append((k, mx.ones(arr.shape, dtype=mx.float32)))
            elif k.endswith("running_mean"):
                updates.append((k, mx.full(arr.shape, -1.25, dtype=mx.float32)))
            elif k.endswith("running_var"):
                updates.append((k, mx.ones(arr.shape, dtype=mx.float32)))
            else:
                updates.append((k, arr))
        layer.load_weights(updates, strict=True)
        layer.eval()

    sender = mx.ones((n_src, 8), dtype=mx.float32) * 0.5
    empty_i = mx.zeros((0,), dtype=mx.int32)
    empty_ea = mx.zeros((0, n_edge_feat), dtype=mx.float32)
    empty_sh = mx.zeros((0, 4), dtype=mx.float32)

    pad_src = mx.zeros((bucket,), dtype=mx.int32)
    pad_dst = mx.full((bucket,), n_dst, dtype=mx.int32)
    pad_ea = mx.ones((bucket, n_edge_feat), dtype=mx.float32)
    pad_sh = o3.spherical_harmonics(
        sh_irreps,
        mx.tile(mx.array([[1.0, 0.0, 0.0]], dtype=mx.float32), (bucket, 1)),
        normalize=True,
        normalization="component",
    )
    zero_mask = mx.zeros((bucket,), dtype=mx.float32)

    # 1. OldTensorProductConvLayer(faster=True): skip_bn_if_empty defaults to True -> 0.0 leak
    old_pocket = OldTensorProductConvLayer(
        "8x0e", sh_irreps, "8x0e + 2x1o", n_edge_feat, residual=False, batch_norm=True, faster=True
    )
    _populate_large_bn_bias(old_pocket)
    assert old_pocket.skip_bn_if_empty is True

    out_empty = old_pocket(sender, empty_i, empty_i, empty_ea, empty_sh, out_nodes=n_dst)
    out_masked_eager = old_pocket(
        sender, pad_src, pad_dst, pad_ea, pad_sh, out_nodes=n_dst, edge_mask=zero_mask
    )
    compiled_old = mx.compile(
        lambda s, es, ed, ea, sh, m: old_pocket(s, es, ed, ea, sh, out_nodes=n_dst, edge_mask=m)
    )
    out_masked_comp = compiled_old(sender, pad_src, pad_dst, pad_ea, pad_sh, zero_mask)
    mx.eval(out_empty, out_masked_eager, out_masked_comp)

    assert float(mx.max(mx.abs(out_empty)).item()) == 0.0
    assert float(mx.max(mx.abs(out_masked_eager)).item()) == 0.0
    assert float(mx.max(mx.abs(out_masked_comp)).item()) == 0.0

    # 2. OldTensorProductConvLayer(faster=False): blind default skip_bn_if_empty=False keeps BN
    old_blind = OldTensorProductConvLayer(
        "8x0e", sh_irreps, "8x0e + 2x1o", n_edge_feat, residual=False, batch_norm=True, faster=False
    )
    _populate_large_bn_bias(old_blind)
    assert old_blind.skip_bn_if_empty is False
    out_blind_empty = old_blind(sender, empty_i, empty_i, empty_ea, empty_sh, out_nodes=n_dst)
    mx.eval(out_blind_empty)
    assert float(mx.max(mx.abs(out_blind_empty)).item()) > 1.0

    # 3. TensorProductConvLayer(faster=True, skip_bn_if_empty=True) single & multigroup
    tp_layer = TensorProductConvLayer(
        "8x0e",
        sh_irreps,
        "8x0e + 2x1o",
        n_edge_feat,
        residual=False,
        batch_norm=True,
        faster=True,
        skip_bn_if_empty=True,
    )
    _populate_large_bn_bias(tp_layer)
    tp_empty = tp_layer(sender, empty_i, empty_i, empty_ea, empty_sh, out_nodes=n_dst)
    tp_masked = mx.compile(
        lambda s, es, ed, ea, sh, m: tp_layer(s, es, ed, ea, sh, out_nodes=n_dst, edge_mask=m)
    )(sender, pad_src, pad_dst, pad_ea, pad_sh, zero_mask)
    mx.eval(tp_empty, tp_masked)
    assert float(mx.max(mx.abs(tp_empty)).item()) == 0.0
    assert float(mx.max(mx.abs(tp_masked)).item()) == 0.0

    tp_mg = TensorProductConvLayer(
        "8x0e",
        sh_irreps,
        "8x0e + 2x1o",
        n_edge_feat,
        residual=False,
        batch_norm=True,
        edge_groups=2,
        faster=True,
        skip_bn_if_empty=True,
    )
    _populate_large_bn_bias(tp_mg)
    mg_out = tp_mg.forward_multigroup(
        sender,
        [
            (pad_src, pad_dst, pad_ea, pad_sh, zero_mask),
            (pad_src, pad_dst, pad_ea, pad_sh, zero_mask),
        ],
        out_nodes=n_dst,
    )
    mx.eval(mg_out)
    assert float(mx.max(mx.abs(mg_out)).item()) == 0.0


# ---------------------------------------------------------------------------
# 2. Dedicated Pocket IGSO(3) Table & rot_g_mode
# ---------------------------------------------------------------------------


@requires_mlx
def test_pocket_so3_table_caching_and_blind_isolation(tmp_path: Path) -> None:
    """Pocket IGSO(3) table uses separate cache file, differs from blind, and preserves blind."""
    from diffdock_mlx.diffusion import so3

    cache_dir = tmp_path / "so3_tables"
    blind_tables = so3.get_so3_tables(cache_dir=cache_dir, table="diffdock_l")
    pocket_tables = so3.get_so3_tables(cache_dir=cache_dir, table="pocket")

    blind_file = cache_dir / "so3_tables_v1.npz"
    pocket_file = cache_dir / "pocket_so3_tables_v1.npz"
    assert blind_file.is_file()
    assert pocket_file.is_file()
    assert not (REPO_ROOT / ".so3_omegas_array2.npy").exists()

    assert blind_tables.exp_score_norms.shape == (so3.N_EPS,)
    assert pocket_tables.exp_score_norms.shape == (so3.POCKET_N_EPS,)
    assert pocket_tables.omegas_array.shape == (so3.POCKET_X_N,)

    # Reload from disk cache and verify bit-exact equality
    so3._CACHED_TABLES.pop(pocket_file, None)
    reloaded = so3.get_so3_tables(cache_dir=cache_dir, table="pocket")
    assert np.array_equal(pocket_tables.exp_score_norms, reloaded.exp_score_norms)
    assert np.array_equal(pocket_tables.cdf_vals, reloaded.cdf_vals)

    # Pocket omits the 0.5 exponent factor so pocket score_norm(eps) != blind score_norm(eps)
    eps_vals = np.array([0.05, 0.25, 0.8, 1.5], dtype=np.float32)
    sn_blind = np.asarray(so3.score_norm(mx.array(eps_vals), cache_dir=cache_dir, table="diffdock_l"))
    sn_pocket = np.asarray(so3.score_norm(mx.array(eps_vals), cache_dir=cache_dir, table="pocket"))
    sn_pocket_np = np.asarray(so3.score_norm(eps_vals, cache_dir=cache_dir, table="pocket"))
    assert np.array_equal(sn_pocket, sn_pocket_np)
    assert np.all(np.isfinite(sn_pocket)) and np.all(sn_pocket > 0.0)
    # Pocket exp(-l*(l+1)*eps^2) has sqrt(2) wider variance than blind exp(-0.5*l*(l+1)*eps^2),
    # so score_norm_pocket(eps) < score_norm_blind(eps) across the schedule.
    assert np.all(sn_pocket < sn_blind * 0.85)

    # Sample & score_vec helpers
    rng = np.random.default_rng(77)
    omega = so3.sample(0.4, rng=rng, cache_dir=cache_dir, table="pocket")
    assert 0.0 < omega <= math.pi
    vec = so3.sample_vec(0.4, rng=rng, cache_dir=cache_dir, table="pocket")
    assert vec.shape == (3,) and np.all(np.isfinite(vec))
    sv = so3.score_vec(0.4, vec, cache_dir=cache_dir, table="pocket")
    sv_blind = so3.score_vec(0.4, vec, cache_dir=cache_dir, table="diffdock_l")
    assert sv.shape == (3,) and np.all(np.isfinite(sv))
    assert not np.allclose(sv, sv_blind)

    # Redundant pocket_so3_* 1-line wrappers are dropped and internal table constants
    # are trimmed from __all__ while module attributes remain accessible.
    for dropped in (
        "get_pocket_so3_tables",
        "pocket_so3_sample",
        "pocket_so3_sample_vec",
        "pocket_so3_score_vec",
        "pocket_so3_score_norm",
    ):
        assert not hasattr(so3, dropped)
        assert dropped not in so3.__all__
    for const in ("N_EPS", "POCKET_N_EPS", "POCKET_X_N", "MIN_EPS", "MAX_EPS", "X_N"):
        assert hasattr(so3, const)
        assert const not in so3.__all__

    with pytest.raises(ValueError, match="table"):
        so3.get_so3_tables(cache_dir=cache_dir, table="invalid_table")


@requires_mlx
def test_rot_g_mode_schedules_and_sampler_ratio() -> None:
    """Verify rot_g_mode ('diffdock_l', 'rldiff', 'diffdock_pocket') equations and drift scaling."""
    from diffdock_mlx.diffusion.sampler import compute_perturbations
    from diffdock_mlx.diffusion.schedules import (
        VALID_ROT_G_MODES,
        diffusion_coefficients,
        g_rot,
        t_to_sigma,
    )

    assert VALID_ROT_G_MODES == ("diffdock_l", "rldiff", "diffdock_pocket")

    score_cfg = ModelConfig.from_dict(_FALLBACK_POCKET_SCORE_PARAMS)
    tr_s, rot_s, tor_s = t_to_sigma(0.5, score_cfg)

    g_dl = g_rot(rot_s, score_cfg.rot_sigma_min, score_cfg.rot_sigma_max, rot_g_mode="diffdock_l")
    g_rl = g_rot(rot_s, score_cfg.rot_sigma_min, score_cfg.rot_sigma_max, rot_g_mode="rldiff")
    g_dp = g_rot(
        rot_s, score_cfg.rot_sigma_min, score_cfg.rot_sigma_max, rot_g_mode="diffdock_pocket"
    )
    assert np.isclose(g_dl, g_rl, rtol=1e-12, atol=0.0)
    assert np.isclose(g_dp, math.sqrt(2.0) * g_rl, rtol=1e-12, atol=0.0)

    tr_g1, rot_g1, tor_g1 = diffusion_coefficients(
        tr_s, rot_s, tor_s, score_cfg, rot_g_mode="rldiff"
    )
    tr_g2, rot_g2, tor_g2 = diffusion_coefficients(
        tr_s, rot_s, tor_s, score_cfg, rot_g_mode="diffdock_pocket"
    )
    assert np.isclose(tr_g1, tr_g2) and np.isclose(tor_g1, tor_g2)
    assert np.isclose(rot_g1, g_rl) and np.isclose(rot_g2, g_dp)

    with pytest.raises(ValueError, match="rot_g_mode"):
        g_rot(rot_s, score_cfg.rot_sigma_min, score_cfg.rot_sigma_max, rot_g_mode="unknown")

    cfg_ode = load_inference_config(cli_overrides={"type": "pocket", "ode": True})
    scores = (
        np.array([0.2, -0.1, 0.3], dtype=np.float32),
        np.array([-0.5, 0.4, 0.2], dtype=np.float32),
        np.zeros((0,), dtype=np.float32),
    )
    _, rot_p_rl, _ = compute_perturbations(
        scores, (tr_s, rot_s, tor_s), 0.05, cfg_ode, score_cfg, rot_g_mode="rldiff"
    )
    _, rot_p_dp, _ = compute_perturbations(
        scores, (tr_s, rot_s, tor_s), 0.05, cfg_ode, score_cfg, rot_g_mode="diffdock_pocket"
    )
    # g_dp^2 == 2 * g_rl^2 -> exact 2.0x rotational ODE drift ratio
    assert np.allclose(rot_p_dp, 2.0 * rot_p_rl, rtol=1e-6, atol=1e-7)


# ---------------------------------------------------------------------------
# 3. Pocket Featurization
# ---------------------------------------------------------------------------


@requires_mlx
def test_extract_ref_ligand_xyz_valid_and_fail_fast(tmp_path: Path) -> None:
    """extract_ref_ligand_xyz parses valid 3D SDF and fails fast on 2D/flat/degenerate/empty."""
    xyz = extract_ref_ligand_xyz(LIG_6MOA)
    assert xyz.shape == (30, 3)
    assert xyz.dtype == np.float32
    assert np.all(np.isfinite(xyz))
    assert float(np.ptp(xyz[:, 2])) > 1.0

    # Missing file -> FileNotFoundError
    with pytest.raises(FileNotFoundError):
        extract_ref_ligand_xyz(tmp_path / "does_not_exist.sdf")

    # Empty (0-byte) & corrupt SDF -> fail fast
    empty_sdf = tmp_path / "empty.sdf"
    empty_sdf.write_text("", encoding="utf-8")
    with pytest.raises((ValueError, OSError)):
        extract_ref_ligand_xyz(empty_sdf)

    corrupt_sdf = tmp_path / "corrupt.sdf"
    corrupt_sdf.write_text("not a valid molblock\n$$$$\n", encoding="utf-8")
    with pytest.raises(ValueError):
        extract_ref_ligand_xyz(corrupt_sdf)

    # 2D conformer (Is3D() == False) -> ValueError
    mol_2d = Chem.MolFromSmiles("CC(=O)Oc1ccccc1C(=O)O")
    AllChem.Compute2DCoords(mol_2d)
    sdf_2d = tmp_path / "lig_2d.sdf"
    writer = Chem.SDWriter(str(sdf_2d))
    writer.write(mol_2d)
    writer.close()
    with pytest.raises(ValueError, match="2D"):
        extract_ref_ligand_xyz(sdf_2d)

    # 3D-flagged SDF with flat z == 0 -> ValueError
    mol_flat = Chem.MolFromSmiles("c1ccccc1")
    AllChem.Compute2DCoords(mol_flat)
    mol_flat.GetConformer().Set3D(True)
    sdf_flat = tmp_path / "lig_flat.sdf"
    writer = Chem.SDWriter(str(sdf_flat))
    writer.write(mol_flat)
    writer.close()
    with pytest.raises(ValueError, match="flat z=0"):
        extract_ref_ligand_xyz(sdf_flat)

    # Coincident (degenerate) 3D coordinates with non-zero z -> ValueError
    mol_deg = Chem.MolFromSmiles("CC")
    conf = Chem.Conformer(mol_deg.GetNumAtoms())
    conf.Set3D(True)
    for idx in range(mol_deg.GetNumAtoms()):
        conf.SetAtomPosition(idx, (1.0, 2.0, 3.0))
    mol_deg.AddConformer(conf)
    sdf_deg = tmp_path / "lig_deg.sdf"
    writer = Chem.SDWriter(str(sdf_deg))
    writer.write(mol_deg)
    writer.close()
    with pytest.raises(ValueError, match="degenerate"):
        extract_ref_ligand_xyz(sdf_deg)

    # 0 heavy atoms (H2) -> ValueError
    mol_h2 = Chem.MolFromSmiles("[H][H]")
    mol_h2 = Chem.AddHs(mol_h2)
    AllChem.EmbedMolecule(mol_h2, randomSeed=42)
    sdf_h2 = tmp_path / "h2.sdf"
    writer = Chem.SDWriter(str(sdf_h2))
    writer.write(mol_h2)
    writer.close()
    with pytest.raises(ValueError, match="0 heavy atoms"):
        extract_ref_ligand_xyz(sdf_h2)


@requires_mlx
def test_resolve_pocket_center_mode_a_and_mode_b() -> None:
    """resolve_pocket_center supports Mode A (ref ligand + closest-CA fallback) and Mode B."""
    rec_uncentered = parse_receptor_pdb(PDB_6MOA, all_atoms=True, center=False)
    rec_centered = parse_receptor_pdb(PDB_6MOA, all_atoms=True, center=True)

    # Mode A: both uncentered and centered ReceptorData recover identical raw pocket center
    center_a, radius_a = resolve_pocket_center(
        ref_ligand=LIG_6MOA, receptor=rec_uncentered, pocket_cutoff=5.0
    )
    center_a_c, radius_a_c = resolve_pocket_center(
        ref_ligand=LIG_6MOA, receptor=rec_centered, pocket_cutoff=5.0
    )
    assert center_a.shape == (3,) and center_a.dtype == np.float32
    assert np.allclose(center_a, center_a_c, atol=1e-5)
    assert np.isclose(radius_a, radius_a_c, atol=1e-5)
    assert radius_a > 5.0

    # Mode A closest-CA fallback when ligand lies > pocket_cutoff from all residues
    far_lig = np.array([[500.0, 500.0, 500.0], [501.0, 500.0, 500.0]], dtype=np.float32)
    center_far, radius_far = resolve_pocket_center(
        ref_ligand=far_lig, receptor=rec_uncentered, pocket_cutoff=5.0
    )
    dists_to_far = np.min(
        np.linalg.norm(rec_uncentered.ca_coords[:, None, :] - far_lig[None, :, :], axis=-1),
        axis=1,
    )
    expected_closest_ca = rec_uncentered.ca_coords[int(np.argmin(dists_to_far))]
    assert np.allclose(center_far, expected_closest_ca, atol=1e-5)
    assert radius_far > 500.0

    # Mode B: explicit (x, y, z) with ligand_coords, with explicit radius, and bare
    lig_xyz = extract_ref_ligand_xyz(LIG_6MOA)
    explicit_xyz = (7.0, 60.5, -4.5)
    center_b, radius_b = resolve_pocket_center(
        pocket_center=explicit_xyz, ligand_coords=lig_xyz
    )
    expected_r = float(np.max(np.linalg.norm(lig_xyz - lig_xyz.mean(axis=0, keepdims=True), axis=1)))
    assert np.allclose(center_b, np.array(explicit_xyz, dtype=np.float32), atol=1e-6)
    assert np.isclose(radius_b, expected_r, atol=1e-5)

    center_b2, radius_b2 = resolve_pocket_center(pocket_center=explicit_xyz, pocket_radius=9.5)
    assert np.allclose(center_b2, center_b) and radius_b2 == 9.5

    center_b3, radius_b3 = resolve_pocket_center(pocket_center=explicit_xyz)
    assert np.allclose(center_b3, center_b) and radius_b3 == 0.0

    # Validation errors
    with pytest.raises(ValueError, match="Either ref_ligand or pocket_center"):
        resolve_pocket_center()
    with pytest.raises(ValueError, match="receptor is required"):
        resolve_pocket_center(ref_ligand=LIG_6MOA, receptor=None)
    with pytest.raises(ValueError, match="3 finite floats"):
        resolve_pocket_center(pocket_center=(1.0, float("nan"), 3.0))
    with pytest.raises(ValueError, match="pocket_cutoff"):
        resolve_pocket_center(ref_ligand=LIG_6MOA, receptor=rec_uncentered, pocket_cutoff=0.0)


@requires_mlx
def test_crop_receptor_to_pocket_buffer_hetatm_and_esm(tmp_path: Path) -> None:
    """crop_receptor_to_pocket enforces buffer sizing, <10 A HETATM filtering, polymer-only ESM & centering."""
    het_pdb = _create_synthetic_hetatm_pdb(PDB_6MOA, tmp_path / "6moa_het.pdb")
    rec_no_het = parse_receptor_pdb(het_pdb, all_atoms=True, center=False, include_hetatm=False)
    rec_with_het = parse_receptor_pdb(het_pdb, all_atoms=True, center=False, include_hetatm=True)

    # Polymer-only ESM-2 chain sequences (chain Z has 0 amino acids -> excluded from chain_names)
    assert rec_with_het.chain_names == ["A"]
    assert len(rec_with_het.chain_sequences) == 1
    assert len(rec_with_het.chain_sequences[0]) == rec_with_het.num_residues == 109
    assert rec_no_het.num_hetatm == 0
    # 6 parsed heavy HETATMs (ZN, PG, O1G, C1', CD, distant MG); HOH & H1' excluded
    assert rec_with_het.num_hetatm == 6

    rng = np.random.default_rng(42)
    esm_full = rng.normal(0.0, 0.25, size=(rec_with_het.num_residues, 1280)).astype(np.float32)
    pocket_center, pocket_radius = resolve_pocket_center(
        ref_ligand=LIG_6MOA, receptor=rec_with_het, pocket_cutoff=5.0
    )

    crop_small, esm_small = crop_receptor_to_pocket(
        rec_no_het, esm_full, pocket_center, pocket_radius, pocket_buffer=4.0
    )
    crop_std, esm_std = crop_receptor_to_pocket(
        rec_no_het, esm_full, pocket_center, pocket_radius, pocket_buffer=10.0
    )
    crop_het, esm_het = crop_receptor_to_pocket(
        rec_with_het, esm_full, pocket_center, pocket_radius, pocket_buffer=10.0, hetatm_cutoff=10.0
    )

    assert crop_small.is_pocket_cropped is True
    assert crop_std.is_pocket_cropped is True
    assert 0 < crop_small.num_residues < crop_std.num_residues < rec_no_het.num_residues
    assert esm_small.shape == (crop_small.num_residues, 1280)
    assert esm_std.shape == (crop_std.num_residues, 1280)
    assert np.array_equal(esm_std, esm_het)

    # Critical centering invariant: original_center == pocket_center_raw (NOT mean(kept_ca)!)
    assert np.allclose(crop_std.original_center, pocket_center[None, :], atol=1e-6)
    assert not np.allclose(crop_std.ca_coords.mean(axis=0), 0.0, atol=1e-2)

    # HETATM < 10 A filtering: 5 near-pocket heavy atoms kept (ZN, PG, O1G, C1', CD); distant MG excluded
    assert crop_het.atom_coords is not None and crop_std.atom_coords is not None
    assert crop_het.atom_coords.shape[0] == crop_std.atom_coords.shape[0] + 5
    # Verify CD -> C mapping (atomic number 6 -> index 5 in possible_atomic_num_list)
    assert crop_het.atom_features is not None
    assert int(crop_het.atom_features[-1, 1]) == 5


@requires_mlx
def test_build_all_atom_score_graph_edges_rigid_and_zero_la() -> None:
    """build_all_atom_score_graph builds all 6 edge sets, torsion bonds, rigid K=0, and zero-la."""
    rec_full = parse_receptor_pdb(PDB_6MOA, all_atoms=True, center=False)
    esm_full = np.zeros((rec_full.num_residues, 16), dtype=np.float32)
    pocket_center, pocket_radius = resolve_pocket_center(
        ref_ligand=LIG_6MOA, receptor=rec_full, pocket_cutoff=5.0
    )
    rec_crop, _ = crop_receptor_to_pocket(
        rec_full, esm_full, pocket_center, pocket_radius, pocket_buffer=10.0
    )
    rec_graph = build_receptor_graph(
        rec_crop,
        receptor_radius=15.0,
        c_alpha_max_neighbors=24,
        atom_radius=5.0,
        atom_max_neighbors=8,
        knn_only_graph=True,
    )

    # Flexible 6moa ligand
    lig_flex = prepare_ligand_conformer(LIG_6MOA, seed=42)
    lig_pos_centered = (extract_ref_ligand_xyz(LIG_6MOA) - pocket_center[None, :]).astype(np.float32)
    step_g = build_all_atom_score_graph(
        lig_flex, rec_crop, rec_graph, lig_pos_centered, tr_sigma=0.7
    )
    assert step_g.lig_edge_index.shape[0] == 2 and step_g.lig_edge_index.shape[1] > 0
    assert step_g.rec_edge_index.shape[0] == 2 and step_g.rec_edge_index.shape[1] > 0
    assert step_g.atom_edge_index.shape[0] == 2 and step_g.atom_edge_index.shape[1] > 0
    assert step_g.lr_edge_index.shape[0] == 2 and step_g.lr_edge_index.shape[1] > 0
    assert step_g.la_edge_index.shape[0] == 2 and step_g.la_edge_index.shape[1] > 0
    assert step_g.ar_edge_index.shape == (2, rec_crop.atom_coords.shape[0])
    assert step_g.tor_bonds.shape == (2, lig_flex.num_rot_bonds)
    assert step_g.tor_edge_index.shape[0] == 2 and step_g.tor_edge_index.shape[1] > 0

    # Zero-la edge case (displace ligand far outside 5 A atom cutoff, inside lr cross_cutoff)
    step_zero_la = build_all_atom_score_graph(
        lig_flex,
        rec_crop,
        rec_graph,
        lig_pos_centered + np.array([[26.0, 0.0, 0.0]], dtype=np.float32),
        tr_sigma=4.1,
    )
    assert step_zero_la.la_edge_index.shape == (2, 0)
    assert step_zero_la.lr_edge_index.shape[1] > 0

    # Rigid ligand (benzene, 0 rotatable bonds)
    lig_rigid = prepare_ligand_conformer("c1ccccc1", seed=42)
    assert lig_rigid.num_rot_bonds == 0
    step_rigid = build_all_atom_score_graph(
        lig_rigid,
        rec_crop,
        rec_graph,
        (lig_rigid.pos - lig_rigid.pos.mean(axis=0, keepdims=True)).astype(np.float32),
        tr_sigma=0.7,
    )
    assert step_rigid.tor_bonds.shape == (2, 0)
    assert step_rigid.tor_edge_index.shape == (2, 0)
    assert step_rigid.lig_edge_index.shape[1] > 0


# ---------------------------------------------------------------------------
# 4. DiffDockAllAtomScoreModel & Pocket DiffDockConfidenceModel
# ---------------------------------------------------------------------------


@requires_mlx
def test_pocket_score_and_confidence_param_counts() -> None:
    """Exact tensor & parameter counts for OPIG RLDiff pocket score (517) & confidence (427)."""
    from diffdock_mlx.nn.confidence_model import DiffDockConfidenceModel
    from diffdock_mlx.nn.pocket_score_model import DiffDockAllAtomScoreModel

    score_model = DiffDockAllAtomScoreModel.from_config(_FALLBACK_POCKET_SCORE_PARAMS)
    score_model.eval()
    score_flat = tree_flatten(score_model.parameters())
    assert len(score_flat) == 517
    assert sum(int(v.size) for _, v in score_flat) == 75_616_470
    assert score_model.faster is True
    assert score_model.maybe_precompute_receptor() is None

    conf_model = DiffDockConfidenceModel.from_config(_FALLBACK_POCKET_CONF_PARAMS)
    conf_model.eval()
    conf_flat = tree_flatten(conf_model.parameters())
    assert len(conf_flat) == 427
    assert sum(int(v.size) for _, v in conf_flat) == 4_608_589
    assert conf_model.num_confidence_outputs == 1
    assert conf_model.faster is True


@requires_mlx
@pytest.mark.parametrize("sh_lmax,use_old_encoder", [(1, False), (2, True)])
def test_all_atom_score_model_lmax_batch_compile_equivariance_rigid(
    sh_lmax: int, use_old_encoder: bool
) -> None:
    """Verify sh_lmax=1/2, B=1 vs B=4, mx.compile vs eager, SO(3) equivariance, rigid & zero-la."""
    from diffdock_mlx.nn.pocket_score_model import (
        DiffDockAllAtomScoreModel,
        prepare_all_atom_score_inputs,
        prepare_all_atom_score_inputs_batch,
    )

    rng = np.random.default_rng(2026 + sh_lmax)
    model = DiffDockAllAtomScoreModel(
        ns=12,
        nv=4,
        num_conv_layers=2,
        sh_lmax=sh_lmax,
        sigma_embed_dim=16,
        distance_embed_dim=16,
        cross_distance_embed_dim=16,
        lm_embedding_type="esm",
        lm_embedding_dim=16,
        use_old_atom_encoder=use_old_encoder,
        dropout=0.0,
    )
    assert model.faster is (sh_lmax == 1)
    _randomize_model_for_eval(model, seed=3000 + sh_lmax)

    g = _make_synthetic_pocket_graph(rng, n_lig=9, n_rec=12, atoms_per_res=3, n_rot=3, lm_dim=16)

    # 1. Eager unpadded vs eager padded vs compiled padded + reload invalidation
    inp_u = prepare_all_atom_score_inputs(
        **g,
        t_tr=0.5,
        t_rot=0.5,
        t_tor=0.5,
        tr_sigma=1.2,
        so3_score_norm=2.5,
        torus_score_norm=1.8,
        bucket_pad=False,
    )
    inp_p = prepare_all_atom_score_inputs(
        **g,
        t_tr=0.5,
        t_rot=0.5,
        t_tor=0.5,
        tr_sigma=1.2,
        so3_score_norm=2.5,
        torus_score_norm=1.8,
        bucket_pad=True,
    )
    tr_u, rot_u, tor_u = model(inp_u)
    tr_p, rot_p, tor_p = model(inp_p)
    tr_c, rot_c, tor_c = model.compiled_forward(inp_p)
    mx.eval(tr_u, rot_u, tor_u, tr_p, rot_p, tor_p, tr_c, rot_c, tor_c)
    for a, b in [(tr_u, tr_p), (rot_u, rot_p), (tor_u, tor_p), (tr_p, tr_c), (rot_p, rot_c), (tor_p, tor_c)]:
        assert float(np.max(np.abs(np.asarray(a) - np.asarray(b)))) < 1e-5

    # 2. SO(3) equivariance (tr/rot rotate, tor invariant < 1e-4)
    rot_mat = _random_so3_matrix(rng)
    g_rot = {
        **g,
        "lig_pos": (g["lig_pos"] @ rot_mat.T).astype(np.float32),
        "rec_pos": (g["rec_pos"] @ rot_mat.T).astype(np.float32),
        "atom_pos": (g["atom_pos"] @ rot_mat.T).astype(np.float32),
    }
    inp_rot = prepare_all_atom_score_inputs(
        **g_rot,
        t_tr=0.5,
        t_rot=0.5,
        t_tor=0.5,
        tr_sigma=1.2,
        so3_score_norm=2.5,
        torus_score_norm=1.8,
        bucket_pad=True,
    )
    tr_r, rot_r, tor_r = model(inp_rot)
    mx.eval(tr_r, rot_r, tor_r)
    assert float(np.max(np.abs(np.asarray(tr_r) - (np.asarray(tr_p) @ rot_mat.T)))) < 1e-4
    assert float(np.max(np.abs(np.asarray(rot_r) - (np.asarray(rot_p) @ rot_mat.T)))) < 1e-4
    assert float(np.max(np.abs(np.asarray(tor_r) - np.asarray(tor_p)))) < 1e-4

    # 3. B=1 vs B=4 pose batching (< 1e-5) using AllAtomScoreStepGraph
    from diffdock_mlx.featurization.graph import AllAtomScoreStepGraph

    lig_stub = SimpleNamespace(
        atom_features=g["lig_x"],
        num_atoms=g["lig_x"].shape[0],
        num_rot_bonds=3,
    )
    step_graphs = []
    single_outs = []
    for _b_idx in range(4):
        shift = rng.normal(0.0, 0.3, size=g["lig_pos"].shape).astype(np.float32)
        pos_b = g["lig_pos"] + shift
        sg = AllAtomScoreStepGraph(
            lig_pos=pos_b,
            rec_pos=g["rec_pos"],
            rec_residue_features=g["rec_x"][:, :1].astype(np.int64),
            atom_pos=g["atom_pos"],
            atom_features=g["atom_x"].astype(np.int64),
            residues_to_keep=np.ones((g["rec_pos"].shape[0],), dtype=bool),
            all_residues_kept=True,
            lig_edge_index=g["lig_edge_index"],
            lig_edge_attr=g["lig_edge_attr"],
            rec_edge_index=g["rec_edge_index"],
            atom_edge_index=g["atom_edge_index"],
            lr_edge_index=g["lr_edge_index"],
            la_edge_index=g["la_edge_index"],
            ar_edge_index=g["ar_edge_index"],
            tor_bonds=g["tor_bonds"],
            tor_bond_pos=0.5 * (pos_b[g["tor_bonds"][0]] + pos_b[g["tor_bonds"][1]]),
            tor_edge_index=g["tor_edge_index"],
            cross_cutoff=25.0,
        )
        step_graphs.append(sg)
        inp_1 = prepare_all_atom_score_inputs(
            **{**g, "lig_pos": pos_b},
            t_tr=0.4,
            t_rot=0.4,
            t_tor=0.4,
            tr_sigma=1.0,
            so3_score_norm=2.0,
            torus_score_norm=1.5,
            bucket_pad=True,
        )
        o1 = model.compiled_forward(inp_1)
        mx.eval(*o1)
        single_outs.append(tuple(np.asarray(t) for t in o1))

    inp_b4 = prepare_all_atom_score_inputs_batch(
        step_graphs,
        lig_stub,  # type: ignore[arg-type]
        full_rec_x=g["rec_x"],
        t_tr=0.4,
        t_rot=0.4,
        t_tor=0.4,
        tr_sigma=1.0,
        rot_sigma=0.3,
        tor_sigma=0.5,
        so3_score_norm=2.0,
        torus_score_norm=1.5,
        bucket_pad=True,
    )
    tr_b4, rot_b4, tor_b4 = model.compiled_forward(inp_b4)
    mx.eval(tr_b4, rot_b4, tor_b4)
    exp_tr = np.concatenate([o[0] for o in single_outs], axis=0)
    exp_rot = np.concatenate([o[1] for o in single_outs], axis=0)
    exp_tor = np.concatenate([o[2] for o in single_outs], axis=0)
    assert float(np.max(np.abs(np.asarray(tr_b4) - exp_tr))) < 1e-5
    assert float(np.max(np.abs(np.asarray(rot_b4) - exp_rot))) < 1e-5
    assert float(np.max(np.abs(np.asarray(tor_b4) - exp_tor))) < 1e-5

    # 4. Rigid ligand (0 rotatable bonds) & zero-la edges
    g_rigid = _make_synthetic_pocket_graph(
        rng, n_lig=8, n_rec=10, atoms_per_res=3, n_rot=0, lm_dim=16, empty_la=True
    )
    inp_rigid = prepare_all_atom_score_inputs(
        **g_rigid,
        t_tr=0.8,
        t_rot=0.8,
        t_tor=0.8,
        tr_sigma=3.5,
        so3_score_norm=1.5,
        torus_score_norm=1.0,
        bucket_pad=True,
    )
    tr_rg, rot_rg, tor_rg = model.compiled_forward(inp_rigid)
    mx.eval(tr_rg, rot_rg, tor_rg)
    assert tr_rg.shape == (1, 3) and rot_rg.shape == (1, 3) and tor_rg.shape == (0,)
    assert np.all(np.isfinite(np.asarray(tr_rg))) and np.all(np.isfinite(np.asarray(rot_rg)))


@requires_mlx
def test_pocket_confidence_model_batch_compile_so3_and_zero_la() -> None:
    """Pocket DiffDockConfidenceModel (faster=True, flexible_sidechains=True) batch/compile/SO(3)."""
    from diffdock_mlx.nn.confidence_model import (
        DiffDockConfidenceModel,
        prepare_confidence_inputs,
        prepare_confidence_inputs_batch,
    )

    rng = np.random.default_rng(4040)
    model = DiffDockConfidenceModel(
        ns=12,
        nv=4,
        num_conv_layers=2,
        sh_lmax=1,
        sigma_embed_dim=16,
        distance_embed_dim=16,
        cross_distance_embed_dim=16,
        lm_embedding_type="esm",
        lm_embedding_dim=16,
        num_confidence_outputs=1,
        flexible_sidechains=True,
        dropout=0.0,
        confidence_dropout=0.0,
    )
    assert model.faster is True
    _randomize_model_for_eval(model, seed=4041)

    g = _make_synthetic_pocket_graph(rng, n_lig=8, n_rec=10, atoms_per_res=3, n_rot=0, lm_dim=16)
    conf_keys = {k: v for k, v in g.items() if k not in ("tor_bonds", "tor_edge_index")}

    inp_u = prepare_confidence_inputs(**conf_keys, t_tr=0.0, bucket_pad=False)
    inp_p = prepare_confidence_inputs(**conf_keys, t_tr=0.0, bucket_pad=True)
    c_u = model(inp_u)
    c_p = model(inp_p)
    c_c = model.compiled_forward(inp_p)
    mx.eval(c_u, c_p, c_c)
    assert c_c.shape == (1,)
    assert float(np.max(np.abs(np.asarray(c_u) - np.asarray(c_p)))) < 1e-5
    assert float(np.max(np.abs(np.asarray(c_p) - np.asarray(c_c)))) < 1e-5

    # SO(3) invariance
    rot_mat = _random_so3_matrix(rng)
    conf_rot = {
        **conf_keys,
        "lig_pos": (conf_keys["lig_pos"] @ rot_mat.T).astype(np.float32),
        "rec_pos": (conf_keys["rec_pos"] @ rot_mat.T).astype(np.float32),
        "atom_pos": (conf_keys["atom_pos"] @ rot_mat.T).astype(np.float32),
    }
    c_rot = model.compiled_forward(prepare_confidence_inputs(**conf_rot, t_tr=0.0, bucket_pad=True))
    mx.eval(c_rot)
    assert float(np.max(np.abs(np.asarray(c_c) - np.asarray(c_rot)))) < 1e-4

    # B=1 vs B=2 batching
    from diffdock_mlx.featurization.graph import ConfidenceGraph

    cg1 = ConfidenceGraph(
        lig_pos=conf_keys["lig_pos"],
        rec_pos=conf_keys["rec_pos"],
        rec_residue_features=conf_keys["rec_x"][:, :1].astype(np.int64),
        atom_pos=conf_keys["atom_pos"],
        atom_features=conf_keys["atom_x"].astype(np.int64),
        residues_to_keep=np.ones((conf_keys["rec_pos"].shape[0],), dtype=bool),
        all_residues_kept=True,
        lig_edge_index=conf_keys["lig_edge_index"],
        lig_edge_attr=conf_keys["lig_edge_attr"],
        rec_edge_index=conf_keys["rec_edge_index"],
        atom_edge_index=conf_keys["atom_edge_index"],
        lr_edge_index=conf_keys["lr_edge_index"],
        la_edge_index=conf_keys["la_edge_index"],
        ar_edge_index=conf_keys["ar_edge_index"],
        cross_cutoff=20.0,
    )
    cg2 = ConfidenceGraph(
        lig_pos=conf_rot["lig_pos"],
        rec_pos=conf_rot["rec_pos"],
        rec_residue_features=conf_keys["rec_x"][:, :1].astype(np.int64),
        atom_pos=conf_rot["atom_pos"],
        atom_features=conf_keys["atom_x"].astype(np.int64),
        residues_to_keep=np.ones((conf_keys["rec_pos"].shape[0],), dtype=bool),
        all_residues_kept=True,
        lig_edge_index=conf_keys["lig_edge_index"],
        lig_edge_attr=conf_keys["lig_edge_attr"],
        rec_edge_index=conf_keys["rec_edge_index"],
        atom_edge_index=conf_keys["atom_edge_index"],
        lr_edge_index=conf_keys["lr_edge_index"],
        la_edge_index=conf_keys["la_edge_index"],
        ar_edge_index=conf_keys["ar_edge_index"],
        cross_cutoff=20.0,
    )
    lig_stub = SimpleNamespace(atom_features=conf_keys["lig_x"], num_atoms=8)
    inp_b2 = prepare_confidence_inputs_batch(
        [cg1, cg2],
        lig_stub,  # type: ignore[arg-type]
        full_rec_x=conf_keys["rec_x"],
        bucket_pad=True,
    )
    c_b2 = model.compiled_forward(inp_b2)
    mx.eval(c_b2)
    assert c_b2.shape == (2,)
    assert float(np.max(np.abs(np.asarray(c_b2)[0] - np.asarray(c_c)[0]))) < 1e-5
    assert float(np.max(np.abs(np.asarray(c_b2)[1] - np.asarray(c_rot)[0]))) < 1e-5

    # Zero-la edge case
    g_empty = _make_synthetic_pocket_graph(
        rng, n_lig=8, n_rec=10, atoms_per_res=3, n_rot=0, lm_dim=16, empty_la=True
    )
    c_empty = model.compiled_forward(
        prepare_confidence_inputs(
            **{k: v for k, v in g_empty.items() if k not in ("tor_bonds", "tor_edge_index")},
            t_tr=0.0,
            bucket_pad=True,
        )
    )
    mx.eval(c_empty)
    assert c_empty.shape == (1,) and np.all(np.isfinite(np.asarray(c_empty)))


@requires_mlx
def test_all_atom_score_model_flexible_sidechains_guard() -> None:
    """DiffDockAllAtomScoreModel raises NotImplementedError for flexible_sidechains=True."""
    from diffdock_mlx.nn.pocket_score_model import DiffDockAllAtomScoreModel

    with pytest.raises(NotImplementedError, match="flexible_sidechains"):
        DiffDockAllAtomScoreModel(flexible_sidechains=True)

    flex_params = {
        **_FALLBACK_POCKET_SCORE_PARAMS,
        "ns": 8,
        "nv": 2,
        "num_conv_layers": 1,
        "sigma_embed_dim": 8,
        "distance_embed_dim": 8,
        "cross_distance_embed_dim": 8,
        "lm_embedding_dim": 8,
        "flexible_sidechains": True,
    }
    with pytest.raises(NotImplementedError, match="flexible_sidechains"):
        DiffDockAllAtomScoreModel.from_config(flex_params)

    # Explicit rigid override succeeds cleanly
    m_rigid = DiffDockAllAtomScoreModel.from_config(flex_params, allow_rigid_load=True)
    assert m_rigid.flexible_sidechains is False
    m_rigid2 = DiffDockAllAtomScoreModel.from_config(flex_params, flexible_sidechains=False)
    assert m_rigid2.flexible_sidechains is False


# ---------------------------------------------------------------------------
# 5. Converter & Weights
# ---------------------------------------------------------------------------


def test_convert_detect_model_role_and_yaml_sanitization(tmp_path: Path) -> None:
    """detect_model_role handles all_atoms score configs; YAML sanitization strips !!python/tuple."""
    # Role detection without pt_state (all_atoms=True must NOT misclassify as confidence!)
    assert detect_model_role({"all_atoms": True}, pt_state=None) == "score"
    assert detect_model_role({"all_atom": True}, pt_state=None) == "score"
    assert detect_model_role({"all_atoms": True, "confidence_mode": True}, pt_state=None) == "confidence"
    assert (
        detect_model_role({"all_atoms": True, "sc_rmsd_classification_cutoff": 1.0}, pt_state=None)
        == "confidence"
    )
    assert (
        detect_model_role({"all_atoms": True, "rmsd_classification_cutoff": [2.0]}, pt_state=None)
        == "confidence"
    )
    assert (
        detect_model_role({"all_atoms": True}, pt_state={"confidence_predictor.0.weight": None})
        == "confidence"
    )
    assert (
        detect_model_role({"all_atoms": True}, pt_state={"tr_final_layer.0.weight": None})
        == "score"
    )

    # Supported config validation
    _validate_supported_config(_FALLBACK_POCKET_SCORE_PARAMS, "score")
    with pytest.raises(ValueError, match="flexible_sidechains"):
        _validate_supported_config(
            {**_FALLBACK_POCKET_SCORE_PARAMS, "flexible_sidechains": True}, "score"
        )
    with pytest.raises(ValueError, match="sidechain"):
        _validate_supported_config(
            {**_FALLBACK_POCKET_SCORE_PARAMS, "sidechain_loss_weight": 0.5}, "score"
        )
    with pytest.raises(ValueError, match="include_miscellaneous_atoms"):
        _validate_supported_config({"all_atoms": False, "include_miscellaneous_atoms": True}, "score")

    # Legacy YAML with !!python/tuple -> sanitized -> yaml.safe_load round-trip
    raw_legacy = tmp_path / "legacy_params.yml"
    raw_legacy.write_text(
        "all_atoms: true\n"
        "ns: 60\n"
        "nv: 10\n"
        "num_conv_layers: 6\n"
        "sh_lmax: 1\n"
        "pocket_grid: !!python/tuple\n"
        "  - 1.0\n"
        "  - 2.0\n",
        encoding="utf-8",
    )
    with pytest.raises(yaml.constructor.ConstructorError):
        yaml.safe_load(raw_legacy.read_text(encoding="utf-8"))

    unsafe_cfg = load_model_config(raw_legacy, allow_unsafe_yaml=True)
    assert unsafe_cfg.raw["pocket_grid"] == (1.0, 2.0)

    clean_out = tmp_path / "sanitized_params.yml"
    sanitized = sanitize_yaml_data(
        {
            **unsafe_cfg.raw,
            "np_val": np.float32(3.5),
            "path_val": Path("models/pocket"),
            "set_val": {"b", "a"},
        }
    )
    verified = _write_sanitized_model_config(sanitized, clean_out)
    text = clean_out.read_text(encoding="utf-8")
    assert "!!python/" not in text
    safe_loaded = yaml.safe_load(text)
    assert safe_loaded["pocket_grid"] == [1.0, 2.0]
    assert safe_loaded["path_val"] == "models/pocket"
    assert verified.all_atoms is True and verified.ns == 60


@requires_mlx
def test_weights_scoped_hf_download_custom_repo_mismatch_and_score_only(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify cfg.type-scoped HF downloads, custom repo isolation, score-only & mismatch guards."""
    import huggingface_hub

    from diffdock_mlx.nn.confidence_model import DiffDockConfidenceModel
    from diffdock_mlx.nn.pocket_score_model import DiffDockAllAtomScoreModel
    from diffdock_mlx.nn.score_model import DiffDockScoreModel
    from diffdock_mlx.nn.weights import (
        DEFAULT_HF_REPO_ID,
        load_score_and_confidence_models,
        resolve_model_dirs,
    )

    tiny_pocket_score = {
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
    tiny_pocket_conf = {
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
        "rmsd_classification_cutoff": 2.0,
        "sc_rmsd_classification_cutoff": 1.0,
        "flexible_sidechains": True,
        "dropout": 0.0,
        "confidence_dropout": 0.0,
    }

    calls: list[dict[str, Any]] = []

    def _fake_snapshot_download(**kwargs: Any) -> str:
        calls.append(dict(kwargs))
        dst = Path(kwargs["local_dir"])
        repo_id = kwargs["repo_id"]
        allow = kwargs.get("allow_patterns") or []
        if repo_id == DEFAULT_HF_REPO_ID and allow == ["pocket/**"]:
            _write_tiny_model_leaf(dst / "pocket" / "score_model", tiny_pocket_score, DiffDockAllAtomScoreModel)
            _write_tiny_model_leaf(dst / "pocket" / "confidence_model", tiny_pocket_conf, DiffDockConfidenceModel)
        elif repo_id == "custom-org/nested-pocket":
            _write_tiny_model_leaf(dst / "pocket" / "score_model", tiny_pocket_score, DiffDockAllAtomScoreModel)
        elif repo_id == "custom-org/flat-pocket":
            _write_tiny_model_leaf(dst / "score_model", tiny_pocket_score, DiffDockAllAtomScoreModel)
        else:
            _write_tiny_model_leaf(dst / "score_model", _FALLBACK_BLIND_SCORE_PARAMS, DiffDockScoreModel)
            _write_tiny_model_leaf(dst / "confidence_model", tiny_pocket_conf, DiffDockConfidenceModel)
        return str(dst)

    monkeypatch.setattr(huggingface_hub, "snapshot_download", _fake_snapshot_download)

    dl_dir = tmp_path / "dl_models"

    # 1. Blind download: excludes pocket/**
    cfg_blind = load_inference_config(cli_overrides={"type": "blind", "download_dir": str(dl_dir)})
    b_score, b_conf = resolve_model_dirs(cfg_blind, require_confidence=True)
    assert b_score == dl_dir / "score_model"
    assert b_conf == dl_dir / "confidence_model"
    assert len(calls) == 1
    assert calls[0]["repo_id"] == DEFAULT_HF_REPO_ID
    assert calls[0]["ignore_patterns"] == ["pocket/**"]
    assert "pocket/**" not in calls[0]["allow_patterns"]
    assert not (dl_dir / "pocket").exists()

    # 2. Pocket download on Tlint101/DiffDock-MLX: pulls ONLY pocket/**
    cfg_pocket = load_inference_config(cli_overrides={"type": "pocket", "download_dir": str(dl_dir)})
    p_score, p_conf = resolve_model_dirs(cfg_pocket, require_confidence=True)
    assert p_score == dl_dir / "pocket" / "score_model"
    assert p_conf == dl_dir / "pocket" / "confidence_model"
    assert len(calls) == 2
    assert calls[1]["repo_id"] == DEFAULT_HF_REPO_ID
    assert calls[1]["allow_patterns"] == ["pocket/**"]
    assert Path(calls[1]["local_dir"]) == dl_dir

    # Second pocket call reuses local <download_dir>/pocket with zero network calls
    p_score2, p_conf2 = resolve_model_dirs(cfg_pocket, require_confidence=True)
    assert (p_score2, p_conf2) == (p_score, p_conf)
    assert len(calls) == 2

    # 3. Custom hf_repo_id in pocket mode: isolated dir, resolves both nested & flat, score-only -> None conf
    cfg_custom_nested = load_inference_config(
        cli_overrides={
            "type": "pocket",
            "download_dir": str(dl_dir),
            "hf_repo_id": "custom-org/nested-pocket",
        }
    )
    cn_score, cn_conf = resolve_model_dirs(cfg_custom_nested, require_confidence=True)
    assert cn_score == dl_dir / "pocket" / "custom-org__nested-pocket" / "pocket" / "score_model"
    assert cn_conf is None  # score-only pocket bundle returns None cleanly!
    assert (dl_dir / "score_model" / "model.safetensors").is_file()  # blind untouched

    cfg_custom_flat = load_inference_config(
        cli_overrides={
            "type": "pocket",
            "download_dir": str(dl_dir),
            "hf_repo_id": "custom-org/flat-pocket",
        }
    )
    cf_score, cf_conf = resolve_model_dirs(cfg_custom_flat, require_confidence=True)
    assert cf_score == dl_dir / "pocket" / "custom-org__flat-pocket" / "score_model"
    assert cf_conf is None

    # 4. Blind / pocket config mismatch guards raise ValueError
    cfg_wrong_blind = load_inference_config(
        cli_overrides={"type": "blind", "model_dir": str(dl_dir / "pocket")}
    )
    with pytest.raises(ValueError, match="Docking type 'blind' requires"):
        load_score_and_confidence_models(cfg_wrong_blind, load_confidence=False)

    cfg_wrong_pocket = load_inference_config(
        cli_overrides={"type": "pocket", "score_model_dir": str(dl_dir / "score_model")}
    )
    with pytest.raises(ValueError, match="Docking type 'pocket' requires"):
        load_score_and_confidence_models(cfg_wrong_pocket, load_confidence=False)

    # 5. Valid score-only pocket load succeeds and returns (DiffDockAllAtomScoreModel, cfg, None, None)
    sm, scfg, cm, ccfg = load_score_and_confidence_models(cfg_custom_flat, load_confidence=True)
    assert isinstance(sm, DiffDockAllAtomScoreModel)
    assert scfg.all_atoms is True
    assert cm is None and ccfg is None


# ---------------------------------------------------------------------------
# 6. Config, CSV, CLI & Unified DiffDock API
# ---------------------------------------------------------------------------


def test_pocket_config_defaults_and_three_tier_precedence(tmp_path: Path) -> None:
    """Pocket defaults apply ONLY when type=='pocket'; 3-tier precedence bundled < YAML < CLI holds."""
    assert VALID_DOCKING_TYPES == ("blind", "pocket")

    # Blind keeps bundled defaults untouched
    cfg_blind = load_inference_config()
    assert cfg_blind.type == "blind"
    assert cfg_blind.actual_steps == 19
    assert cfg_blind.initial_noise_std_proportion > 1.0
    assert cfg_blind.temp_sampling_tr > 1.0
    assert cfg_blind.temp_psi_tr > 0.0

    # Pocket activates POCKET_DEFAULT_INFERENCE_ARGS automatically
    cfg_pocket = load_inference_config(cli_overrides={"type": "pocket"})
    assert cfg_pocket.type == "pocket"
    for key, expected in POCKET_DEFAULT_INFERENCE_ARGS.items():
        assert getattr(cfg_pocket, key) == expected, f"Mismatch on pocket default {key}"

    # 3-tier precedence: bundled < pocket defaults < YAML < explicit CLI
    yaml_path = tmp_path / "pocket.yaml"
    yaml_path.write_text(
        "type: pocket\n"
        "ref_ligand: /data/ref.sdf\n"
        "pocket_buffer: 12.5\n"
        "actual_steps: 14\n"
        "temp_sampling_tr: 1.25\n"
        "include_hetatm: true\n"
        "skip_confidence: true\n",
        encoding="utf-8",
    )
    cfg_yaml = load_inference_config(
        config_path=yaml_path,
        cli_overrides={"actual_steps": None, "pocket_buffer": None, "skip_confidence": None},
    )
    assert cfg_yaml.type == "pocket"
    assert cfg_yaml.ref_ligand == "/data/ref.sdf"
    assert cfg_yaml.pocket_buffer == 12.5
    assert cfg_yaml.actual_steps == 14
    assert cfg_yaml.temp_sampling_tr == 1.25
    assert cfg_yaml.temp_sampling_rot == 1.0  # pocket default preserved
    assert cfg_yaml.temp_psi_tr == 0.0  # pocket default preserved
    assert cfg_yaml.include_hetatm is True
    assert cfg_yaml.skip_confidence is True

    cfg_cli = load_inference_config(
        config_path=yaml_path,
        cli_overrides={
            "actual_steps": 8,
            "pocket_buffer": 8.0,
            "include_hetatm": False,
            "skip_confidence": False,
            "pocket_center": "-10.5, 4.25, -2.0",
        },
    )
    assert cfg_cli.actual_steps == 8
    assert cfg_cli.pocket_buffer == 8.0
    assert cfg_cli.include_hetatm is False
    assert cfg_cli.skip_confidence is False
    assert cfg_cli.pocket_center == (-10.5, 4.25, -2.0)
    assert cfg_cli.ref_ligand is None

    # Validation guards
    with pytest.raises(ValueError, match="Unsupported type"):
        load_inference_config(cli_overrides={"type": "flexible"})
    with pytest.raises(ValueError, match="pocket_buffer"):
        load_inference_config(cli_overrides={"pocket_buffer": -1.0})
    with pytest.raises(ValueError, match="pocket_center"):
        load_inference_config(cli_overrides={"pocket_center": "1.0,nan,3.0"})


def test_pocket_config_cli_ref_ligand_vs_pocket_center_precedence(tmp_path: Path) -> None:
    """Explicit CLI ref_ligand or pocket_center clears the complementary YAML pocket field."""
    yaml_center = tmp_path / "yaml_center.yaml"
    yaml_center.write_text(
        "type: pocket\npocket_center: [10, 20, 30]\n",
        encoding="utf-8",
    )
    yaml_ref = tmp_path / "yaml_ref.yaml"
    yaml_ref.write_text(
        "type: pocket\nref_ligand: target1.sdf\n",
        encoding="utf-8",
    )

    # 1. YAML pocket_center + CLI ref_ligand (pocket_center=None, matching argparse) -> clears pocket_center
    cfg_cli_ref = load_inference_config(
        config_path=yaml_center,
        cli_overrides={"ref_ligand": "target2.sdf", "pocket_center": None},
    )
    assert cfg_cli_ref.ref_ligand == "target2.sdf"
    assert cfg_cli_ref.pocket_center is None

    # 2. YAML ref_ligand + CLI pocket_center (ref_ligand=None) -> clears ref_ligand
    cfg_cli_center = load_inference_config(
        config_path=yaml_ref,
        cli_overrides={"pocket_center": "5.0,6.0,7.0", "ref_ligand": None},
    )
    assert cfg_cli_center.pocket_center == (5.0, 6.0, 7.0)
    assert cfg_cli_center.ref_ligand is None

    # 3. CLI specifies both ref_ligand and pocket_center -> both preserved
    cfg_cli_both = load_inference_config(
        config_path=yaml_center,
        cli_overrides={"ref_ligand": "target2.sdf", "pocket_center": "1.0,2.0,3.0"},
    )
    assert cfg_cli_both.ref_ligand == "target2.sdf"
    assert cfg_cli_both.pocket_center == (1.0, 2.0, 3.0)

    # 4. YAML specifies pocket_center or ref_ligand and CLI specifies neither -> YAML values preserved
    cfg_yaml_center = load_inference_config(
        config_path=yaml_center,
        cli_overrides={"ref_ligand": None, "pocket_center": None},
    )
    assert cfg_yaml_center.pocket_center == (10.0, 20.0, 30.0)
    assert cfg_yaml_center.ref_ligand is None

    cfg_yaml_ref = load_inference_config(
        config_path=yaml_ref,
        cli_overrides={"ref_ligand": None, "pocket_center": None},
    )
    assert cfg_yaml_ref.ref_ligand == "target1.sdf"
    assert cfg_yaml_ref.pocket_center is None


def test_batch_csv_and_dataframe_pocket_columns(tmp_path: Path) -> None:
    """Verify CSV/DataFrame ref_ligand & pocket_center_{x,y,z} parsing, all-or-none, and results.csv."""
    csv_path = tmp_path / "pocket_batch.csv"
    csv_path.write_text(
        "Name,SMILES,REF_LIGAND,Pocket_Center_X,pocket_center_y,POCKET_CENTER_Z,series\n"
        "mol_shared,c1ccccc1,,,,,S1\n"
        "mol_ref,CC(=O)O,/data/site1.sdf,,,,S2\n"
        "mol_xyz,CCN,,-12.5,60.25,-4.0,S3\n",
        encoding="utf-8",
    )
    entries, cols = load_batch_csv(csv_path, default_protein_path=str(PDB_6MOA))
    assert cols == [
        "Name",
        "SMILES",
        "REF_LIGAND",
        "Pocket_Center_X",
        "pocket_center_y",
        "POCKET_CENTER_Z",
        "series",
    ]
    assert len(entries) == 3
    assert entries[0].ref_ligand is None and entries[0].pocket_center is None
    assert entries[1].ref_ligand == "/data/site1.sdf" and entries[1].pocket_center is None
    assert entries[2].ref_ligand is None and entries[2].pocket_center == (-12.5, 60.25, -4.0)

    # Verbatim column preservation in BatchResultsCSVWriter (results.csv)
    out_csv = tmp_path / "results.csv"
    pose_dummy = PoseResult(
        rank=1,
        confidence=None,
        sdf_path=tmp_path / "mol_xyz.sdf",
        vina_affinity=-6.5,
        vina_inter=-7.0,
        vina_intra=0.5,
    )
    with BatchResultsCSVWriter(out_csv, cols) as writer:
        writer.write_poses(entries[2].row_data, [pose_dummy])
    with out_csv.open(encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 1
    assert rows[0]["Pocket_Center_X"] == "-12.5"
    assert rows[0]["series"] == "S3"
    assert rows[0]["diffdock_confidence"] == ""
    assert rows[0]["vina_affinity"] == "-6.500"

    # Duck-typed DataFrame support (incl. float NaN treated as blank)
    class _MiniDF:
        def __init__(self, columns: list[str], rows_data: list[dict[str, Any]]) -> None:
            self.columns = columns
            self._rows = rows_data

        def to_dict(self, orient: str = "records") -> list[dict[str, Any]]:
            assert orient == "records"
            return list(self._rows)

    df_entries, _ = load_batch_dataframe(
        _MiniDF(
            ["name", "smiles", "ref_ligand", "pocket_center_x", "pocket_center_y", "pocket_center_z"],
            [
                {
                    "name": "d1",
                    "smiles": "c1ccccc1",
                    "ref_ligand": float("nan"),
                    "pocket_center_x": 1.5,
                    "pocket_center_y": -2.5,
                    "pocket_center_z": 3.5,
                }
            ],
        ),
        default_protein_path=str(PDB_6MOA),
    )
    assert df_entries[0].ref_ligand is None
    assert df_entries[0].pocket_center == (1.5, -2.5, 3.5)

    # Blank sentinel CSV cells ("NaN" / "nan" / "None", e.g. pandas na_rep="NaN" exports)
    na_rep_csv = tmp_path / "na_rep.csv"
    na_rep_csv.write_text(
        "name,smiles,ref_ligand,pocket_center_x,pocket_center_y,pocket_center_z\n"
        "m_nan,c1ccccc1,NaN,NaN,nan, NaN \n"
        "m_none,CC(=O)O,None,None,none,None\n"
        "m_mix,CCN,,NaN,None,\n",
        encoding="utf-8",
    )
    na_entries, _ = load_batch_csv(na_rep_csv, default_protein_path=str(PDB_6MOA))
    assert [e.complex_name for e in na_entries] == ["m_nan", "m_none", "m_mix"]
    for entry in na_entries:
        assert entry.ref_ligand is None
        assert entry.pocket_center is None

    # All-or-none rejection (partial axes populated)
    bad_partial = tmp_path / "bad_partial.csv"
    bad_partial.write_text(
        "name,smiles,pocket_center_x,pocket_center_y,pocket_center_z\n"
        "m1,c1ccccc1,1.0,2.0,\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="pocket_center"):
        load_batch_csv(bad_partial, default_protein_path=str(PDB_6MOA))

    # Partial populated + "NaN" / "None" sentinel still violates all-or-none
    for idx, sentinel in enumerate(("NaN", "nan", "None")):
        bad_sentinel = tmp_path / f"bad_partial_sentinel_{idx}.csv"
        bad_sentinel.write_text(
            "name,smiles,pocket_center_x,pocket_center_y,pocket_center_z\n"
            f"m1,c1ccccc1,1.0,{sentinel},3.0\n",
            encoding="utf-8",
        )
        with pytest.raises(ValueError, match="incomplete pocket_center"):
            load_batch_csv(bad_sentinel, default_protein_path=str(PDB_6MOA))

    # Partial header (missing pocket_center_z column entirely)
    bad_header = tmp_path / "bad_header.csv"
    bad_header.write_text(
        "name,smiles,pocket_center_x,pocket_center_y\nm1,c1ccccc1,1.0,2.0\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="pocket_center"):
        load_batch_csv(bad_header, default_protein_path=str(PDB_6MOA))

    # Non-finite and non-numeric rejection (inf / -inf / abc)
    for bad_val in ("inf", "-inf", "abc"):
        bad_num = tmp_path / f"bad_{bad_val}.csv"
        bad_num.write_text(
            "name,smiles,pocket_center_x,pocket_center_y,pocket_center_z\n"
            f"m1,c1ccccc1,1.0,{bad_val},3.0\n",
            encoding="utf-8",
        )
        with pytest.raises(ValueError, match="pocket_center"):
            load_batch_csv(bad_num, default_protein_path=str(PDB_6MOA))


def test_cli_pocket_flags_fail_fast_ast_and_lazy_imports() -> None:
    """Verify pocket CLI flags (incl. negative -X), fail-fast, zero builtin type(), lazy imports."""
    import diffdock_mlx.cli as cli_mod

    parser = cli_mod.build_arg_parser()
    empty = parser.parse_args([])
    for attr in ("type", "ref_ligand", "pocket_center", "pocket_buffer", "include_hetatm", "skip_confidence"):
        assert getattr(empty, attr) is None

    # Negative X coordinate supported both as `--pocket_center -X,Y,Z` and `--pocket_center=-X,Y,Z`
    parsed_space = parser.parse_args(
        [
            "--type",
            "pocket",
            "--ref_ligand",
            "ref.sdf",
            "--pocket_center",
            "-12.5,4.25,-0.75",
            "--pocket_buffer",
            "12.0",
            "--include_hetatm",
            "true",
            "--skip_confidence",
        ]
    )
    assert parsed_space.type == "pocket"
    assert parsed_space.ref_ligand == "ref.sdf"
    assert parsed_space.pocket_center == (-12.5, 4.25, -0.75)
    assert parsed_space.pocket_buffer == 12.0
    assert parsed_space.include_hetatm is True
    assert parsed_space.skip_confidence is True

    parsed_eq = parser.parse_args(
        ["--pocket_center=-7.5,60.25,-4.5", "--skip_confidence", "false"]
    )
    assert parsed_eq.pocket_center == (-7.5, 60.25, -4.5)
    assert parsed_eq.skip_confidence is False

    # Fail-fast on missing pocket site BEFORE loading any weights
    cfg_missing_site = load_inference_config(
        cli_overrides={
            "type": "pocket",
            "protein_path": str(PDB_6MOA),
            "ligand": "c1ccccc1",
            "model_dir": "/nonexistent/should_not_load",
        }
    )
    with pytest.raises(ValueError, match="ref_ligand"):
        cli_mod.run_inference(cfg_missing_site)

    # AST check: ZERO builtin `type(...)` calls in config.py, cli.py, weights.py
    for rel_path in (
        "diffdock_mlx/config.py",
        "diffdock_mlx/cli.py",
        "diffdock_mlx/nn/weights.py",
    ):
        src = (REPO_ROOT / rel_path).read_text(encoding="utf-8")
        tree = ast.parse(src, filename=rel_path)
        type_calls = [
            node.lineno
            for node in ast.walk(tree)
            if isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name)
            and node.func.id == "type"
        ]
        assert not type_calls, f"Found forbidden builtin type() calls in {rel_path}: lines {type_calls}"

    # Strict lazy-import subprocess check: importing diffdock_mlx.cli must NOT import heavy/PyTorch deps
    code = (
        "import sys; "
        "import diffdock_mlx.cli; "
        "forbidden = ('torch', 'vina_metal', 'meeko', 'pandas', 'posebusters', 'prody', 'esm'); "
        "loaded = [m for m in sys.modules if any(m == p or m.startswith(p + '.') for p in forbidden)]; "
        "assert not loaded, f'Eagerly imported forbidden modules: {loaded}'"
    )
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)
    assert proc.returncode == 0, f"Lazy import purity check failed:\n{proc.stderr}"


# ---------------------------------------------------------------------------
# 7. Live Metal GPU Pocket E2E Tests (auto-skip if pocket weights absent)
# ---------------------------------------------------------------------------


@pytest.mark.slow
@requires_mlx
def test_e2e_pocket_docking_single_with_confidence_vina_and_pb(tmp_path: Path) -> None:
    """Full 20-step DiffDock(type='pocket') E2E on 6moa with confidence, VinaMetal & PoseBusters."""
    pocket_dir = _require_pocket_weights()
    from diffdock_mlx import DiffDock

    dd = DiffDock(
        protein_pdb=PDB_6MOA,
        type="pocket",
        ref_ligand=LIG_6MOA,
        model_dir=pocket_dir,
        download_dir=REPO_ROOT / "models",
        poses=2,
        batch_size=2,
        seed=42,
        inference_steps=20,
        vina_score=True,
        posebusters=True,
    )
    assert dd.type == "pocket"
    assert dd.cfg.effective_steps == 20
    assert dd.conf_model is not None

    out_dir = tmp_path / "single_pocket"
    results = dd.dock(out_dir=out_dir, ligand=LIG_6MOA, complex_name="6moa_pocket")
    assert len(results) == 2
    sdf_path = results[0][1]
    assert sdf_path == out_dir / "6moa_pocket.sdf" and sdf_path.is_file()

    mols = [m for m in Chem.SDMolSupplier(str(sdf_path), removeHs=False) if m is not None]
    assert len(mols) == 2

    crystal_center = extract_ref_ligand_xyz(LIG_6MOA).mean(axis=0)
    for rank_idx, mol in enumerate(mols, start=1):
        assert mol.HasProp("DIFFDOCK_CONFIDENCE")
        assert mol.HasProp("VINA_AFFINITY")
        assert mol.HasProp("VINA_INTER")
        assert mol.HasProp("VINA_INTRA")
        assert mol.HasProp("PB_VALID")
        assert int(mol.GetProp("POSE_RANK")) == rank_idx
        assert math.isfinite(float(mol.GetProp("DIFFDOCK_CONFIDENCE")))
        assert math.isfinite(float(mol.GetProp("VINA_AFFINITY")))
        # Uncentered world-frame pose should stay near the 6moa binding pocket
        pose_xyz = np.asarray(mol.GetConformer().GetPositions(), dtype=np.float32)
        heavy_idx = [a.GetIdx() for a in mol.GetAtoms() if a.GetAtomicNum() != 1]
        dist_to_crystal = float(np.linalg.norm(pose_xyz[heavy_idx].mean(axis=0) - crystal_center))
        assert dist_to_crystal < 8.0, f"Pocket pose drifted {dist_to_crystal:.2f} A from pocket"


@pytest.mark.slow
@requires_mlx
def test_e2e_pocket_batch_dock_shared_and_per_row_sites_single_parse(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Batch pocket docking supports shared/per-row ref_ligand & pocket_center with 1 PDB parse."""
    pocket_dir = _require_pocket_weights()
    import diffdock_mlx.featurization.protein as prot_mod
    import diffdock_mlx.io.posebusters as pb_mod
    from diffdock_mlx import DiffDock

    parse_calls = 0
    orig_parse = prot_mod.parse_receptor_pdb

    def _counted_parse(*args: Any, **kwargs: Any) -> ReceptorData:
        nonlocal parse_calls
        parse_calls += 1
        return orig_parse(*args, **kwargs)

    pb_rec_calls = 0
    orig_load_rec_mol = pb_mod.load_receptor_mol

    def _counted_pb_rec(*args: Any, **kwargs: Any) -> Any:
        nonlocal pb_rec_calls
        pb_rec_calls += 1
        return orig_load_rec_mol(*args, **kwargs)

    monkeypatch.setattr(prot_mod, "parse_receptor_pdb", _counted_parse)
    monkeypatch.setattr(pb_mod, "load_receptor_mol", _counted_pb_rec)

    crystal_center = extract_ref_ligand_xyz(LIG_6MOA).mean(axis=0)
    batch_csv = tmp_path / "pocket_mix.csv"
    batch_csv.write_text(
        "name,smiles,ref_ligand,pocket_center_x,pocket_center_y,pocket_center_z,series_id\n"
        "lig_shared,c1ccccc1,,,,,S-1\n"
        f"lig_per_row_ref,CC(=O)Oc1ccccc1C(=O)O,{LIG_6MOA},,,,S-2\n"
        f"lig_per_row_xyz,CN1C=NC2=C1C(=O)N(C(=O)N2C)C,,{crystal_center[0]:.3f},{crystal_center[1]:.3f},{crystal_center[2]:.3f},S-3\n",
        encoding="utf-8",
    )

    dd = DiffDock(
        protein_pdb=PDB_6MOA,
        type="pocket",
        ref_ligand=LIG_6MOA,
        model_dir=pocket_dir,
        download_dir=REPO_ROOT / "models",
        poses=2,
        batch_size=2,
        inference_steps=4,
        actual_steps=4,
        seed=42,
        vina_score=True,
        posebusters=True,
    )
    out_dir = tmp_path / "batch_out"
    dd.batch_dock(out_dir=out_dir, ligands=batch_csv)

    # Full receptor parsed & PoseBusters receptor loaded strictly ONCE across all 3 complexes
    assert parse_calls == 1, f"Expected 1 parse_receptor_pdb call, got {parse_calls}"
    assert pb_rec_calls == 1, f"Expected 1 load_receptor_mol call, got {pb_rec_calls}"

    results_csv = out_dir / "results.csv"
    assert results_csv.is_file()
    with results_csv.open(encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 6
    assert {r["series_id"] for r in rows} == {"S-1", "S-2", "S-3"}
    assert all(r["diffdock_confidence"] != "" for r in rows)
    assert all(r["vina_affinity"] != "" for r in rows)
    assert all(r["pb_valid"] in ("True", "False") for r in rows)
    for mol_name in ("lig_shared", "lig_per_row_ref", "lig_per_row_xyz"):
        assert (out_dir / f"{mol_name}.sdf").is_file()


@pytest.mark.slow
@requires_mlx
def test_e2e_pocket_mode_b_explicit_pocket_center_cli(tmp_path: Path) -> None:
    """Mode B explicit --pocket_center X,Y,Z runs end-to-end via CLI cleanly."""
    pocket_dir = _require_pocket_weights()
    import diffdock_mlx.cli as cli_mod

    crystal_center = extract_ref_ligand_xyz(LIG_6MOA).mean(axis=0)
    out_dir = tmp_path / "cli_mode_b"
    cli_mod.main(
        [
            "--type",
            "pocket",
            "--protein_path",
            str(PDB_6MOA),
            "--ligand",
            "c1ccccc1",
            "--complex_name",
            "benzene_mode_b",
            "--pocket_center",
            f"{crystal_center[0]:.3f},{crystal_center[1]:.3f},{crystal_center[2]:.3f}",
            "--pocket_buffer",
            "10.0",
            "--model_dir",
            str(pocket_dir),
            "--download_dir",
            str(REPO_ROOT / "models"),
            "--out_dir",
            str(out_dir),
            "--poses",
            "2",
            "--batch_size",
            "2",
            "--inference_steps",
            "4",
            "--actual_steps",
            "4",
            "--seed",
            "42",
        ]
    )
    sdf_path = out_dir / "benzene_mode_b.sdf"
    assert sdf_path.is_file()
    mols = [m for m in Chem.SDMolSupplier(str(sdf_path), removeHs=False) if m is not None]
    assert len(mols) == 2
    assert all(m.HasProp("VINA_AFFINITY") and m.HasProp("PB_VALID") for m in mols)


@pytest.mark.slow
@requires_mlx
def test_e2e_pocket_score_only_fallback_and_skip_confidence(tmp_path: Path) -> None:
    """skip_confidence=True AND score-only pocket dir auto-rank by Vina with blank confidence."""
    pocket_dir = _require_pocket_weights()
    from diffdock_mlx import DiffDock

    # 1. Explicit skip_confidence=True on paired bundle
    dd_skip = DiffDock(
        protein_pdb=PDB_6MOA,
        type="pocket",
        ref_ligand=LIG_6MOA,
        model_dir=pocket_dir,
        download_dir=REPO_ROOT / "models",
        poses=2,
        batch_size=2,
        inference_steps=4,
        actual_steps=4,
        seed=42,
        skip_confidence=True,
        rank_by="confidence",  # must fall back automatically to Vina ranking
        vina_score=True,
        posebusters=False,
    )
    assert dd_skip.conf_model is None
    res_skip = dd_skip.dock(
        out_dir=tmp_path / "skip_conf_out", ligand="c1ccccc1", complex_name="benzene_skip"
    )
    assert len(res_skip) == 2
    assert all(math.isnan(conf) for conf, _ in res_skip)
    mols_skip = [m for m in Chem.SDMolSupplier(str(res_skip[0][1]), removeHs=False) if m is not None]
    assert all(not m.HasProp("DIFFDOCK_CONFIDENCE") for m in mols_skip)
    vinas_skip = [float(m.GetProp("VINA_AFFINITY")) for m in mols_skip]
    assert vinas_skip == sorted(vinas_skip)

    # 2. Score-only model directory (NO confidence_model/ subdirectory) via batch_dock
    score_only_bundle = tmp_path / "score_only_bundle"
    score_only_bundle.mkdir()
    (score_only_bundle / "score_model").symlink_to(pocket_dir / "score_model")

    batch_csv = tmp_path / "score_only.csv"
    batch_csv.write_text("name,smiles\nbenzene_so,c1ccccc1\n", encoding="utf-8")

    dd_so = DiffDock(
        protein_pdb=PDB_6MOA,
        type="pocket",
        ref_ligand=LIG_6MOA,
        model_dir=score_only_bundle,
        download_dir=REPO_ROOT / "models",
        poses=2,
        batch_size=2,
        inference_steps=4,
        actual_steps=4,
        seed=42,
        rank_by="confidence",
        vina_score=True,
        posebusters=False,
    )
    assert dd_so.conf_model is None
    so_out = tmp_path / "score_only_out"
    dd_so.batch_dock(out_dir=so_out, ligands=batch_csv)

    with (so_out / "results.csv").open(encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 2
    assert all(r["diffdock_confidence"] == "" for r in rows)
    vinas_so = [float(r["vina_affinity"]) for r in rows]
    assert vinas_so == sorted(vinas_so)
    mols_so = [
        m for m in Chem.SDMolSupplier(str(so_out / "benzene_so.sdf"), removeHs=False) if m is not None
    ]
    assert len(mols_so) == 2
    assert all(not m.HasProp("DIFFDOCK_CONFIDENCE") for m in mols_so)
