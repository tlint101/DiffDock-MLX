"""Pure-MLX tests for e3nn-mlx primitives, EquivariantBatchNorm, scatter, and mx.compile.

All tests run unconditionally in ``.venv`` with ZERO PyTorch.
"""

from __future__ import annotations

import math
import subprocess
import sys

import mlx.core as mx
import numpy as np
import pytest
from e3nn_mlx import o3
from mlx import nn
from mlx.utils import tree_flatten

from diffdock_mlx.config import resolve_lm_config as config_resolve_lm_config
from diffdock_mlx.nn.equivariant import (
    EquivariantBatchNorm,
    GaussianSmearing,
    OldTensorProductConvLayer,
    TensorProductConvLayer,
    get_timestep_embedding,
    resolve_lm_config,
    scatter_mean,
    scatter_sum,
    sinusoidal_embedding,
)


def _pad_edges_to_bucket(
    edge_src: np.ndarray,
    edge_dst: np.ndarray,
    edge_vec: np.ndarray,
    edge_weights: np.ndarray,
    n_dst: int,
    bucket_size: int,
) -> tuple[mx.array, mx.array, mx.array, mx.array, mx.array]:
    """Pad edge arrays enforcing all 5 DiffDock-MLX bucket-padding invariants.

    1. Padded ``edge_src = 0`` (always in-bounds for Metal gather).
    2. Padded ``edge_dst = n_dst`` (routed into sink node, sliced ``[:n_dst]``).
    3. Padded ``edge_vec = [1.0, 0.0, 0.0]`` (unit vector, prevents ``0/0 = NaN``).
    4. ``edge_mask`` is ``1.0`` for real edges and ``0.0`` for padded edges.
    5. Downstream degree normalizers in ``scatter_mean`` use ``edge_mask`` only.
    """
    num_real = edge_src.shape[0]
    assert bucket_size >= num_real
    pad_count = bucket_size - num_real

    padded_src = np.concatenate(
        [edge_src, np.zeros((pad_count,), dtype=np.int32)], axis=0
    )
    padded_dst = np.concatenate(
        [edge_dst, np.full((pad_count,), n_dst, dtype=np.int32)], axis=0
    )
    pad_vecs = np.tile(np.array([[1.0, 0.0, 0.0]], dtype=np.float32), (pad_count, 1))
    padded_vec = np.concatenate([edge_vec, pad_vecs], axis=0)
    pad_w = np.zeros((pad_count, edge_weights.shape[1]), dtype=np.float32)
    padded_w = np.concatenate([edge_weights, pad_w], axis=0)
    edge_mask = np.concatenate(
        [
            np.ones((num_real,), dtype=np.float32),
            np.zeros((pad_count,), dtype=np.float32),
        ],
        axis=0,
    )
    return (
        mx.array(padded_src),
        mx.array(padded_dst),
        mx.array(padded_vec),
        mx.array(padded_w),
        mx.array(edge_mask),
    )


def _make_uvu_spec(
    in1_str: str, sh_str: str, out_filter_str: str
) -> tuple[o3.Irreps, o3.Irreps, o3.Irreps, list[tuple[int, int, int, str, bool]]]:
    """Construct depthwise ``uvu`` TP irreps & instructions matching DiffDock."""
    in1 = o3.Irreps(in1_str)
    sh = o3.Irreps(sh_str)
    out_filter = o3.Irreps(out_filter_str)

    irreps_mid = []
    instructions = []
    for i, (mul, ir_in) in enumerate(in1):
        for j, (_, ir_edge) in enumerate(sh):
            for ir_out in ir_in * ir_edge:
                if ir_out in out_filter:
                    k = len(irreps_mid)
                    irreps_mid.append((mul, ir_out))
                    instructions.append((i, j, k, "uvu", True))

    irreps_mid_obj = o3.Irreps(irreps_mid)
    irreps_mid_sorted, p, _ = irreps_mid_obj.sort()
    instructions_sorted = [
        (i1, i2, p[i_out], mode, train)
        for i1, i2, i_out, mode, train in instructions
    ]
    return in1, sh, irreps_mid_sorted, instructions_sorted


def test_zero_torch_imported_by_runtime_modules():
    """Importing ``diffdock_mlx`` and ``equivariant`` must never pull in ``torch``."""
    code = (
        "import sys, diffdock_mlx, diffdock_mlx.nn.equivariant; "
        "assert 'torch' not in sys.modules, 'torch unexpectedly imported'"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr


def test_spherical_harmonics_mlx_properties():
    """Verify canonical (x, y, z) basis, component norm, and kernel toggle in MLX."""
    # Y_1(e_i) = sqrt(3) * e_i under normalization="component"
    eye = mx.eye(3, dtype=mx.float32)
    y1 = o3.spherical_harmonics(1, eye, normalize=True, normalization="component")
    mx.eval(y1)
    np.testing.assert_allclose(
        np.asarray(y1), math.sqrt(3.0) * np.eye(3, dtype=np.float32), atol=1e-6
    )

    rng = np.random.default_rng(101)
    vecs = mx.array(rng.normal(size=(128, 3)).astype(np.float32))
    sh_irreps = o3.Irreps.spherical_harmonics(2)
    sh_custom = o3.spherical_harmonics(
        sh_irreps, vecs, normalize=True, normalization="component", use_custom_kernel=True
    )
    sh_general = o3.spherical_harmonics(
        sh_irreps, vecs, normalize=True, normalization="component", use_custom_kernel=False
    )
    mx.eval(sh_custom, sh_general)

    arr = np.asarray(sh_custom)
    assert arr.shape == (128, 9)
    # Component normalization invariant: sum_m (Y_m^l)^2 == 2l + 1 for every l
    np.testing.assert_allclose(np.sum(arr[:, 0:1] ** 2, axis=-1), 1.0, atol=1e-5)
    np.testing.assert_allclose(np.sum(arr[:, 1:4] ** 2, axis=-1), 3.0, atol=1e-5)
    np.testing.assert_allclose(np.sum(arr[:, 4:9] ** 2, axis=-1), 5.0, atol=1e-5)
    assert float(np.max(np.abs(arr - np.asarray(sh_general)))) < 1e-6


def test_equivariant_batchnorm_keys_eval_and_o3_equivariance():
    """Verify public state keys, strict loading, (0,) scalar edge case, and O(3) parity."""
    # 1. Mixed irreps (including 0o before 0e and zero-0e final_conv irreps)
    for irreps_str, expected_scalar, expected_feat in [
        ("48x0e + 10x1o + 10x1e + 10x0o", 48, 78),
        ("48x0o + 48x0e", 48, 96),
        ("2x1o + 2x1e", 0, 4),
    ]:
        bn = EquivariantBatchNorm(irreps_str, eps=1e-5)
        expected_shapes = {
            "weight": (expected_feat,),
            "bias": (expected_scalar,),
            "running_mean": (expected_scalar,),
            "running_var": (expected_feat,),
        }
        assert {k: v.shape for k, v in tree_flatten(bn.parameters())} == expected_shapes
        assert {k: v.shape for k, v in tree_flatten(bn.state)} == expected_shapes
        assert {k: v.shape for k, v in tree_flatten(bn.trainable_parameters())} == {
            "weight": (expected_feat,),
            "bias": (expected_scalar,),
        }
        # Strict weight loading works with public PyTorch-matching keys
        bn.load_weights(
            [
                ("weight", mx.ones((expected_feat,), dtype=mx.float32) * 1.5),
                ("bias", mx.ones((expected_scalar,), dtype=mx.float32) * -0.25),
                ("running_mean", mx.ones((expected_scalar,), dtype=mx.float32) * 0.3),
                ("running_var", mx.ones((expected_feat,), dtype=mx.float32) * 2.0),
            ],
            strict=True,
        )
        bn.eval()
        assert not bn.training

        rng = np.random.default_rng(7)
        x = mx.array(rng.normal(size=(16, o3.Irreps(irreps_str).dim)).astype(np.float32))
        y = bn(x)
        mx.eval(y)
        assert y.shape == x.shape
        assert not bool(mx.any(mx.isnan(y)).item())

    # 2. Verify O(3) inversion equivariance: 0e invariant, 0o & 1o flip sign, 1e invariant
    irreps_str = "4x0e + 3x1o + 3x1e + 2x0o"
    bn = EquivariantBatchNorm(irreps_str)
    rng = np.random.default_rng(13)
    bn.load_weights(
        [
            ("weight", mx.array(rng.uniform(0.5, 2.0, size=(12,)).astype(np.float32))),
            ("bias", mx.array(rng.normal(size=(4,)).astype(np.float32))),
            ("running_mean", mx.array(rng.normal(size=(4,)).astype(np.float32))),
            ("running_var", mx.array(rng.uniform(0.2, 3.0, size=(12,)).astype(np.float32))),
        ],
        strict=True,
    )
    bn.eval()

    x_np = rng.normal(size=(10, o3.Irreps(irreps_str).dim)).astype(np.float32)
    # Apply spatial inversion: 0e (+1), 1o (-1), 1e (+1), 0o (-1)
    parity_signs = np.array(
        [1.0] * 4 + [-1.0] * 9 + [1.0] * 9 + [-1.0] * 2, dtype=np.float32
    )
    y_orig = bn(mx.array(x_np))
    y_inv = bn(mx.array(x_np * parity_signs))
    mx.eval(y_orig, y_inv)
    max_parity_err = float(
        np.max(np.abs(np.asarray(y_inv) - np.asarray(y_orig) * parity_signs))
    )
    assert max_parity_err < 1e-6

    # 3. Verify SO(3) rotation equivariance for 1o and 1e vectors
    angles = rng.uniform(0, 2 * np.pi, size=(3,))
    rot = np.asarray(
        o3.angles_to_matrix(mx.array(angles[0]), mx.array(angles[1]), mx.array(angles[2]))
    )
    x_rot = x_np.copy()
    # Rotate 3x1o (cols 4:13) and 3x1e (cols 13:22)
    x_rot[:, 4:13] = (x_np[:, 4:13].reshape(10, 3, 3) @ rot.T).reshape(10, 9)
    x_rot[:, 13:22] = (x_np[:, 13:22].reshape(10, 3, 3) @ rot.T).reshape(10, 9)
    y_rot = bn(mx.array(x_rot))
    mx.eval(y_rot)

    y_orig_np = np.asarray(y_orig)
    expected_y_rot = y_orig_np.copy()
    expected_y_rot[:, 4:13] = (y_orig_np[:, 4:13].reshape(10, 3, 3) @ rot.T).reshape(10, 9)
    expected_y_rot[:, 13:22] = (y_orig_np[:, 13:22].reshape(10, 3, 3) @ rot.T).reshape(10, 9)
    assert float(np.max(np.abs(np.asarray(y_rot) - expected_y_rot))) < 1e-5


def test_scatter_unpadded_vs_bucket_padded_mlx():
    """Verify scatter_sum & scatter_mean match unpadded vs bucket-padded within 1e-6."""
    rng = np.random.default_rng(2024)
    n_src = 20
    n_dst = 15  # Leave nodes 13, 14 intentionally isolated (0 incoming edges)
    num_real_edges = 43
    bucket_size = 128

    in_irreps = o3.Irreps("8x0e + 4x1o + 4x1e")
    sh_irreps = o3.Irreps.spherical_harmonics(2)
    out_irreps = o3.Irreps("8x0e + 4x1o + 4x1e + 4x0o")
    tp = o3.FullyConnectedTensorProduct(
        in_irreps, sh_irreps, out_irreps, shared_weights=False, internal_weights=False
    )
    ebn = EquivariantBatchNorm(out_irreps)
    ebn.load_weights(
        [
            ("weight", mx.array(rng.uniform(0.5, 1.5, size=(out_irreps.num_irreps,)).astype(np.float32))),
            ("bias", mx.array(rng.normal(size=(8,)).astype(np.float32))),
            ("running_mean", mx.array(rng.normal(size=(8,)).astype(np.float32))),
            ("running_var", mx.array(rng.uniform(0.5, 2.0, size=(out_irreps.num_irreps,)).astype(np.float32))),
        ],
        strict=True,
    )
    ebn.eval()

    edge_src = rng.integers(0, n_src, size=(num_real_edges,), dtype=np.int32)
    edge_dst = rng.integers(0, n_dst - 2, size=(num_real_edges,), dtype=np.int32)
    edge_vec = rng.normal(size=(num_real_edges, 3)).astype(np.float32)
    edge_w = rng.normal(size=(num_real_edges, tp.weight_numel)).astype(np.float32)
    node_feat = mx.array(rng.normal(size=(n_src, in_irreps.dim)).astype(np.float32))

    # Unpadded path
    sh_unpad = o3.spherical_harmonics(
        sh_irreps, mx.array(edge_vec), normalize=True, normalization="component"
    )
    msg_unpad = tp(node_feat[mx.array(edge_src)], sh_unpad, mx.array(edge_w))
    sum_unpad = scatter_sum(msg_unpad, mx.array(edge_dst), dim_size=n_dst)
    mean_unpad = scatter_mean(msg_unpad, mx.array(edge_dst), dim_size=n_dst)
    bn_unpad = ebn(mean_unpad)

    # Bucket-padded path (all 5 invariants)
    p_src, p_dst, p_vec, p_w, p_mask = _pad_edges_to_bucket(
        edge_src, edge_dst, edge_vec, edge_w, n_dst=n_dst, bucket_size=bucket_size
    )
    sh_pad = o3.spherical_harmonics(
        sh_irreps, p_vec, normalize=True, normalization="component"
    )
    msg_pad = tp(node_feat[p_src], sh_pad, p_w)
    sum_pad = scatter_sum(msg_pad, p_dst, dim_size=n_dst, edge_mask=p_mask)
    mean_pad = scatter_mean(msg_pad, p_dst, dim_size=n_dst, edge_mask=p_mask)
    bn_pad = ebn(mean_pad)

    mx.eval(sum_unpad, sum_pad, mean_unpad, mean_pad, bn_unpad, bn_pad)

    assert not bool(mx.any(mx.isnan(sum_pad)).item())
    assert not bool(mx.any(mx.isnan(mean_pad)).item())
    assert float(np.max(np.abs(np.asarray(sum_unpad) - np.asarray(sum_pad)))) < 1e-6
    assert float(np.max(np.abs(np.asarray(mean_unpad) - np.asarray(mean_pad)))) < 1e-6
    assert float(np.max(np.abs(np.asarray(bn_unpad) - np.asarray(bn_pad)))) < 1e-6

    # Isolated nodes (13, 14) must be strictly zero after scatter_sum and scatter_mean
    np.testing.assert_array_equal(np.asarray(sum_pad)[n_dst - 2 :], 0.0)
    np.testing.assert_array_equal(np.asarray(mean_pad)[n_dst - 2 :], 0.0)

    # Empty edge array (E == 0) must return zeros cleanly
    empty_msg = mx.zeros((0, out_irreps.dim), dtype=mx.float32)
    empty_idx = mx.zeros((0,), dtype=mx.int32)
    empty_sum = scatter_sum(empty_msg, empty_idx, dim_size=n_dst)
    empty_mean = scatter_mean(empty_msg, empty_idx, dim_size=n_dst)
    mx.eval(empty_sum, empty_mean)
    assert empty_sum.shape == (n_dst, out_irreps.dim)
    assert empty_mean.shape == (n_dst, out_irreps.dim)
    np.testing.assert_array_equal(np.asarray(empty_sum), 0.0)
    np.testing.assert_array_equal(np.asarray(empty_mean), 0.0)


@pytest.mark.parametrize("bucket_size", [64, 128, 512, 1024])
def test_mx_compile_compatibility_pipeline(bucket_size: int):
    """Verify mx.compile around SH + FCTP + uvu TP + FullTP + scatter + EquivBN."""
    rng = np.random.default_rng(300 + bucket_size)
    n_nodes = 32
    num_real = min(48, bucket_size - 8)

    in_irreps = o3.Irreps("12x0e + 4x1o + 4x1e + 4x0o")
    sh_irreps = o3.Irreps.spherical_harmonics(2)
    out_irreps = o3.Irreps("12x0e + 4x1o + 4x1e + 4x0o")

    fctp = o3.FullyConnectedTensorProduct(
        in_irreps, sh_irreps, out_irreps, shared_weights=False, internal_weights=False
    )
    _, _, uvu_out, uvu_instr = _make_uvu_spec(
        "12x0e + 4x1o + 4x1e", "1x0e + 1x1o + 1x2e", "0e + 0o + 1o + 1e"
    )
    tp_uvu = o3.TensorProduct(
        o3.Irreps("12x0e + 4x1o + 4x1e"),
        sh_irreps,
        uvu_out,
        uvu_instr,
        shared_weights=False,
        internal_weights=False,
    )
    full_tp = o3.FullTensorProduct(sh_irreps, o3.Irreps("2e"))
    ebn = EquivariantBatchNorm(out_irreps)
    ebn.load_weights(
        [
            ("weight", mx.array(rng.uniform(0.5, 1.5, size=(out_irreps.num_irreps,)).astype(np.float32))),
            ("bias", mx.array(rng.normal(size=(12,)).astype(np.float32))),
            ("running_mean", mx.array(rng.normal(size=(12,)).astype(np.float32))),
            ("running_var", mx.array(rng.uniform(0.3, 2.0, size=(out_irreps.num_irreps,)).astype(np.float32))),
        ],
        strict=True,
    )
    ebn.eval()

    node_x = mx.array(rng.normal(size=(n_nodes, in_irreps.dim)).astype(np.float32))
    node_x_uvu = node_x[:, : o3.Irreps("12x0e + 4x1o + 4x1e").dim]
    edge_src = rng.integers(0, n_nodes, size=(num_real,), dtype=np.int32)
    edge_dst = rng.integers(0, n_nodes, size=(num_real,), dtype=np.int32)
    edge_vec = rng.normal(size=(num_real, 3)).astype(np.float32)
    w_fc = rng.normal(size=(num_real, fctp.weight_numel)).astype(np.float32)
    w_uvu = rng.normal(size=(num_real, tp_uvu.weight_numel)).astype(np.float32)

    p_src, p_dst, p_vec, p_w_fc, p_mask = _pad_edges_to_bucket(
        edge_src, edge_dst, edge_vec, w_fc, n_dst=n_nodes, bucket_size=bucket_size
    )
    p_w_uvu = mx.array(
        np.concatenate(
            [w_uvu, np.zeros((bucket_size - num_real, tp_uvu.weight_numel), dtype=np.float32)],
            axis=0,
        )
    )
    bond_vec = mx.array(rng.normal(size=(bucket_size, 3)).astype(np.float32))

    def pipeline(nx, nx_u, src, dst, vec, wfc, wuvu, mask, bvec):
        edge_sh = o3.spherical_harmonics(
            sh_irreps, vec, normalize=True, normalization="component"
        )
        msg_fc = fctp(nx[src], edge_sh, wfc)
        agg_mean = scatter_mean(msg_fc, dst, dim_size=n_nodes, edge_mask=mask)
        out_fc = ebn(agg_mean) + nx

        msg_uvu = tp_uvu(nx_u[src], edge_sh, wuvu)
        out_uvu = scatter_sum(msg_uvu, dst, dim_size=n_nodes, edge_mask=mask)

        bond_sh = o3.spherical_harmonics(
            "2e", bvec, normalize=True, normalization="component"
        )
        out_full = full_tp(edge_sh, bond_sh)
        return out_fc, out_uvu, out_full

    compiled_pipeline = mx.compile(pipeline)

    eager_fc, eager_uvu, eager_full = pipeline(
        node_x, node_x_uvu, p_src, p_dst, p_vec, p_w_fc, p_w_uvu, p_mask, bond_vec
    )
    comp_fc, comp_uvu, comp_full = compiled_pipeline(
        node_x, node_x_uvu, p_src, p_dst, p_vec, p_w_fc, p_w_uvu, p_mask, bond_vec
    )
    mx.eval(eager_fc, eager_uvu, eager_full, comp_fc, comp_uvu, comp_full)

    for name, a, b in [
        ("fctp+scatter_mean+ebn", eager_fc, comp_fc),
        ("uvu+scatter_sum", eager_uvu, comp_uvu),
        ("full_tp", eager_full, comp_full),
    ]:
        arr_a = np.asarray(a)
        arr_b = np.asarray(b)
        assert not np.any(np.isnan(arr_b)), f"NaN in compiled {name}"
        diff = float(np.max(np.abs(arr_a - arr_b)))
        assert diff < 1e-5, f"{name} compile mismatch at E={bucket_size}: {diff:.3e}"


def _set_distinctive_bn_state(
    bn: EquivariantBatchNorm,
    *,
    weight_val: float = 1.5,
    bias_val: float = 3.75,
    mean_val: float = -1.25,
    var_val: float = 2.5,
) -> None:
    """Populate deterministic non-trivial BN parameters and running stats via strict load."""
    bn.load_weights(
        [
            ("weight", mx.full(bn.weight.shape, weight_val, dtype=mx.float32)),
            ("bias", mx.full(bn.bias.shape, bias_val, dtype=mx.float32)),
            ("running_mean", mx.full(bn.running_mean.shape, mean_val, dtype=mx.float32)),
            ("running_var", mx.full(bn.running_var.shape, var_val, dtype=mx.float32)),
        ],
        strict=True,
    )


def test_old_tp_conv_residual_before_bn_and_empty_edges():
    """Verify OldTensorProductConvLayer applies residual before BN and preserves it on empty edges."""
    sh_irreps = o3.Irreps.spherical_harmonics(lmax=1)
    in_irreps = "4x0e"
    out_irreps = "4x0e + 2x1o"
    n_nodes, n_edge_feat, bucket = 5, 6, 16

    rng = np.random.default_rng(42)
    sender = mx.array(rng.normal(size=(n_nodes, 4)).astype(np.float32))
    receiver = mx.array(rng.normal(size=(n_nodes, 4)).astype(np.float32))
    expected_res_sender = np.pad(np.asarray(sender), [(0, 0), (0, 6)])
    expected_res_receiver = np.pad(np.asarray(receiver), [(0, 0), (0, 6)])

    empty_i = mx.zeros((0,), dtype=mx.int32)
    empty_ea = mx.zeros((0, n_edge_feat), dtype=mx.float32)
    empty_sh = mx.zeros((0, 4), dtype=mx.float32)

    pad_src = mx.zeros((bucket,), dtype=mx.int32)
    pad_dst = mx.full((bucket,), n_nodes, dtype=mx.int32)
    pad_ea = mx.ones((bucket, n_edge_feat), dtype=mx.float32)
    pad_sh = o3.spherical_harmonics(
        sh_irreps,
        mx.tile(mx.array([[1.0, 0.0, 0.0]], dtype=mx.float32), (bucket, 1)),
        normalize=True,
        normalization="component",
    )
    zero_mask = mx.zeros((bucket,), dtype=mx.float32)

    # 1. residual=True, batch_norm=True, skip_bn_if_empty=True:
    # empty edges & all-zero edge_mask (eager + compiled) skip BN but preserve residual.
    layer_bn = OldTensorProductConvLayer(
        in_irreps,
        sh_irreps,
        out_irreps,
        n_edge_feat,
        residual=True,
        batch_norm=True,
        faster=True,
        skip_bn_if_empty=True,
    )
    assert layer_bn.batch_norm is not None
    _set_distinctive_bn_state(layer_bn.batch_norm)
    layer_bn.eval()

    out_empty = layer_bn(sender, empty_i, empty_i, empty_ea, empty_sh)
    out_masked = layer_bn(
        sender, pad_src, pad_dst, pad_ea, pad_sh, edge_mask=zero_mask
    )
    compiled_fn = mx.compile(
        lambda s, es, ed, ea, sh, m: layer_bn(s, es, ed, ea, sh, edge_mask=m)
    )
    out_compiled = compiled_fn(sender, pad_src, pad_dst, pad_ea, pad_sh, zero_mask)
    out_recv = layer_bn(
        sender,
        pad_src,
        pad_dst,
        pad_ea,
        pad_sh,
        edge_mask=zero_mask,
        receiver_attr=receiver,
    )
    mx.eval(out_empty, out_masked, out_compiled, out_recv)

    np.testing.assert_allclose(np.asarray(out_empty), expected_res_sender, atol=1e-6)
    np.testing.assert_allclose(np.asarray(out_masked), expected_res_sender, atol=1e-6)
    np.testing.assert_allclose(np.asarray(out_compiled), expected_res_sender, atol=1e-6)
    np.testing.assert_allclose(np.asarray(out_recv), expected_res_receiver, atol=1e-6)

    # 2. residual=True, batch_norm=False, skip_bn_if_empty=True:
    # residual must NOT be zeroed out when batch_norm is None.
    layer_no_bn = OldTensorProductConvLayer(
        in_irreps,
        sh_irreps,
        out_irreps,
        n_edge_feat,
        residual=True,
        batch_norm=False,
        faster=True,
        skip_bn_if_empty=True,
    )
    layer_no_bn.eval()
    out_nb_empty = layer_no_bn(sender, empty_i, empty_i, empty_ea, empty_sh)
    out_nb_masked = layer_no_bn(
        sender, pad_src, pad_dst, pad_ea, pad_sh, edge_mask=zero_mask
    )
    mx.eval(out_nb_empty, out_nb_masked)
    np.testing.assert_allclose(np.asarray(out_nb_empty), expected_res_sender, atol=1e-6)
    np.testing.assert_allclose(np.asarray(out_nb_masked), expected_res_sender, atol=1e-6)

    # 3. residual=True, batch_norm=True, skip_bn_if_empty=False:
    # residual is added BEFORE batch_norm -> BN(padded_residual) on both empty paths.
    layer_no_skip = OldTensorProductConvLayer(
        in_irreps,
        sh_irreps,
        out_irreps,
        n_edge_feat,
        residual=True,
        batch_norm=True,
        faster=True,
        skip_bn_if_empty=False,
    )
    assert layer_no_skip.batch_norm is not None
    _set_distinctive_bn_state(layer_no_skip.batch_norm)
    layer_no_skip.eval()

    expected_bn_of_res = layer_no_skip.batch_norm(mx.array(expected_res_sender))
    out_ns_empty = layer_no_skip(sender, empty_i, empty_i, empty_ea, empty_sh)
    out_ns_masked = layer_no_skip(
        sender, pad_src, pad_dst, pad_ea, pad_sh, edge_mask=zero_mask
    )
    mx.eval(expected_bn_of_res, out_ns_empty, out_ns_masked)
    np.testing.assert_allclose(
        np.asarray(out_ns_empty), np.asarray(expected_bn_of_res), atol=1e-6
    )
    np.testing.assert_allclose(
        np.asarray(out_ns_masked), np.asarray(expected_bn_of_res), atol=1e-6
    )

    # 4. Non-empty edges: verify OldTensorProductConvLayer is residual-BEFORE-BN
    # while TensorProductConvLayer with identical weights is residual-AFTER-BN.
    real_src = mx.array([0, 1, 2, 3], dtype=mx.int32)
    real_dst = mx.array([1, 2, 3, 4], dtype=mx.int32)
    real_ea = mx.array(rng.normal(size=(4, n_edge_feat)).astype(np.float32))
    real_sh = o3.spherical_harmonics(
        sh_irreps,
        mx.array(rng.normal(size=(4, 3)).astype(np.float32)),
        normalize=True,
        normalization="component",
    )
    new_layer = TensorProductConvLayer(
        in_irreps,
        sh_irreps,
        out_irreps,
        n_edge_feat,
        residual=True,
        batch_norm=True,
        faster=True,
        skip_bn_if_empty=True,
    )
    new_layer.load_weights(tree_flatten(layer_bn.parameters()), strict=True)
    new_layer.eval()

    # Manually compute raw message aggregation (without residual or BN)
    agg = scatter_mean(
        layer_bn.tp(sender[real_src], real_sh, layer_bn.fc(real_ea)),
        real_dst,
        dim_size=n_nodes,
    )
    expected_old = layer_bn.batch_norm(agg + mx.array(expected_res_sender))
    expected_new = new_layer.batch_norm(agg) + mx.array(expected_res_sender)
    actual_old = layer_bn(sender, real_src, real_dst, real_ea, real_sh)
    actual_new = new_layer(sender, real_src, real_dst, real_ea, real_sh)
    mx.eval(expected_old, expected_new, actual_old, actual_new)
    np.testing.assert_allclose(np.asarray(actual_old), np.asarray(expected_old), atol=1e-5)
    np.testing.assert_allclose(np.asarray(actual_new), np.asarray(expected_new), atol=1e-5)
    assert float(np.max(np.abs(np.asarray(actual_old) - np.asarray(actual_new)))) > 0.1

    # 5. residual=False runtime parity: empty edges return exact 0.0 with skip_bn_if_empty=True.
    layer_no_res = OldTensorProductConvLayer(
        in_irreps,
        sh_irreps,
        out_irreps,
        n_edge_feat,
        residual=False,
        batch_norm=True,
        faster=True,
        skip_bn_if_empty=True,
    )
    assert layer_no_res.batch_norm is not None
    _set_distinctive_bn_state(layer_no_res.batch_norm)
    layer_no_res.eval()
    z_empty = layer_no_res(sender, empty_i, empty_i, empty_ea, empty_sh)
    z_masked = layer_no_res(
        sender, pad_src, pad_dst, pad_ea, pad_sh, edge_mask=zero_mask
    )
    mx.eval(z_empty, z_masked)
    np.testing.assert_array_equal(np.asarray(z_empty), 0.0)
    np.testing.assert_array_equal(np.asarray(z_masked), 0.0)


@pytest.mark.parametrize("irreps_str", ["4x0e + 2x1o + 2x0o", "2x1o + 2x1e"])
def test_equivariant_batchnorm_train_empty_input_no_nan(irreps_str: str):
    """Training-mode EquivariantBatchNorm on N == 0 inputs returns empty without poisoning stats."""
    bn = EquivariantBatchNorm(irreps_str, momentum=0.25)
    _set_distinctive_bn_state(bn, mean_val=0.75, var_val=1.75)
    prev_mean = np.asarray(bn.running_mean).copy()
    prev_var = np.asarray(bn.running_var).copy()

    dim = o3.Irreps(irreps_str).dim
    bn.train()

    # 2D empty batch (0, dim)
    x_empty_2d = mx.zeros((0, dim), dtype=mx.float32)
    y_2d = bn(x_empty_2d)
    mx.eval(y_2d, bn.running_mean, bn.running_var)
    assert y_2d.shape == (0, dim)
    assert not np.any(np.isnan(np.asarray(bn.running_mean)))
    assert not np.any(np.isnan(np.asarray(bn.running_var)))
    np.testing.assert_array_equal(np.asarray(bn.running_mean), prev_mean)
    np.testing.assert_array_equal(np.asarray(bn.running_var), prev_var)

    # 3D zero spatial dimension (3, 0, dim)
    x_empty_3d = mx.zeros((3, 0, dim), dtype=mx.float32)
    y_3d = bn(x_empty_3d)
    mx.eval(y_3d, bn.running_mean, bn.running_var)
    assert y_3d.shape == (3, 0, dim)
    np.testing.assert_array_equal(np.asarray(bn.running_mean), prev_mean)
    np.testing.assert_array_equal(np.asarray(bn.running_var), prev_var)

    # Eval mode on (0, dim) also succeeds cleanly
    bn.eval()
    y_eval = bn(x_empty_2d)
    mx.eval(y_eval)
    assert y_eval.shape == (0, dim)

    # Non-empty train step still updates stats as expected
    bn.train()
    rng = np.random.default_rng(19)
    x_valid = mx.array(rng.normal(loc=3.0, scale=2.0, size=(12, dim)).astype(np.float32))
    y_valid = bn(x_valid)
    mx.eval(y_valid, bn.running_mean, bn.running_var)
    assert y_valid.shape == (12, dim)
    assert not np.any(np.isnan(np.asarray(y_valid)))
    assert not np.allclose(np.asarray(bn.running_var), prev_var)


@pytest.mark.parametrize("out_irreps", ["4x0e + 2x1o", "2x1o + 2x1e"])
def test_conv_train_mode_empty_edges_preserve_bn_stats(out_irreps: str):
    """Train-mode conv layers with skip_bn_if_empty=True must not corrupt BN running stats."""
    sh_irreps = o3.Irreps.spherical_harmonics(lmax=1)
    in_irreps = "4x0e"
    n_nodes, n_edge_feat, bucket = 6, 6, 12
    rng = np.random.default_rng(77)

    sender = mx.array(rng.normal(size=(n_nodes, 4)).astype(np.float32))
    empty_i = mx.zeros((0,), dtype=mx.int32)
    empty_ea = mx.zeros((0, n_edge_feat), dtype=mx.float32)
    empty_sh = mx.zeros((0, 4), dtype=mx.float32)

    pad_src = mx.zeros((bucket,), dtype=mx.int32)
    pad_dst = mx.full((bucket,), n_nodes, dtype=mx.int32)
    pad_ea = mx.array(rng.normal(size=(bucket, n_edge_feat)).astype(np.float32))
    pad_sh = o3.spherical_harmonics(
        sh_irreps,
        mx.tile(mx.array([[1.0, 0.0, 0.0]], dtype=mx.float32), (bucket, 1)),
        normalize=True,
        normalization="component",
    )
    zero_mask = mx.zeros((bucket,), dtype=mx.float32)

    real_src = mx.array([0, 1, 2, 3, 4, 5] + [0] * (bucket - 6), dtype=mx.int32)
    real_dst = mx.array([1, 2, 3, 4, 5, 0] + [n_nodes] * (bucket - 6), dtype=mx.int32)
    real_mask = mx.array([1.0] * 6 + [0.0] * (bucket - 6), dtype=mx.float32)

    # 1. TensorProductConvLayer single-group (forward_single / __call__)
    tp_single = TensorProductConvLayer(
        in_irreps,
        sh_irreps,
        out_irreps,
        n_edge_feat,
        residual=True,
        batch_norm=True,
        faster=True,
        skip_bn_if_empty=True,
    )
    assert tp_single.batch_norm is not None
    _set_distinctive_bn_state(tp_single.batch_norm, mean_val=2.5, var_val=3.5)
    prev_mean = np.asarray(tp_single.batch_norm.running_mean).copy()
    prev_var = np.asarray(tp_single.batch_norm.running_var).copy()
    tp_single.train()

    # Empty E==0 and all-masked bucket must preserve running stats
    out_e = tp_single(sender, empty_i, empty_i, empty_ea, empty_sh)
    out_m = tp_single(sender, pad_src, pad_dst, pad_ea, pad_sh, edge_mask=zero_mask)
    mx.eval(out_e, out_m, tp_single.batch_norm.running_mean, tp_single.batch_norm.running_var)
    np.testing.assert_array_equal(np.asarray(tp_single.batch_norm.running_mean), prev_mean)
    np.testing.assert_array_equal(np.asarray(tp_single.batch_norm.running_var), prev_var)
    trainable_keys = {k for k, _ in tree_flatten(tp_single.trainable_parameters())}
    assert "batch_norm.running_mean" not in trainable_keys
    assert "batch_norm.running_var" not in trainable_keys

    # Autograd value_and_grad on all-masked empty edges stays finite and preserves stats
    def _loss_single(model: TensorProductConvLayer, s: mx.array) -> mx.array:
        return mx.sum(model(s, pad_src, pad_dst, pad_ea, pad_sh, edge_mask=zero_mask) ** 2)

    loss_val, grads = nn.value_and_grad(tp_single, _loss_single)(tp_single, sender)
    mx.eval(loss_val, grads, tp_single.batch_norm.running_mean, tp_single.batch_norm.running_var)
    assert math.isfinite(float(loss_val.item()))
    for k, g in tree_flatten(grads):
        assert not np.any(np.isnan(np.asarray(g))), f"NaN gradient in {k}"
    np.testing.assert_array_equal(np.asarray(tp_single.batch_norm.running_mean), prev_mean)
    np.testing.assert_array_equal(np.asarray(tp_single.batch_norm.running_var), prev_var)

    # Compiled train-mode call with inputs/outputs=state preserves stats on zero_mask
    compiled_train = mx.compile(
        lambda s, es, ed, ea, sh, m: tp_single(s, es, ed, ea, sh, edge_mask=m),
        inputs=tp_single.state,
        outputs=tp_single.state,
    )
    out_c = compiled_train(sender, pad_src, pad_dst, pad_ea, pad_sh, zero_mask)
    mx.eval(out_c, tp_single.state)
    np.testing.assert_array_equal(np.asarray(tp_single.batch_norm.running_mean), prev_mean)
    np.testing.assert_array_equal(np.asarray(tp_single.batch_norm.running_var), prev_var)

    # Real masked edges DO update stats in train mode
    out_real = tp_single(sender, real_src, real_dst, pad_ea, pad_sh, edge_mask=real_mask)
    mx.eval(out_real, tp_single.batch_norm.running_mean, tp_single.batch_norm.running_var)
    assert not np.allclose(np.asarray(tp_single.batch_norm.running_var), prev_var)

    # 2. TensorProductConvLayer multi-group (forward_multigroup)
    tp_mg = TensorProductConvLayer(
        in_irreps,
        sh_irreps,
        out_irreps,
        n_edge_feat,
        residual=False,
        batch_norm=True,
        edge_groups=2,
        faster=True,
        skip_bn_if_empty=True,
    )
    assert tp_mg.batch_norm is not None
    _set_distinctive_bn_state(tp_mg.batch_norm, mean_val=2.5, var_val=3.5)
    mg_prev_mean = np.asarray(tp_mg.batch_norm.running_mean).copy()
    mg_prev_var = np.asarray(tp_mg.batch_norm.running_var).copy()
    tp_mg.train()

    mg_out_empty = tp_mg.forward_multigroup(
        sender,
        [
            (empty_i, empty_i, empty_ea, empty_sh, None),
            (pad_src, pad_dst, pad_ea, pad_sh, zero_mask),
        ],
    )
    mx.eval(mg_out_empty, tp_mg.batch_norm.running_mean, tp_mg.batch_norm.running_var)
    np.testing.assert_array_equal(np.asarray(mg_out_empty), 0.0)
    np.testing.assert_array_equal(np.asarray(tp_mg.batch_norm.running_mean), mg_prev_mean)
    np.testing.assert_array_equal(np.asarray(tp_mg.batch_norm.running_var), mg_prev_var)

    mg_out_real = tp_mg.forward_multigroup(
        sender,
        [
            (real_src, real_dst, pad_ea, pad_sh, real_mask),
            (pad_src, pad_dst, pad_ea, pad_sh, zero_mask),
        ],
    )
    mx.eval(mg_out_real, tp_mg.batch_norm.running_mean, tp_mg.batch_norm.running_var)
    assert not np.allclose(np.asarray(tp_mg.batch_norm.running_var), mg_prev_var)

    # 3. OldTensorProductConvLayer (both residual=True and residual=False)
    for use_res in (False, True):
        old_conv = OldTensorProductConvLayer(
            in_irreps,
            sh_irreps,
            out_irreps,
            n_edge_feat,
            residual=use_res,
            batch_norm=True,
            faster=True,
            skip_bn_if_empty=True,
        )
        assert old_conv.batch_norm is not None
        _set_distinctive_bn_state(old_conv.batch_norm, mean_val=2.5, var_val=3.5)
        old_prev_mean = np.asarray(old_conv.batch_norm.running_mean).copy()
        old_prev_var = np.asarray(old_conv.batch_norm.running_var).copy()
        old_conv.train()

        o_empty = old_conv(sender, empty_i, empty_i, empty_ea, empty_sh)
        o_masked = old_conv(sender, pad_src, pad_dst, pad_ea, pad_sh, edge_mask=zero_mask)
        mx.eval(o_empty, o_masked, old_conv.batch_norm.running_mean, old_conv.batch_norm.running_var)
        np.testing.assert_array_equal(np.asarray(old_conv.batch_norm.running_mean), old_prev_mean)
        np.testing.assert_array_equal(np.asarray(old_conv.batch_norm.running_var), old_prev_var)

        # Autograd on OldTensorProductConvLayer with all-masked empty edges
        def _loss_old(model: OldTensorProductConvLayer, s: mx.array) -> mx.array:
            return mx.sum(model(s, pad_src, pad_dst, pad_ea, pad_sh, edge_mask=zero_mask) ** 2)

        old_loss, old_grads = nn.value_and_grad(old_conv, _loss_old)(old_conv, sender)
        mx.eval(old_loss, old_grads, old_conv.batch_norm.running_mean, old_conv.batch_norm.running_var)
        assert math.isfinite(float(old_loss.item()))
        for k, g in tree_flatten(old_grads):
            assert not np.any(np.isnan(np.asarray(g))), f"NaN gradient in {k}"
        np.testing.assert_array_equal(np.asarray(old_conv.batch_norm.running_mean), old_prev_mean)
        np.testing.assert_array_equal(np.asarray(old_conv.batch_norm.running_var), old_prev_var)

        o_real = old_conv(sender, real_src, real_dst, pad_ea, pad_sh, edge_mask=real_mask)
        mx.eval(o_real, old_conv.batch_norm.running_mean, old_conv.batch_norm.running_var)
        assert not np.allclose(np.asarray(old_conv.batch_norm.running_var), old_prev_var)


def test_sinusoidal_embedding_and_gaussian_smearing_boundary_guards():
    """Verify ValueError guards on sinusoidal_embedding, get_timestep_embedding, and GaussianSmearing."""
    t = mx.array([0.0, 0.5, 1.0], dtype=mx.float32)

    for bad_dim in (-2, 0, 1, 2, 3):
        with pytest.raises(ValueError, match="embedding_dim"):
            sinusoidal_embedding(t, embedding_dim=bad_dim)
        with pytest.raises(ValueError, match="embedding_dim"):
            get_timestep_embedding("sinusoidal", embedding_dim=bad_dim)

    for bad_max_pos in (0.0, -1.0, -10000.0, float("nan"), float("inf"), float("-inf")):
        with pytest.raises(ValueError, match="max_positions"):
            sinusoidal_embedding(t, embedding_dim=4, max_positions=bad_max_pos)

    # Boundary valid cases work cleanly
    for valid_dim in (4, 5, 16):
        emb = sinusoidal_embedding(t, embedding_dim=valid_dim, max_positions=1.0)
        mx.eval(emb)
        assert emb.shape == (3, valid_dim)
        assert not np.any(np.isnan(np.asarray(emb)))

    # GaussianSmearing boundary guards
    for bad_n in (-1, 0, 1):
        with pytest.raises(ValueError, match="num_gaussians"):
            GaussianSmearing(0.0, 5.0, num_gaussians=bad_n)
    for eq_val in (0.0, 2.5, -3.0):
        with pytest.raises(ValueError, match="start and stop"):
            GaussianSmearing(eq_val, eq_val, num_gaussians=10)
    for bad_start, bad_stop in ((float("nan"), 5.0), (0.0, float("inf")), (float("-inf"), 5.0)):
        with pytest.raises(ValueError, match="finite"):
            GaussianSmearing(bad_start, bad_stop, num_gaussians=10)

    # Valid GaussianSmearing cases (including minimal num_gaussians=2 and reversed bounds)
    for start, stop, n_g in ((0.0, 5.0, 2), (5.0, 0.0, 8)):
        rbf = GaussianSmearing(start, stop, num_gaussians=n_g)
        assert tree_flatten(rbf.parameters()) == []
        out = rbf(mx.array([0.0, 2.5, 5.0], dtype=mx.float32))
        mx.eval(out)
        assert out.shape == (3, n_g)
        assert not np.any(np.isnan(np.asarray(out)))


def test_conv_init_helper_strict_key_parity_and_reexports():
    """Verify factored conv __init__ preserves exact attribute names, strict keys, and re-exports."""
    # resolve_lm_config re-export from diffdock_mlx.config stays intact
    assert resolve_lm_config is config_resolve_lm_config

    sh_irreps = o3.Irreps.spherical_harmonics(lmax=1)
    in_irreps = "4x0e"
    out_irreps = "4x0e + 2x1o"

    expected_single_fc_bn_keys = {
        "fc.layers.0.weight",
        "fc.layers.0.bias",
        "fc.layers.3.weight",
        "fc.layers.3.bias",
        "batch_norm.weight",
        "batch_norm.bias",
        "batch_norm.running_mean",
        "batch_norm.running_var",
    }

    for faster in (False, True):
        tp_single = TensorProductConvLayer(
            in_irreps, sh_irreps, out_irreps, n_edge_features=8, faster=faster
        )
        assert tp_single.edge_groups == 1
        assert tp_single.out_size == o3.Irreps(out_irreps).dim
        assert tp_single.skip_bn_if_empty is True
        single_keys = {k for k, _ in tree_flatten(tp_single.parameters())}
        assert single_keys == expected_single_fc_bn_keys
        tp_single.load_weights(tree_flatten(tp_single.parameters()), strict=True)

        old_conv = OldTensorProductConvLayer(
            in_irreps, sh_irreps, out_irreps, n_edge_features=8, faster=faster
        )
        assert not hasattr(old_conv, "edge_groups")
        assert old_conv.out_size == o3.Irreps(out_irreps).dim
        assert old_conv.skip_bn_if_empty is faster
        old_keys = {k for k, _ in tree_flatten(old_conv.parameters())}
        assert old_keys == expected_single_fc_bn_keys
        old_conv.load_weights(tree_flatten(old_conv.parameters()), strict=True)

    # Multi-group + 3-layer fc key paths
    tp_mg = TensorProductConvLayer(
        in_irreps,
        sh_irreps,
        out_irreps,
        n_edge_features=8,
        edge_groups=2,
        tp_weights_layers=3,
        batch_norm=False,
        faster=True,
    )
    mg_keys = {k for k, _ in tree_flatten(tp_mg.parameters())}
    assert mg_keys == {
        f"fc.{g}.layers.{idx}.{p}"
        for g in (0, 1)
        for idx in (0, 3, 6)
        for p in ("weight", "bias")
    }
    tp_mg.load_weights(tree_flatten(tp_mg.parameters()), strict=True)

    with pytest.raises(ValueError, match="edge_groups"):
        TensorProductConvLayer(
            in_irreps, sh_irreps, out_irreps, n_edge_features=8, edge_groups=0
        )
