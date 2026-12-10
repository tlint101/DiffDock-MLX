"""Core SE(3)-equivariant primitives and shared building blocks for DiffDock-MLX.

Provides:
- ``EquivariantBatchNorm``: PyTorch ``e3nn.nn.BatchNorm``-compatible equivariant
  batch normalization with public MLX state keys (``weight``, ``bias``,
  ``running_mean``, ``running_var``) for ``strict=True`` checkpoint loading.
- ``scatter_sum`` and ``scatter_mean``: Functional, sink-node bucket-padding-safe
  edge-to-node scatter reductions compatible with ``mx.compile``.
- ``sinusoidal_embedding`` / ``get_timestep_embedding``: Diffusion timestep encodings.
- ``GaussianSmearing``: Radial basis distance expansion (constant ``_offset`` buffer
  outside ``parameters()`` so Phase 4 strips ``*.distance_expansion.offset`` cleanly).
- ``AtomEncoder`` (for ``CGModel``) and ``OldAtomEncoder`` (for ``AAOldModel``).
- ``TensorProductConvLayer`` (for ``CGModel``) and ``OldTensorProductConvLayer``
  (for ``AAOldModel``).
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence

import mlx.core as mx
from e3nn_mlx import o3
from mlx import nn

from diffdock_mlx.featurization.ligand import IN_LIG_EDGE_FEATURES, LIG_FEATURE_DIMS
from diffdock_mlx.featurization.protein import (
    REC_ATOM_FEATURE_DIMS,
    REC_RESIDUE_FEATURE_DIMS,
)


class EquivariantBatchNorm(nn.Module):
    """Equivariant batch normalization matching PyTorch ``e3nn.nn.BatchNorm``.

    Follows ``e3nn==0.5.1`` semantics strictly:
    - Even scalar irreps ``0e`` (``ir.l == 0 and ir.p == 1``, i.e. ``ir.is_scalar()``)
      receive full affine normalization:
      ``(x - running_mean) * rsqrt(running_var + eps) * weight + bias``.
    - Pseudoscalars ``0o`` (``l == 0, p == -1``) and all ``l > 0`` irreps receive
      isotropic RMS scaling with NO mean subtraction and NO additive bias:
      ``x * rsqrt(running_var + eps) * weight``.

    Public attributes ``weight``, ``bias``, ``running_mean``, and ``running_var``
    match PyTorch ``e3nn.nn.BatchNorm`` ``state_dict`` keys 1-to-1 (unlike
    ``e3nn_mlx.nn.BatchNorm`` which prefixes running stats with underscores).
    """

    def __init__(
        self,
        irreps: o3.Irreps | str,
        eps: float = 1e-5,
        momentum: float = 0.1,
        affine: bool = True,
        reduce: str = "mean",
        instance: bool = False,
        include_bias: bool = True,
        normalization: str = "component",
    ) -> None:
        super().__init__()
        if reduce not in ("mean", "max"):
            raise ValueError(f"reduce must be 'mean' or 'max', got {reduce!r}")
        if normalization not in ("component", "norm"):
            raise ValueError(
                f"normalization must be 'component' or 'norm', got {normalization!r}"
            )
        if eps <= 0.0:
            raise ValueError(f"eps must be positive, got {eps}")

        self.irreps = o3.Irreps(irreps).remove_zero_multiplicities()
        self.irreps_in = self.irreps
        self.irreps_out = self.irreps
        self.eps = float(eps)
        self.momentum = float(momentum)
        self.affine = bool(affine)
        self.reduce = reduce
        self.instance = bool(instance)
        self.include_bias = bool(include_bias)
        self.normalization = normalization

        # Precompute static irrep layout metadata outside Module's dict state so
        # `self.state` and `self.parameters()` contain only tensor parameters/buffers.
        layout: tuple[tuple[int, int, bool], ...] = tuple(
            (part.mul, part.ir.dim, part.ir.is_scalar()) for part in self.irreps
        )
        object.__setattr__(self, "_layout", layout)
        self._num_scalar: int = sum(mul for mul, _, is_scalar in layout if is_scalar)
        self._num_features: int = self.irreps.num_irreps

        if not self.instance:
            self.running_mean = mx.zeros((self._num_scalar,), dtype=mx.float32)
            self.running_var = mx.ones((self._num_features,), dtype=mx.float32)
            self.freeze(keys=["running_mean", "running_var"], recurse=False)

        if self.affine:
            self.weight = mx.ones((self._num_features,), dtype=mx.float32)
            if self.include_bias:
                self.bias = mx.zeros((self._num_scalar,), dtype=mx.float32)

    def unfreeze(self, *args, **kwargs):
        """Keep running statistics frozen buffers matching ``mlx.nn.BatchNorm``."""
        super().unfreeze(*args, **kwargs)
        if not self.instance:
            self.freeze(keys=["running_mean", "running_var"], recurse=False)

    def _extra_repr(self) -> str:
        return (
            f"{self.irreps}, eps={self.eps}, momentum={self.momentum}, "
            f"affine={self.affine}, include_bias={self.include_bias}, "
            f"normalization={self.normalization!r}"
        )

    def _eval_forward(self, x: mx.array) -> mx.array:
        """Vectorized eval-mode forward pass optimized for ``mx.compile``."""
        scale_parts: list[mx.array] = []
        mean_parts: list[mx.array] = []
        bias_parts: list[mx.array] = []

        scalar_cursor = 0
        feature_cursor = 0
        use_bias = self.affine and self.include_bias and self._num_scalar > 0

        for mul, dim, is_scalar in self._layout:
            rv = self.running_var[feature_cursor : feature_cursor + mul]
            scale = mx.rsqrt(rv + self.eps)
            if self.affine:
                scale = scale * self.weight[feature_cursor : feature_cursor + mul]
            if dim > 1:
                scale = mx.repeat(scale, dim, axis=0)
            scale_parts.append(scale)

            if is_scalar:
                mean_parts.append(
                    self.running_mean[scalar_cursor : scalar_cursor + mul]
                )
                if use_bias:
                    bias_parts.append(self.bias[scalar_cursor : scalar_cursor + mul])
                scalar_cursor += mul
            elif self._num_scalar > 0:
                zeros = mx.zeros((mul * dim,), dtype=scale.dtype)
                mean_parts.append(zeros)
                if use_bias:
                    bias_parts.append(zeros)

            feature_cursor += mul

        if not scale_parts:
            return x

        scale_vec = mx.concatenate(scale_parts, axis=0).astype(x.dtype)
        if self._num_scalar > 0:
            mean_vec = mx.concatenate(mean_parts, axis=0).astype(x.dtype)
            out = (x - mean_vec) * scale_vec
            if use_bias:
                bias_vec = mx.concatenate(bias_parts, axis=0).astype(x.dtype)
                out = out + bias_vec
            return out
        return x * scale_vec

    def _train_or_instance_forward(self, x: mx.array) -> mx.array:
        """Training / instance-norm forward pass matching PyTorch ``e3nn.nn.BatchNorm``."""
        orig_shape = x.shape
        batch = orig_shape[0]
        dim_total = orig_shape[-1]
        reshaped = x.reshape(batch, -1, dim_total)
        sample_count = reshaped.shape[1]

        out_chunks: list[mx.array] = []
        new_means: list[mx.array] = []
        new_vars: list[mx.array] = []

        ix = 0
        scalar_cursor = 0
        feature_cursor = 0

        for mul, dim, is_scalar in self._layout:
            width = mul * dim
            field = reshaped[:, :, ix : ix + width].reshape(
                batch, sample_count, mul, dim
            )
            ix += width

            if is_scalar:
                if self.instance:
                    field_mean = mx.mean(field, axis=1).reshape(batch, mul)
                    field = field - field_mean.reshape(batch, 1, mul, 1)
                else:
                    field_mean = mx.mean(field, axis=(0, 1)).reshape(mul)
                    field = field - field_mean.reshape(1, 1, mul, 1)
                    rm = self.running_mean[scalar_cursor : scalar_cursor + mul]
                    new_means.append(
                        (1.0 - self.momentum) * rm
                        + self.momentum * mx.stop_gradient(field_mean)
                    )

            if self.normalization == "norm":
                field_norm = mx.sum(field * field, axis=-1)
            else:
                field_norm = mx.mean(field * field, axis=-1)

            if self.reduce == "mean":
                field_norm = mx.mean(field_norm, axis=1)
            else:
                field_norm = mx.max(field_norm, axis=1)

            if self.instance:
                scale = mx.rsqrt(field_norm + self.eps)
                if self.affine:
                    scale = scale * self.weight[feature_cursor : feature_cursor + mul]
                field = field * scale.reshape(batch, 1, mul, 1)
            else:
                var = mx.mean(field_norm, axis=0)
                rv = self.running_var[feature_cursor : feature_cursor + mul]
                new_vars.append(
                    (1.0 - self.momentum) * rv + self.momentum * mx.stop_gradient(var)
                )
                scale = mx.rsqrt(var + self.eps)
                if self.affine:
                    scale = scale * self.weight[feature_cursor : feature_cursor + mul]
                field = field * scale.reshape(1, 1, mul, 1)

            if is_scalar:
                if self.affine and self.include_bias:
                    bias = self.bias[scalar_cursor : scalar_cursor + mul]
                    field = field + bias.reshape(1, 1, mul, 1)
                scalar_cursor += mul

            feature_cursor += mul
            out_chunks.append(field.reshape(batch, sample_count, width))

        if self.training and not self.instance:
            if new_means:
                self.running_mean = mx.concatenate(new_means, axis=0)
            if new_vars:
                self.running_var = mx.concatenate(new_vars, axis=0)

        if not out_chunks:
            return x
        return mx.concatenate(out_chunks, axis=-1).reshape(orig_shape)

    def __call__(self, x: mx.array) -> mx.array:
        if x.ndim < 2:
            raise ValueError(
                f"EquivariantBatchNorm expects at least 2D input (batch, ..., dim), got shape {x.shape}"
            )
        if x.shape[-1] != self.irreps.dim:
            raise ValueError(
                f"Expected last dimension {self.irreps.dim} for irreps {self.irreps}, got {x.shape[-1]}"
            )
        if not self.training and not self.instance:
            return self._eval_forward(x)
        return self._train_or_instance_forward(x)


def scatter_sum(
    src: mx.array,
    index: mx.array,
    dim_size: int,
    edge_mask: mx.array | None = None,
) -> mx.array:
    """
    Functional, sink-node bucket-padding-safe scatter-sum along axis 0.

    Supports both unpadded graphs (``0 <= index < dim_size``) and bucket-padded
    graphs where padded edges route to the sink index ``dim_size`` and have
    ``edge_mask == 0.0``. The sink row is sliced off (``[:dim_size]``) before
    returning so downstream residuals and batch norms never observe padded sink
    accumulations.

    :param src: Edge message array of shape ``(E, ...)``.
    :param index: Receiver node index array of shape ``(E,)`` (with optional sink ``dim_size``).
    :param dim_size: Number of real receiver nodes.
    :param edge_mask: Optional binary float mask of shape ``(E,)`` zeroing padded edges.
    :return: Aggregated node tensor of shape ``(dim_size, *src.shape[1:])``.
    :raises ValueError: If ``dim_size`` is negative.
    """
    if dim_size < 0:
        raise ValueError(f"dim_size must be non-negative, got {dim_size}")
    if src.shape[0] == 0 or dim_size == 0:
        return mx.zeros((dim_size, *src.shape[1:]), dtype=src.dtype)

    if edge_mask is not None:
        mask = edge_mask.astype(src.dtype).reshape(
            (edge_mask.shape[0],) + (1,) * (src.ndim - 1)
        )
        msg = src * mask
    else:
        msg = src

    out = mx.zeros((dim_size + 1, *src.shape[1:]), dtype=src.dtype)
    out = out.at[index].add(msg)
    return out[:dim_size]


def scatter_mean(
    src: mx.array,
    index: mx.array,
    dim_size: int,
    edge_mask: mx.array | None = None,
) -> mx.array:
    """
    Functional, sink-node bucket-padding-safe scatter-mean along axis 0.

    Computes the mean strictly over real edges (using ``edge_mask`` when
    provided so padded edges never inflate per-node degrees). Nodes with zero
    incoming real edges return ``0.0`` (matching ``torch_scatter`` and upstream
    DiffDock ``tp_scatter_multigroup``).

    :param src: Edge message array of shape ``(E, ...)``.
    :param index: Receiver node index array of shape ``(E,)`` (with optional sink ``dim_size``).
    :param dim_size: Number of real receiver nodes.
    :param edge_mask: Optional binary float mask of shape ``(E,)`` zeroing padded edges.
    :return: Mean-aggregated node tensor of shape ``(dim_size, *src.shape[1:])``.
    :raises ValueError: If ``dim_size`` is negative.
    """
    if dim_size < 0:
        raise ValueError(f"dim_size must be non-negative, got {dim_size}")
    if src.shape[0] == 0 or dim_size == 0:
        return mx.zeros((dim_size, *src.shape[1:]), dtype=src.dtype)

    total = scatter_sum(src, index, dim_size, edge_mask=edge_mask)

    if edge_mask is not None:
        weights = edge_mask.astype(src.dtype)
    else:
        weights = mx.ones((src.shape[0],), dtype=src.dtype)

    counts = mx.zeros((dim_size + 1,), dtype=src.dtype).at[index].add(weights)[
        :dim_size
    ]
    safe_counts = mx.maximum(counts, mx.array(1.0, dtype=src.dtype)).reshape(
        (dim_size,) + (1,) * (src.ndim - 1)
    )
    return total / safe_counts


def sinusoidal_embedding(
    timesteps: mx.array, embedding_dim: int, max_positions: float = 10000.0
) -> mx.array:
    """
    Sinusoidal diffusion timestep embedding matching ``utils/diffusion_utils.py``.

    :param timesteps: 1D MLX array of scaled timesteps.
    :param embedding_dim: Output embedding width.
    :param max_positions: Maximum sinusoidal wavelength base.
    :return: Float32 embedding array of shape ``(len(timesteps), embedding_dim)``.
    :raises ValueError: If ``timesteps`` is not 1D.
    """
    if timesteps.ndim != 1:
        raise ValueError(f"Expected 1D timesteps tensor, got shape {timesteps.shape}")
    half_dim = embedding_dim // 2
    emb_step = math.log(max_positions) / (half_dim - 1)
    freqs = mx.exp(mx.arange(half_dim, dtype=mx.float32) * (-emb_step))
    angles = timesteps.astype(mx.float32)[:, None] * freqs[None, :]
    out = mx.concatenate([mx.sin(angles), mx.cos(angles)], axis=1)
    if embedding_dim % 2 == 1:
        out = mx.pad(out, [(0, 0), (0, 1)])
    return out


def get_timestep_embedding(
    embedding_type: str = "sinusoidal",
    embedding_dim: int = 64,
    embedding_scale: float = 10000.0,
) -> Callable[[mx.array], mx.array]:
    """
    Return a timestep embedding callable matching ``utils/diffusion_utils.py``.

    :param embedding_type: Embedding type (only ``"sinusoidal"`` is supported).
    :param embedding_dim: Output embedding dimension.
    :param embedding_scale: Multiplicative scale applied to raw timesteps.
    :return: Callable mapping a 1D timestep array to ``(N, embedding_dim)``.
    :raises NotImplementedError: If ``embedding_type`` is unsupported.
    """
    if embedding_type == "sinusoidal":
        scale = float(embedding_scale)
        dim = int(embedding_dim)
        return lambda x: sinusoidal_embedding(scale * x, dim)
    raise NotImplementedError(f"Unsupported embedding_type: {embedding_type!r}")


class GaussianSmearing(nn.Module):
    """Gaussian radial basis distance expansion matching ``models/layers.py``.

    Stores ``_offset`` with a leading underscore so it remains a fixed constant
    buffer outside ``model.parameters()`` (matching Phase 4 stripping of
    ``*.distance_expansion.offset``).
    """

    def __init__(
        self, start: float = 0.0, stop: float = 5.0, num_gaussians: int = 50
    ) -> None:
        super().__init__()
        if num_gaussians < 2:
            raise ValueError(f"num_gaussians must be >= 2, got {num_gaussians}")
        self.start = float(start)
        self.stop = float(stop)
        self.num_gaussians = int(num_gaussians)
        step = (self.stop - self.start) / (self.num_gaussians - 1)
        self.coeff = -0.5 / (step * step)
        self._offset = mx.linspace(self.start, self.stop, self.num_gaussians)

    @property
    def offset(self) -> mx.array:
        return self._offset

    def __call__(self, dist: mx.array) -> mx.array:
        diff = dist.reshape(-1, 1) - self._offset.reshape(1, -1)
        return mx.exp(self.coeff * (diff * diff))


def make_fc_block(
    in_dim: int,
    hidden_dim: int,
    out_dim: int,
    layers: int = 2,
    dropout: float = 0.0,
    activation: str = "relu",
) -> nn.Sequential:
    """
    Create a multi-layer MLP matching ``models/layers.py:FCBlock``.

    :param in_dim: Input feature dimension.
    :param hidden_dim: Hidden layer width.
    :param out_dim: Output feature dimension.
    :param layers: Number of linear layers (must be ``>= 2``).
    :param dropout: Dropout probability applied after intermediate activations.
    :param activation: Activation name (``"relu"`` or ``"silu"``).
    :return: ``nn.Sequential`` MLP block.
    :raises ValueError: If ``layers < 2`` or ``activation`` is unsupported.
    """
    if layers < 2:
        raise ValueError(f"FCBlock requires layers >= 2, got {layers}")
    if activation == "relu":
        act_cls = nn.ReLU
    elif activation == "silu":
        act_cls = nn.SiLU
    else:
        raise ValueError(f"Unsupported activation {activation!r}")

    modules: list[nn.Module] = [
        nn.Linear(in_dim, hidden_dim),
        act_cls(),
        nn.Dropout(dropout),
    ]
    for _ in range(layers - 2):
        modules.extend([nn.Linear(hidden_dim, hidden_dim), act_cls(), nn.Dropout(dropout)])
    modules.append(nn.Linear(hidden_dim, out_dim))
    return nn.Sequential(*modules)


class AtomEncoder(nn.Module):
    """Categorical + continuous/LM feature encoder matching ``CGModel`` (``models/layers.py``)."""

    def __init__(
        self,
        emb_dim: int,
        feature_dims: tuple[Sequence[int], int],
        sigma_embed_dim: int,
        lm_embedding_dim: int = 0,
    ) -> None:
        super().__init__()
        self.atom_embedding_list = [nn.Embedding(int(dim), emb_dim) for dim in feature_dims[0]]
        self.num_categorical_features = len(feature_dims[0])
        self.additional_features_dim = (
            int(feature_dims[1]) + int(sigma_embed_dim) + int(lm_embedding_dim)
        )
        if self.additional_features_dim > 0:
            self.additional_features_embedder = nn.Linear(
                self.additional_features_dim + emb_dim, emb_dim
            )

    def __call__(self, x: mx.array) -> mx.array:
        expected = self.num_categorical_features + self.additional_features_dim
        if x.shape[1] != expected:
            raise ValueError(f"AtomEncoder expected {expected} features, got {x.shape[1]}")
        x_embedding = self.atom_embedding_list[0](x[:, 0].astype(mx.int32))
        for i in range(1, self.num_categorical_features):
            x_embedding = x_embedding + self.atom_embedding_list[i](x[:, i].astype(mx.int32))
        if self.additional_features_dim > 0:
            x_embedding = self.additional_features_embedder(
                mx.concatenate([x_embedding, x[:, self.num_categorical_features :]], axis=1)
            )
        return x_embedding


class OldAtomEncoder(nn.Module):
    """Legacy feature encoder matching ``AAOldModel`` (``models/layers.py:OldAtomEncoder``)."""

    def __init__(
        self,
        emb_dim: int,
        feature_dims: tuple[Sequence[int], int],
        sigma_embed_dim: int,
        lm_embedding_type: str | None = None,
    ) -> None:
        super().__init__()
        self.atom_embedding_list = [nn.Embedding(int(dim), emb_dim) for dim in feature_dims[0]]
        self.num_categorical_features = len(feature_dims[0])
        self.num_scalar_features = int(feature_dims[1]) + int(sigma_embed_dim)
        self.lm_embedding_type = lm_embedding_type
        self.lm_embedding_dim = 0

        if self.num_scalar_features > 0:
            self.linear = nn.Linear(self.num_scalar_features, emb_dim)
        if self.lm_embedding_type is not None:
            if self.lm_embedding_type in ("esm", "precomputed"):
                self.lm_embedding_dim = 1280
            else:
                raise ValueError(
                    f"Unsupported lm_embedding_type for OldAtomEncoder: {lm_embedding_type!r}"
                )
            self.lm_embedding_layer = nn.Linear(self.lm_embedding_dim + emb_dim, emb_dim)

    def __call__(self, x: mx.array) -> mx.array:
        expected = (
            self.num_categorical_features
            + self.num_scalar_features
            + self.lm_embedding_dim
        )
        if x.shape[1] != expected:
            raise ValueError(
                f"OldAtomEncoder expected {expected} features, got {x.shape[1]}"
            )
        x_embedding = self.atom_embedding_list[0](x[:, 0].astype(mx.int32))
        for i in range(1, self.num_categorical_features):
            x_embedding = x_embedding + self.atom_embedding_list[i](x[:, i].astype(mx.int32))
        if self.num_scalar_features > 0:
            x_embedding = x_embedding + self.linear(
                x[:, self.num_categorical_features : self.num_categorical_features + self.num_scalar_features]
            )
        if self.lm_embedding_type is not None:
            x_embedding = self.lm_embedding_layer(
                mx.concatenate([x_embedding, x[:, -self.lm_embedding_dim :]], axis=1)
            )
        return x_embedding


def get_irrep_seq(
    ns: int, nv: int, use_second_order_repr: bool, reduce_pseudoscalars: bool
) -> list[str]:
    """
    Return the exact DiffDock irrep progression matching ``models/tensor_layers.py``.

    :param ns: Scalar feature multiplicity.
    :param nv: Higher-order vector/tensor feature multiplicity.
    :param use_second_order_repr: Include ``l = 2`` irreps when ``True``.
    :param reduce_pseudoscalars: Use ``nv`` instead of ``ns`` for ``0o`` pseudoscalars.
    :return: Four-element list of irrep specification strings across layer depth.
    """
    pseudo_mul = nv if reduce_pseudoscalars else ns
    if use_second_order_repr:
        return [
            f"{ns}x0e",
            f"{ns}x0e + {nv}x1o + {nv}x2e",
            f"{ns}x0e + {nv}x1o + {nv}x2e + {nv}x1e + {nv}x2o",
            f"{ns}x0e + {nv}x1o + {nv}x2e + {nv}x1e + {nv}x2o + {pseudo_mul}x0o",
        ]
    return [
        f"{ns}x0e",
        f"{ns}x0e + {nv}x1o",
        f"{ns}x0e + {nv}x1o + {nv}x1e",
        f"{ns}x0e + {nv}x1o + {nv}x1e + {pseudo_mul}x0o",
    ]


def unsimplified_full_tp_irreps(
    irreps_in1: o3.Irreps | str, irreps_in2: o3.Irreps | str
) -> o3.Irreps:
    """
    Compute the unsimplified output ``Irreps`` matching PyTorch ``e3nn.o3.FullTensorProduct``.

    In ``e3nn==0.5.1``, ``FullTensorProduct(sh_irreps, "2e").irreps_out`` leaves
    adjacent ``1x2e + 1x2e`` unsimplified, whereas ``e3nn-mlx==0.1.1`` calls
    ``.simplify()`` producing ``2x2e``. Keeping the unsimplified spec guarantees
    identical PyTorch flat weight ordering even when custom checkpoints enable
    ``use_second_order_repr=True``.

    :param irreps_in1: Left-hand input irreps.
    :param irreps_in2: Right-hand input irreps.
    :return: Sorted unsimplified output ``o3.Irreps``.
    """
    left = o3.Irreps(irreps_in1).simplify()
    right = o3.Irreps(irreps_in2).simplify()
    parts = [
        (part1.mul * part2.mul, ir_out)
        for part1 in left
        for part2 in right
        for ir_out in (part1.ir * part2.ir)
    ]
    sorted_irreps, _, _ = o3.Irreps(parts).sort()
    return sorted_irreps


def make_fully_connected_tp(
    in_irreps: o3.Irreps | str,
    sh_irreps: o3.Irreps | str,
    out_irreps: o3.Irreps | str,
    *,
    preserve_unsimplified_sh: bool = False,
    use_custom_kernel: bool = True,
) -> o3.TensorProduct:
    """
    Construct a ``shared_weights=False`` fully-connected TP matching PyTorch ``e3nn``.

    :param in_irreps: Input node feature irreps.
    :param sh_irreps: Spherical harmonic edge irreps.
    :param out_irreps: Output message irreps.
    :param preserve_unsimplified_sh: Preserve unsimplified ``sh_irreps`` path ordering when ``True``.
    :param use_custom_kernel: Enable custom Metal tensor-product kernels in ``e3nn-mlx``.
    :return: Configured ``o3.TensorProduct`` module.
    """
    if not preserve_unsimplified_sh:
        return o3.FullyConnectedTensorProduct(
            in_irreps,
            sh_irreps,
            out_irreps,
            shared_weights=False,
            internal_weights=False,
            use_custom_kernel=use_custom_kernel,
        )
    ir1 = o3.Irreps(in_irreps).remove_zero_multiplicities()
    ir2 = o3.Irreps(sh_irreps).remove_zero_multiplicities()
    ir_out = o3.Irreps(out_irreps).remove_zero_multiplicities()
    instructions = [
        (i1, i2, i_o, "uvw", True)
        for i1, part1 in enumerate(ir1)
        for i2, part2 in enumerate(ir2)
        for i_o, part_out in enumerate(ir_out)
        if part_out.ir in (part1.ir * part2.ir)
    ]
    return o3.TensorProduct(
        ir1,
        ir2,
        ir_out,
        instructions,
        shared_weights=False,
        internal_weights=False,
        use_custom_kernel=use_custom_kernel,
    )


def _pad_right(x: mx.array, target_dim: int) -> mx.array:
    """Zero-pad the last dimension of ``x`` up to ``target_dim``."""
    pad = target_dim - x.shape[-1]
    if pad <= 0:
        return x
    return mx.pad(x, [(0, 0)] * (x.ndim - 1) + [(0, pad)])


class TensorProductConvLayer(nn.Module):
    """Equivariant tensor-product message-passing layer for ``CGModel`` (``old_score_model: false``).

    Matches ``models/tensor_layers.py:TensorProductConvLayer`` verbatim:
    - Uses ``o3.FullyConnectedTensorProduct(..., shared_weights=False)`` (or
      unsimplified ``o3.TensorProduct`` when ``preserve_unsimplified_sh=True``).
    - Messages flow ``sender (edge_src) -> receiver (edge_dst)`` with bucket-safe
      ``scatter_mean`` (or ``scatter_sum``).
    - Applies ``EquivariantBatchNorm`` **before** the residual addition.
    """

    def __init__(
        self,
        in_irreps: o3.Irreps | str,
        sh_irreps: o3.Irreps | str,
        out_irreps: o3.Irreps | str,
        n_edge_features: int,
        residual: bool = True,
        batch_norm: bool = True,
        dropout: float = 0.0,
        hidden_features: int | None = None,
        edge_groups: int = 1,
        tp_weights_layers: int = 2,
        activation: str = "relu",
        preserve_unsimplified_sh: bool = False,
        use_custom_kernel: bool = True,
    ) -> None:
        super().__init__()
        self.in_irreps = o3.Irreps(in_irreps)
        self.sh_irreps = o3.Irreps(sh_irreps)
        self.out_irreps = o3.Irreps(out_irreps)
        self.out_size = self.out_irreps.dim
        self.residual = bool(residual)
        self.edge_groups = int(edge_groups)

        hidden_dim = n_edge_features if hidden_features is None else int(hidden_features)
        self.tp = make_fully_connected_tp(
            self.in_irreps,
            self.sh_irreps,
            self.out_irreps,
            preserve_unsimplified_sh=preserve_unsimplified_sh,
            use_custom_kernel=use_custom_kernel,
        )

        if self.edge_groups == 1:
            self.fc: nn.Sequential | list[nn.Sequential] = make_fc_block(
                n_edge_features,
                hidden_dim,
                self.tp.weight_numel,
                layers=tp_weights_layers,
                dropout=dropout,
                activation=activation,
            )
        else:
            self.fc = [
                make_fc_block(
                    n_edge_features,
                    hidden_dim,
                    self.tp.weight_numel,
                    layers=tp_weights_layers,
                    dropout=dropout,
                    activation=activation,
                )
                for _ in range(self.edge_groups)
            ]

        self.batch_norm = (
            EquivariantBatchNorm(self.out_irreps) if batch_norm else None
        )

    def forward_single(
        self,
        sender_attr: mx.array,
        edge_src: mx.array,
        edge_dst: mx.array,
        edge_attr: mx.array,
        edge_sh: mx.array,
        *,
        out_nodes: int | None = None,
        reduce: str = "mean",
        edge_mask: mx.array | None = None,
        receiver_attr: mx.array | None = None,
        edge_weight: float | mx.array = 1.0,
    ) -> mx.array:
        """Single edge-group forward pass (``edge_groups == 1``)."""
        if self.edge_groups != 1:
            raise ValueError("forward_single requires edge_groups == 1")
        n_out = sender_attr.shape[0] if out_nodes is None else int(out_nodes)
        res_base = sender_attr if receiver_attr is None else receiver_attr

        if edge_src.shape[0] == 0:
            out = mx.zeros((n_out, self.out_size), dtype=sender_attr.dtype)
        else:
            assert isinstance(self.fc, nn.Sequential)
            weights = self.fc(edge_attr) * edge_weight
            msg = self.tp(sender_attr[edge_src], edge_sh, weights)
            if reduce == "mean":
                out = scatter_mean(msg, edge_dst, dim_size=n_out, edge_mask=edge_mask)
            elif reduce == "sum":
                out = scatter_sum(msg, edge_dst, dim_size=n_out, edge_mask=edge_mask)
            else:
                raise ValueError(f"Unsupported reduce={reduce!r}")

            if self.batch_norm is not None:
                out = self.batch_norm(out)

        if self.residual:
            out = out + _pad_right(res_base, out.shape[-1])
        return out.astype(sender_attr.dtype)

    def forward_multigroup(
        self,
        node_attr: mx.array,
        group_inputs: Sequence[
            tuple[mx.array, mx.array, mx.array, mx.array, mx.array | None]
        ],
        *,
        out_nodes: int | None = None,
        reduce: str = "mean",
        receiver_attr: mx.array | None = None,
    ) -> mx.array:
        """Multi-group forward pass over ``(edge_src, edge_dst, edge_attr, edge_sh, edge_mask)``."""
        if len(group_inputs) != self.edge_groups:
            raise ValueError(
                f"Expected {self.edge_groups} edge groups, got {len(group_inputs)}"
            )
        n_out = node_attr.shape[0] if out_nodes is None else int(out_nodes)
        res_base = node_attr if receiver_attr is None else receiver_attr
        dtype = node_attr.dtype

        total_out = mx.zeros((n_out, self.out_size), dtype=dtype)
        total_counts = mx.zeros((n_out,), dtype=dtype)
        any_edges = False

        for g_idx, (edge_src, edge_dst, edge_attr, edge_sh, edge_mask) in enumerate(
            group_inputs
        ):
            if edge_src.shape[0] == 0:
                continue
            any_edges = True
            cur_fc = self.fc[g_idx] if isinstance(self.fc, list) else self.fc
            weights = cur_fc(edge_attr)
            msg = self.tp(node_attr[edge_src], edge_sh, weights)
            total_out = total_out + scatter_sum(
                msg, edge_dst, dim_size=n_out, edge_mask=edge_mask
            )
            if reduce == "mean":
                w_cnt = (
                    edge_mask.astype(dtype)
                    if edge_mask is not None
                    else mx.ones((edge_src.shape[0],), dtype=dtype)
                )
                total_counts = (
                    total_counts
                    + mx.zeros((n_out + 1,), dtype=dtype).at[edge_dst].add(w_cnt)[
                        :n_out
                    ]
                )

        if not any_edges:
            out = total_out
        else:
            if reduce == "mean":
                denom = mx.maximum(total_counts, mx.array(1.0, dtype=dtype))[:, None]
                out = total_out / denom
            elif reduce == "sum":
                out = total_out
            else:
                raise ValueError(f"Unsupported reduce={reduce!r}")

            if self.batch_norm is not None:
                out = self.batch_norm(out)

        if self.residual:
            out = out + _pad_right(res_base, out.shape[-1])
        return out.astype(dtype)

    def __call__(
        self,
        sender_attr: mx.array,
        edge_src: mx.array,
        edge_dst: mx.array,
        edge_attr: mx.array,
        edge_sh: mx.array,
        *,
        out_nodes: int | None = None,
        reduce: str = "mean",
        edge_mask: mx.array | None = None,
        receiver_attr: mx.array | None = None,
        edge_weight: float | mx.array = 1.0,
    ) -> mx.array:
        return self.forward_single(
            sender_attr,
            edge_src,
            edge_dst,
            edge_attr,
            edge_sh,
            out_nodes=out_nodes,
            reduce=reduce,
            edge_mask=edge_mask,
            receiver_attr=receiver_attr,
            edge_weight=edge_weight,
        )


class OldTensorProductConvLayer(nn.Module):
    """Legacy equivariant message-passing layer for ``AAOldModel`` (``old_filtering_model: true``).

    Matches ``models/tensor_layers.py:OldTensorProductConvLayer`` verbatim:
    - Always uses 2-layer ``fc`` MLP (``Linear -> ReLU -> Dropout -> Linear``).
    - Applies optional residual **before** ``EquivariantBatchNorm`` (note ``AAOldModel``
      instantiates every layer with ``residual=False`` and sums residuals externally).
    """

    def __init__(
        self,
        in_irreps: o3.Irreps | str,
        sh_irreps: o3.Irreps | str,
        out_irreps: o3.Irreps | str,
        n_edge_features: int,
        residual: bool = True,
        batch_norm: bool = True,
        dropout: float = 0.0,
        hidden_features: int | None = None,
        use_custom_kernel: bool = True,
    ) -> None:
        super().__init__()
        self.in_irreps = o3.Irreps(in_irreps)
        self.sh_irreps = o3.Irreps(sh_irreps)
        self.out_irreps = o3.Irreps(out_irreps)
        self.out_size = self.out_irreps.dim
        self.residual = bool(residual)
        hidden_dim = n_edge_features if hidden_features is None else int(hidden_features)

        self.tp = o3.FullyConnectedTensorProduct(
            self.in_irreps,
            self.sh_irreps,
            self.out_irreps,
            shared_weights=False,
            internal_weights=False,
            use_custom_kernel=use_custom_kernel,
        )
        self.fc = nn.Sequential(
            nn.Linear(n_edge_features, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, self.tp.weight_numel),
        )
        self.batch_norm = (
            EquivariantBatchNorm(self.out_irreps) if batch_norm else None
        )

    def __call__(
        self,
        sender_attr: mx.array,
        edge_src: mx.array,
        edge_dst: mx.array,
        edge_attr: mx.array,
        edge_sh: mx.array,
        *,
        out_nodes: int | None = None,
        reduce: str = "mean",
        edge_mask: mx.array | None = None,
        receiver_attr: mx.array | None = None,
        edge_weight: float | mx.array = 1.0,
    ) -> mx.array:
        n_out = sender_attr.shape[0] if out_nodes is None else int(out_nodes)
        res_base = sender_attr if receiver_attr is None else receiver_attr

        if edge_src.shape[0] == 0:
            out = mx.zeros((n_out, self.out_size), dtype=sender_attr.dtype)
        else:
            weights = self.fc(edge_attr) * edge_weight
            msg = self.tp(sender_attr[edge_src], edge_sh, weights)
            if reduce == "mean":
                out = scatter_mean(msg, edge_dst, dim_size=n_out, edge_mask=edge_mask)
            elif reduce == "sum":
                out = scatter_sum(msg, edge_dst, dim_size=n_out, edge_mask=edge_mask)
            else:
                raise ValueError(f"Unsupported reduce={reduce!r}")

        if self.residual:
            out = out + _pad_right(res_base, out.shape[-1])
        if self.batch_norm is not None:
            out = self.batch_norm(out)
        return out.astype(sender_attr.dtype)


__all__ = [
    "IN_LIG_EDGE_FEATURES",
    "LIG_FEATURE_DIMS",
    "REC_ATOM_FEATURE_DIMS",
    "REC_RESIDUE_FEATURE_DIMS",
    "AtomEncoder",
    "EquivariantBatchNorm",
    "GaussianSmearing",
    "OldAtomEncoder",
    "OldTensorProductConvLayer",
    "TensorProductConvLayer",
    "get_irrep_seq",
    "get_timestep_embedding",
    "make_fc_block",
    "make_fully_connected_tp",
    "scatter_mean",
    "scatter_sum",
    "sinusoidal_embedding",
    "unsimplified_full_tp_irreps",
]
