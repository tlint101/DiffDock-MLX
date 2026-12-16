"""Core SE(3)-equivariant primitives and shared building blocks for DiffDock-MLX.

Provides:
- ``EquivariantBatchNorm``: PyTorch ``e3nn.nn.BatchNorm``-compatible equivariant
  batch normalization with public MLX state keys (``weight``, ``bias``,
  ``running_mean``, ``running_var``) for ``strict=True`` checkpoint loading.
- ``FasterTensorProduct``: Pure-MLX ``l <= 1`` tensor product matching
  ``DiffDock-Pocket`` (``models/layers.py:FasterTensorProduct``) weight layout,
  scaling, and ``mx.compile`` compatibility.
- ``scatter_sum`` and ``scatter_mean``: Functional, sink-node bucket-padding-safe
  edge-to-node scatter reductions compatible with ``mx.compile``.
- ``sinusoidal_embedding`` / ``get_timestep_embedding``: Diffusion timestep encodings.
- ``GaussianSmearing``: Radial basis distance expansion (constant ``_offset`` buffer
  outside ``parameters()`` so checkpoint conversion omits ``*.distance_expansion.offset``
  cleanly).
- ``AtomEncoder`` (for ``CGModel`` and Pocket score models) and ``OldAtomEncoder``
  (for ``AAOldModel`` and Pocket confidence models).
- ``TensorProductConvLayer`` (for ``CGModel``) and ``OldTensorProductConvLayer``
  (for ``AAOldModel`` and DiffDock-Pocket models).
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence

import mlx.core as mx
from e3nn_mlx import o3
from mlx import nn

from diffdock_mlx.config import resolve_lm_config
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
        include_bias: bool = True,
    ) -> None:
        """
        Initialize an ``EquivariantBatchNorm`` layer.

        :param irreps: Input/output irreducible representations specification.
        :param eps: Numerical stability constant added to variance (must be ``> 0``).
        :param momentum: Exponential moving-average momentum for running statistics.
        :param affine: Learn per-irrep scale weights (and scalar biases when ``include_bias``).
        :param include_bias: Learn additive biases for ``0e`` scalar irreps when ``affine=True``.
        :raises ValueError: If ``eps <= 0``.
        """
        super().__init__()
        if eps <= 0.0:
            raise ValueError(f"eps must be positive, got {eps}")

        self.irreps = o3.Irreps(irreps).remove_zero_multiplicities()
        self.irreps_in = self.irreps
        self.irreps_out = self.irreps
        self.eps = float(eps)
        self.momentum = float(momentum)
        self.affine = bool(affine)
        self.include_bias = bool(include_bias)

        # Precompute static irrep layout metadata outside Module's dict state so
        # `self.state` and `self.parameters()` contain only tensor parameters/buffers.
        layout: tuple[tuple[int, int, bool], ...] = tuple(
            (part.mul, part.ir.dim, part.ir.is_scalar()) for part in self.irreps
        )
        object.__setattr__(self, "_layout", layout)
        self._num_scalar: int = sum(mul for mul, _, is_scalar in layout if is_scalar)
        self._num_features: int = self.irreps.num_irreps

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
        self.freeze(keys=["running_mean", "running_var"], recurse=False)

    def _extra_repr(self) -> str:
        return (
            f"{self.irreps}, eps={self.eps}, momentum={self.momentum}, "
            f"affine={self.affine}, include_bias={self.include_bias}"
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

    def _train_forward(self, x: mx.array) -> mx.array:
        """
        Training-mode batch normalization forward pass matching PyTorch ``e3nn.nn.BatchNorm``.

        :param x: Input tensor of shape ``(batch, ..., irreps.dim)``.
        :return: Equivariantly normalized tensor with the same shape as ``x``.
        """
        orig_shape = x.shape
        batch = orig_shape[0]
        if batch == 0 or x.size == 0:
            return x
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
                field_mean = mx.mean(field, axis=(0, 1)).reshape(mul)
                field = field - field_mean.reshape(1, 1, mul, 1)
                rm = self.running_mean[scalar_cursor : scalar_cursor + mul]
                new_means.append(
                    (1.0 - self.momentum) * rm
                    + self.momentum * mx.stop_gradient(field_mean)
                )

            field_norm = mx.mean(field * field, axis=-1)
            var = mx.mean(field_norm, axis=(0, 1))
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

        if new_means:
            self.running_mean = mx.concatenate(new_means, axis=0)
        if new_vars:
            self.running_var = mx.concatenate(new_vars, axis=0)

        if not out_chunks:
            return x
        return mx.concatenate(out_chunks, axis=-1).reshape(orig_shape)

    def __call__(self, x: mx.array) -> mx.array:
        """
        Normalize equivariant feature tensor ``x`` in eval or train mode.

        :param x: Input tensor of shape ``(batch, ..., irreps.dim)``.
        :return: Equivariantly normalized tensor with the same shape as ``x``.
        :raises ValueError: If ``x.ndim < 2`` or ``x.shape[-1] != self.irreps.dim``.
        """
        if x.ndim < 2:
            raise ValueError(
                f"EquivariantBatchNorm expects at least 2D input (batch, ..., dim), got shape {x.shape}"
            )
        if x.shape[-1] != self.irreps.dim:
            raise ValueError(
                f"Expected last dimension {self.irreps.dim} for irreps {self.irreps}, got {x.shape[-1]}"
            )
        if not self.training:
            return self._eval_forward(x)
        return self._train_forward(x)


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
    :param embedding_dim: Output embedding width (must be ``>= 4``).
    :param max_positions: Maximum sinusoidal wavelength base (must be finite and ``> 0``).
    :return: Float32 embedding array of shape ``(len(timesteps), embedding_dim)``.
    :raises ValueError: If ``timesteps`` is not 1D, ``embedding_dim < 4``, or
        ``max_positions`` is non-finite or ``<= 0``.
    """
    if timesteps.ndim != 1:
        raise ValueError(f"Expected 1D timesteps tensor, got shape {timesteps.shape}")
    if embedding_dim < 4:
        raise ValueError(f"embedding_dim must be >= 4, got {embedding_dim}")
    if not math.isfinite(max_positions) or max_positions <= 0.0:
        raise ValueError(
            f"max_positions must be finite and > 0, got {max_positions}"
        )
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
    :param embedding_dim: Output embedding dimension (must be ``>= 4``).
    :param embedding_scale: Multiplicative scale applied to raw timesteps.
    :return: Callable mapping a 1D timestep array to ``(N, embedding_dim)``.
    :raises ValueError: If ``embedding_dim < 4``.
    :raises NotImplementedError: If ``embedding_type`` is unsupported.
    """
    if embedding_type == "sinusoidal":
        scale = float(embedding_scale)
        dim = int(embedding_dim)
        if dim < 4:
            raise ValueError(f"embedding_dim must be >= 4, got {dim}")
        return lambda x: sinusoidal_embedding(scale * x, dim)
    raise NotImplementedError(f"Unsupported embedding_type: {embedding_type!r}")


class GaussianSmearing(nn.Module):
    """Gaussian radial basis distance expansion matching ``models/layers.py``.

    Stores ``_offset`` with a leading underscore so it remains a fixed constant
    buffer outside ``model.parameters()`` (matching checkpoint conversion stripping
    of ``*.distance_expansion.offset``).
    """

    def __init__(
        self, start: float = 0.0, stop: float = 5.0, num_gaussians: int = 50
    ) -> None:
        """
        Initialize equally spaced Gaussian radial basis centers.

        :param start: Lower distance bound for the RBF centers.
        :param stop: Upper distance bound for the RBF centers (must differ from ``start``).
        :param num_gaussians: Number of Gaussian basis functions (must be ``>= 2``).
        :raises ValueError: If ``num_gaussians < 2``, ``start``/``stop`` are
            non-finite, or ``start == stop``.
        """
        super().__init__()
        if num_gaussians < 2:
            raise ValueError(f"num_gaussians must be >= 2, got {num_gaussians}")
        self.start = float(start)
        self.stop = float(stop)
        if not (math.isfinite(self.start) and math.isfinite(self.stop)):
            raise ValueError(
                f"start and stop must be finite, got start={self.start}, stop={self.stop}"
            )
        if self.start == self.stop:
            raise ValueError(
                f"start and stop must differ, got start={self.start}, stop={self.stop}"
            )
        self.num_gaussians = int(num_gaussians)
        step = (self.stop - self.start) / (self.num_gaussians - 1)
        self.coeff = -0.5 / (step * step)
        self._offset = mx.linspace(self.start, self.stop, self.num_gaussians)

    def __call__(self, dist: mx.array) -> mx.array:
        """
        Expand scalar distances into Gaussian radial basis features.

        :param dist: Distance tensor of arbitrary shape with ``N`` elements.
        :return: RBF feature matrix of shape ``(N, num_gaussians)``.
        """
        diff = dist.reshape(-1, 1) - self._offset.reshape(1, -1)
        return mx.exp(self.coeff * (diff * diff))


def make_fc_block(
    in_dim: int,
    hidden_dim: int,
    out_dim: int,
    layers: int = 2,
    dropout: float = 0.0,
) -> nn.Sequential:
    """
    Create a multi-layer MLP matching ``models/layers.py:FCBlock``.

    :param in_dim: Input feature dimension.
    :param hidden_dim: Hidden layer width.
    :param out_dim: Output feature dimension.
    :param layers: Number of linear layers (must be ``>= 2``).
    :param dropout: Dropout probability applied after intermediate activations.
    :return: ``nn.Sequential`` MLP block.
    :raises ValueError: If ``layers < 2``.
    """
    if layers < 2:
        raise ValueError(f"FCBlock requires layers >= 2, got {layers}")

    modules: list[nn.Module] = [
        nn.Linear(in_dim, hidden_dim),
        nn.ReLU(),
        nn.Dropout(dropout),
    ]
    for _ in range(layers - 2):
        modules.extend([nn.Linear(hidden_dim, hidden_dim), nn.ReLU(), nn.Dropout(dropout)])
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
        """
        Initialize the categorical, continuous, and optional LM node feature encoder.

        :param emb_dim: Output node embedding dimension.
        :param feature_dims: Tuple ``(categorical_vocab_sizes, num_continuous_features)``.
        :param sigma_embed_dim: Diffusion timestep/sigma embedding width.
        :param lm_embedding_dim: Language-model embedding width (``0`` when unused).
        """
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
        """
        Encode categorical and additional continuous/LM features into ``emb_dim`` vectors.

        :param x: Input node feature matrix of shape ``(N, num_features)``.
        :return: Encoded node embeddings of shape ``(N, emb_dim)``.
        :raises ValueError: If ``x.shape[1]`` does not match the expected feature count.
        """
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
        lm_embedding_dim: int = 1280,
    ) -> None:
        """
        Initialize the legacy categorical/scalar/LM node feature encoder.

        :param emb_dim: Output node embedding dimension.
        :param feature_dims: Tuple ``(categorical_vocab_sizes, num_continuous_features)``.
        :param sigma_embed_dim: Diffusion timestep/sigma embedding width.
        :param lm_embedding_type: Optional language-model embedding mode
            (``"esm"``, ``"precomputed"``, or ``None`` to disable LM features).
        :param lm_embedding_dim: Language-model embedding width used when
            ``lm_embedding_type`` is enabled (default ``1280`` for ESM-2 650M).
        :raises ValueError: If ``lm_embedding_type`` is unsupported or
            ``lm_embedding_dim <= 0`` when ``lm_embedding_type`` is enabled.
        """
        super().__init__()
        self.atom_embedding_list = [nn.Embedding(int(dim), emb_dim) for dim in feature_dims[0]]
        self.num_categorical_features = len(feature_dims[0])
        self.num_scalar_features = int(feature_dims[1]) + int(sigma_embed_dim)
        self.lm_embedding_type = None if lm_embedding_type is False else lm_embedding_type
        self.lm_embedding_dim = 0

        if self.num_scalar_features > 0:
            self.linear = nn.Linear(self.num_scalar_features, emb_dim)
        if self.lm_embedding_type is not None:
            if self.lm_embedding_type in ("esm", "precomputed"):
                lm_dim = int(lm_embedding_dim)
                if lm_dim <= 0:
                    raise ValueError(
                        f"lm_embedding_dim must be positive when lm_embedding_type is set, got {lm_dim}"
                    )
                self.lm_embedding_dim = lm_dim
            else:
                raise ValueError(
                    f"Unsupported lm_embedding_type for OldAtomEncoder: {lm_embedding_type!r}"
                )
            self.lm_embedding_layer = nn.Linear(self.lm_embedding_dim + emb_dim, emb_dim)

    def __call__(self, x: mx.array) -> mx.array:
        """
        Encode categorical, scalar, and optional LM features into ``emb_dim`` vectors.

        :param x: Input node feature matrix of shape ``(N, num_features)``.
        :return: Encoded node embeddings of shape ``(N, emb_dim)``.
        :raises ValueError: If ``x.shape[1]`` does not match the expected feature count.
        """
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
        if self.lm_embedding_dim > 0:
            x_embedding = self.lm_embedding_layer(
                mx.concatenate([x_embedding, x[:, -self.lm_embedding_dim :]], axis=1)
            )
        return x_embedding


def validate_lig_batch(
    lig_batch: mx.array | None,
    *,
    num_graphs: int,
    n_lig: int,
) -> mx.array:
    """
    Validate ``lig_batch`` for multi-graph (``num_graphs > 1``) model inputs.

    :param lig_batch: Per-atom graph index vector of shape ``(n_lig,)``, or ``None``.
    :param num_graphs: Number of batched graphs (``> 1``).
    :param n_lig: Total number of ligand atoms across all graphs in the batch.
    :return: The validated ``lig_batch`` array.
    :raises ValueError: If ``lig_batch`` is ``None`` or does not have shape ``(n_lig,)``.
    """
    if lig_batch is None:
        raise ValueError(
            "lig_batch is required when num_graphs > 1 "
            f"(got num_graphs={num_graphs}, lig_batch=None)"
        )
    if tuple(lig_batch.shape) != (int(n_lig),):
        raise ValueError(
            f"lig_batch must have shape ({int(n_lig)},) when num_graphs={num_graphs}, "
            f"got {tuple(lig_batch.shape)}"
        )
    return lig_batch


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


_INV_SQRT2: float = 1.0 / math.sqrt(2.0)
_INV_SQRT3: float = 1.0 / math.sqrt(3.0)


class FasterTensorProduct(nn.Module):
    """Pure-MLX ``l <= 1`` tensor product matching ``DiffDock-Pocket`` verbatim.

    Exact port of ``models/layers.py:FasterTensorProduct`` for first-order
    spherical harmonics ``sh_irreps = 1x0e + 1x1o`` and ``l in {0, 1}`` node
    irreps (``0e``, ``1o``, ``1e``, ``0o``). Preserves the exact upstream flat
    weight packing order (``0e``, ``1o``, ``1e``, ``0o``), per-path Clebsch-Gordan
    factors (``1/sqrt(3)`` dot products, ``1/sqrt(2)`` cross products), and
    ``1/sqrt(in_paths)`` weight normalization so ``fc`` weights load with
    ``strict=True``.

    All non-tensor metadata is stored via ``object.__setattr__`` so
    ``self.parameters()`` and ``self.state`` remain empty (zero ``*.tp.*`` keys)
    and ``mx.compile(..., inputs=model.state)`` traces cleanly.

    :ivar in_irreps: Normalized input node irreps (``l <= 1``).
    :ivar sh_irreps: First-order spherical harmonic irreps (``1x0e + 1x1o``).
    :ivar out_irreps: Normalized output message irreps (``l <= 1``).
    :ivar weight_numel: Total number of flat external weights expected per edge.
    """

    def __init__(
        self,
        in_irreps: o3.Irreps | str,
        sh_irreps: o3.Irreps | str,
        out_irreps: o3.Irreps | str,
    ) -> None:
        """
        Initialize a first-order ``FasterTensorProduct`` module.

        :param in_irreps: Input feature irreps containing only ``0e, 1o, 1e, 0o``.
        :param sh_irreps: Spherical harmonic irreps; must equal ``1x0e + 1x1o``.
        :param out_irreps: Output feature irreps containing only ``0e, 1o, 1e, 0o``.
        :raises ValueError: If ``sh_irreps != 1x0e + 1x1o``, or if ``in_irreps``
            or ``out_irreps`` contains unsupported (``l > 1``) or duplicate irreps.
        """
        super().__init__()
        sh = o3.Irreps(sh_irreps).remove_zero_multiplicities()
        if sh != o3.Irreps("1x0e + 1x1o"):
            raise ValueError(
                f"FasterTensorProduct requires sh_irreps == '1x0e+1x1o', got {sh}"
            )
        in_ir = o3.Irreps(in_irreps).remove_zero_multiplicities()
        out_ir = o3.Irreps(out_irreps).remove_zero_multiplicities()

        in_muls: dict[str, int] = {"0e": 0, "1o": 0, "1e": 0, "0o": 0}
        out_muls: dict[str, int] = {"0e": 0, "1o": 0, "1e": 0, "0o": 0}
        for part in in_ir:
            key = str(part.ir)
            if key not in in_muls:
                raise ValueError(
                    f"FasterTensorProduct only supports l in {{0, 1}} in_irreps, got {part.ir}"
                )
            if in_muls[key] != 0:
                raise ValueError(f"Duplicate irrep {key!r} in in_irreps: {in_ir}")
            in_muls[key] = part.mul

        for part in out_ir:
            key = str(part.ir)
            if key not in out_muls:
                raise ValueError(
                    f"FasterTensorProduct only supports l in {{0, 1}} out_irreps, got {part.ir}"
                )
            if out_muls[key] != 0:
                raise ValueError(f"Duplicate irrep {key!r} in out_irreps: {out_ir}")
            out_muls[key] = part.mul

        weight_shapes: dict[str, tuple[int, int]] = {
            "0e": (in_muls["0e"] + in_muls["1o"], out_muls["0e"]),
            "1o": (in_muls["0e"] + in_muls["1o"] + in_muls["1e"], out_muls["1o"]),
            "1e": (in_muls["1o"] + in_muls["1e"] + in_muls["0o"], out_muls["1e"]),
            "0o": (in_muls["1e"] + in_muls["0o"], out_muls["0o"]),
        }
        weight_numel = sum(a * b for a, b in weight_shapes.values())

        in_slices: tuple[tuple[str, int, int, int, int], ...] = tuple(
            (str(part.ir), sl.start, sl.stop, part.mul, part.ir.l)
            for part, sl in zip(in_ir, in_ir.slices(), strict=True)
        )
        out_order: tuple[str, ...] = tuple(str(part.ir) for part in out_ir)

        weight_meta: dict[str, tuple[int, int, int, int, float]] = {}
        cursor = 0
        for key, (in_c, out_c) in weight_shapes.items():
            size = in_c * out_c
            inv_sqrt_in = (1.0 / math.sqrt(in_c)) if in_c > 0 else 0.0
            weight_meta[key] = (cursor, cursor + size, in_c, out_c, inv_sqrt_in)
            cursor += size

        # Store static metadata outside nn.Module._state so parameters()/state stay empty.
        object.__setattr__(self, "in_irreps", in_ir)
        object.__setattr__(self, "sh_irreps", sh)
        object.__setattr__(self, "out_irreps", out_ir)
        object.__setattr__(self, "irreps_in1", in_ir)
        object.__setattr__(self, "irreps_in2", sh)
        object.__setattr__(self, "irreps_out", out_ir)
        object.__setattr__(self, "weight_numel", weight_numel)
        object.__setattr__(self, "_in_slices", in_slices)
        object.__setattr__(self, "_out_order", out_order)
        object.__setattr__(self, "_out_set", frozenset(out_order))
        object.__setattr__(self, "_weight_meta", weight_meta)

    def _extra_repr(self) -> str:
        return (
            f"in_irreps={self.in_irreps}, sh_irreps={self.sh_irreps}, "
            f"out_irreps={self.out_irreps}, weight_numel={self.weight_numel}"
        )

    def __call__(self, x: mx.array, sh: mx.array, weight: mx.array) -> mx.array:
        """
        Evaluate the weighted first-order tensor product.

        :param x: Input node features of shape ``(..., in_irreps.dim)``.
        :param sh: Edge spherical harmonics ``1x0e + 1x1o`` of shape ``(..., 4)``.
        :param weight: External per-edge weights of shape ``(..., weight_numel)``.
        :return: Output features of shape ``(..., out_irreps.dim)``.
        :raises ValueError: If trailing feature, SH, or weight dimensions do not match.
        """
        if x.shape[-1] != self.in_irreps.dim:
            raise ValueError(
                f"FasterTensorProduct expected x.shape[-1] == {self.in_irreps.dim}, got {x.shape[-1]}"
            )
        if sh.shape[-1] != 4:
            raise ValueError(
                f"FasterTensorProduct expected sh.shape[-1] == 4, got {sh.shape[-1]}"
            )
        if weight.shape[-1] != self.weight_numel:
            raise ValueError(
                f"FasterTensorProduct expected weight.shape[-1] == {self.weight_numel}, got {weight.shape[-1]}"
            )

        x_batch = x.shape[:-1]
        w_batch = weight.shape[:-1]

        in_dict: dict[str, mx.array] = {}
        for key, start, stop, mul, l_order in self._in_slices:
            part = x[..., start:stop]
            if l_order == 1:
                part = part.reshape(*x_batch, mul, 3)
            in_dict[key] = part

        sh_0e = sh[..., 0]
        sh_1o = sh[..., 1:]
        sh_0e_s = sh_0e[..., None]
        sh_0e_v = sh_0e[..., None, None]
        sh_1o_v = sh_1o[..., None, :]

        out_terms: dict[str, list[mx.array]] = {k: [] for k in self._out_order}
        if "0e" in in_dict:
            x_0e = in_dict["0e"]
            if "0e" in self._out_set:
                out_terms["0e"].append(x_0e * sh_0e_s)
            if "1o" in self._out_set:
                out_terms["1o"].append(x_0e[..., None] * sh_1o_v)
        if "1o" in in_dict:
            x_1o = in_dict["1o"]
            if "0e" in self._out_set:
                out_terms["0e"].append(mx.sum(x_1o * sh_1o_v, axis=-1) * _INV_SQRT3)
            if "1o" in self._out_set:
                out_terms["1o"].append(x_1o * sh_0e_v)
            if "1e" in self._out_set:
                out_terms["1e"].append(
                    mx.linalg.cross(x_1o, sh_1o_v, axis=-1) * _INV_SQRT2
                )
        if "1e" in in_dict:
            x_1e = in_dict["1e"]
            if "1o" in self._out_set:
                out_terms["1o"].append(
                    mx.linalg.cross(x_1e, sh_1o_v, axis=-1) * _INV_SQRT2
                )
            if "1e" in self._out_set:
                out_terms["1e"].append(x_1e * sh_0e_v)
            if "0o" in self._out_set:
                out_terms["0o"].append(mx.sum(x_1e * sh_1o_v, axis=-1) * _INV_SQRT3)
        if "0o" in in_dict:
            x_0o = in_dict["0o"]
            if "1e" in self._out_set:
                out_terms["1e"].append(x_0o[..., None] * sh_1o_v)
            if "0o" in self._out_set:
                out_terms["0o"].append(x_0o * sh_0e_s)

        out_parts: list[mx.array] = []
        for key in self._out_order:
            w_start, w_stop, in_c, out_c, inv_sqrt_in = self._weight_meta[key]
            terms = out_terms[key]
            if key in ("0e", "0o"):
                if in_c == 0:
                    out_parts.append(mx.zeros((*x_batch, out_c), dtype=x.dtype))
                else:
                    feats = (
                        terms[0] if len(terms) == 1 else mx.concatenate(terms, axis=-1)
                    )
                    w = weight[..., w_start:w_stop].reshape(*w_batch, in_c, out_c)
                    out_parts.append(
                        mx.matmul(feats[..., None, :], w).squeeze(axis=-2) * inv_sqrt_in
                    )
            else:
                if in_c == 0:
                    out_parts.append(mx.zeros((*x_batch, out_c * 3), dtype=x.dtype))
                else:
                    feats = (
                        terms[0] if len(terms) == 1 else mx.concatenate(terms, axis=-2)
                    )
                    w = weight[..., w_start:w_stop].reshape(*w_batch, in_c, out_c)
                    out_vec = mx.matmul(w.swapaxes(-1, -2), feats) * inv_sqrt_in
                    out_parts.append(out_vec.reshape(*out_vec.shape[:-2], out_c * 3))

        if not out_parts:
            return mx.zeros((*x_batch, 0), dtype=x.dtype)
        if len(out_parts) == 1:
            return out_parts[0]
        return mx.concatenate(out_parts, axis=-1)


def _pad_right(x: mx.array, target_dim: int) -> mx.array:
    """Zero-pad the last dimension of ``x`` up to ``target_dim``."""
    pad = target_dim - x.shape[-1]
    if pad <= 0:
        return x
    return mx.pad(x, [(0, 0)] * (x.ndim - 1) + [(0, pad)])


def _apply_batch_norm_with_empty_mask(
    batch_norm: EquivariantBatchNorm,
    x: mx.array,
    has_edges: mx.array,
    *,
    fallback: mx.array,
) -> mx.array:
    """
    Apply ``batch_norm`` while masking empty-edge outputs and preserving training stats.

    In ``eval()`` mode this performs zero extra state operations. In ``train()``
    mode, ``running_mean`` and ``running_var`` are restored via ``mx.where``
    when ``has_edges`` is ``False`` so all-masked empty edges never corrupt
    running statistics and no host ``.item()`` sync is introduced.

    :param batch_norm: ``EquivariantBatchNorm`` module to evaluate.
    :param x: Input node feature tensor of shape ``(N, dim)``.
    :param has_edges: Scalar boolean MLX array indicating whether at least one
        unmasked real edge is present.
    :param fallback: Tensor returned when ``has_edges`` is ``False``.
    :return: Normalized tensor when ``has_edges`` is ``True``, else ``fallback``.
    """
    if not batch_norm.training:
        bn_out = batch_norm(x)
        return mx.where(has_edges, bn_out, fallback)

    prev_mean = batch_norm.running_mean
    prev_var = batch_norm.running_var
    bn_out = batch_norm(x)
    if prev_mean.size > 0:
        batch_norm.running_mean = mx.where(has_edges, batch_norm.running_mean, prev_mean)
    if prev_var.size > 0:
        batch_norm.running_var = mx.where(has_edges, batch_norm.running_var, prev_var)
    return mx.where(has_edges, bn_out, fallback)


def _init_tp_conv_layer(
    layer: nn.Module,
    in_irreps: o3.Irreps | str,
    sh_irreps: o3.Irreps | str,
    out_irreps: o3.Irreps | str,
    n_edge_features: int,
    *,
    residual: bool,
    batch_norm: bool,
    dropout: float,
    hidden_features: int | None,
    edge_groups: int,
    tp_weights_layers: int,
    preserve_unsimplified_sh: bool,
    use_custom_kernel: bool,
    faster: bool,
    skip_bn_if_empty: bool,
) -> None:
    """
    Initialize shared attributes and submodules on a tensor-product conv layer.

    Assigns ``in_irreps``, ``sh_irreps``, ``out_irreps``, ``out_size``,
    ``residual``, ``faster``, ``skip_bn_if_empty``, ``tp``, ``fc``, and
    ``batch_norm`` directly onto ``layer`` so ``strict=True`` parameter key
    paths remain identical across checkpoints.

    :param layer: Target conv layer instance to populate.
    :param in_irreps: Sender node input irreps.
    :param sh_irreps: Edge spherical harmonic irreps.
    :param out_irreps: Receiver node output irreps.
    :param n_edge_features: Input edge feature dimension to ``fc``.
    :param residual: Enable residual connection flag on ``layer``.
    :param batch_norm: Instantiate ``EquivariantBatchNorm(out_irreps)`` when ``True``.
    :param dropout: Dropout probability inside ``fc``.
    :param hidden_features: Hidden width of ``fc`` (defaults to ``n_edge_features``).
    :param edge_groups: Number of edge-weight MLP blocks (``>= 1``).
    :param tp_weights_layers: Number of linear layers in each ``fc`` block.
    :param preserve_unsimplified_sh: Preserve unsimplified ``sh_irreps`` path ordering
        when ``faster=False``.
    :param use_custom_kernel: Enable custom Metal tensor-product kernels when ``faster=False``.
    :param faster: Use ``FasterTensorProduct`` instead of ``o3.TensorProduct`` when ``True``.
    :param skip_bn_if_empty: Skip ``batch_norm`` on zero real edges when ``True``.
    :raises ValueError: If ``edge_groups < 1``.
    """
    if edge_groups < 1:
        raise ValueError(f"edge_groups must be >= 1, got {edge_groups}")
    layer.in_irreps = o3.Irreps(in_irreps)
    layer.sh_irreps = o3.Irreps(sh_irreps)
    layer.out_irreps = o3.Irreps(out_irreps)
    layer.out_size = layer.out_irreps.dim
    layer.residual = bool(residual)
    layer.faster = bool(faster)
    layer.skip_bn_if_empty = bool(skip_bn_if_empty)

    hidden_dim = n_edge_features if hidden_features is None else int(hidden_features)
    if layer.faster:
        layer.tp = FasterTensorProduct(
            layer.in_irreps,
            layer.sh_irreps,
            layer.out_irreps,
        )
    else:
        layer.tp = make_fully_connected_tp(
            layer.in_irreps,
            layer.sh_irreps,
            layer.out_irreps,
            preserve_unsimplified_sh=preserve_unsimplified_sh,
            use_custom_kernel=use_custom_kernel,
        )

    if edge_groups == 1:
        layer.fc = make_fc_block(
            n_edge_features,
            hidden_dim,
            layer.tp.weight_numel,
            layers=tp_weights_layers,
            dropout=dropout,
        )
    else:
        layer.fc = [
            make_fc_block(
                n_edge_features,
                hidden_dim,
                layer.tp.weight_numel,
                layers=tp_weights_layers,
                dropout=dropout,
            )
            for _ in range(edge_groups)
        ]

    layer.batch_norm = (
        EquivariantBatchNorm(layer.out_irreps) if batch_norm else None
    )


class TensorProductConvLayer(nn.Module):
    """Equivariant tensor-product message-passing layer for ``CGModel`` and Pocket models.

    Matches ``models/tensor_layers.py:TensorProductConvLayer`` verbatim:
    - Uses ``FasterTensorProduct`` when ``faster=True`` (``sh_lmax=1, l <= 1``),
      otherwise ``o3.FullyConnectedTensorProduct(..., shared_weights=False)`` (or
      unsimplified ``o3.TensorProduct`` when ``preserve_unsimplified_sh=True``).
    - Messages flow ``sender (edge_src) -> receiver (edge_dst)`` with bucket-safe
      ``scatter_mean`` (or ``scatter_sum``).
    - Applies ``EquivariantBatchNorm`` **before** the residual addition, with
      ``mx.compile``-safe zero-edge BN skipping when ``skip_bn_if_empty=True``.
    """

    in_irreps: o3.Irreps
    sh_irreps: o3.Irreps
    out_irreps: o3.Irreps
    out_size: int
    residual: bool
    edge_groups: int
    faster: bool
    skip_bn_if_empty: bool
    tp: nn.Module
    fc: nn.Sequential | list[nn.Sequential]
    batch_norm: EquivariantBatchNorm | None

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
        preserve_unsimplified_sh: bool = False,
        use_custom_kernel: bool = True,
        faster: bool = False,
        skip_bn_if_empty: bool = True,
    ) -> None:
        """
        Initialize a ``TensorProductConvLayer``.

        :param in_irreps: Sender node input irreps.
        :param sh_irreps: Edge spherical harmonic irreps.
        :param out_irreps: Receiver node output irreps.
        :param n_edge_features: Input edge feature dimension to ``fc``.
        :param residual: Add padded residual connection after ``batch_norm`` when ``True``.
        :param batch_norm: Enable ``EquivariantBatchNorm`` on aggregated messages.
        :param dropout: Dropout probability inside ``fc``.
        :param hidden_features: Hidden width of ``fc`` (defaults to ``n_edge_features``).
        :param edge_groups: Number of separate edge-weight MLPs (``1`` for single-group).
        :param tp_weights_layers: Number of linear layers in each ``fc`` block.
        :param preserve_unsimplified_sh: Preserve unsimplified ``sh_irreps`` path ordering
            when ``faster=False``.
        :param use_custom_kernel: Enable custom Metal tensor-product kernels when ``faster=False``.
        :param faster: Use ``FasterTensorProduct`` instead of ``o3.TensorProduct`` when ``True``.
        :param skip_bn_if_empty: Skip ``batch_norm`` (returning zero updates) when there are
            zero real edges (both ``edge_src.shape[0] == 0`` and all-zero ``edge_mask``).
        :raises ValueError: If ``edge_groups < 1`` or ``tp_weights_layers < 2``.
        """
        super().__init__()
        self.edge_groups = int(edge_groups)
        _init_tp_conv_layer(
            self,
            in_irreps,
            sh_irreps,
            out_irreps,
            n_edge_features,
            residual=residual,
            batch_norm=batch_norm,
            dropout=dropout,
            hidden_features=hidden_features,
            edge_groups=self.edge_groups,
            tp_weights_layers=tp_weights_layers,
            preserve_unsimplified_sh=preserve_unsimplified_sh,
            use_custom_kernel=use_custom_kernel,
            faster=faster,
            skip_bn_if_empty=skip_bn_if_empty,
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
    ) -> mx.array:
        """
        Single edge-group forward pass (``edge_groups == 1``).

        :param sender_attr: Sender node feature tensor of shape ``(N_src, in_dim)``.
        :param edge_src: Sender node indices of shape ``(E,)``.
        :param edge_dst: Receiver node indices of shape ``(E,)`` (with optional sink ``out_nodes``).
        :param edge_attr: Edge feature tensor of shape ``(E, n_edge_features)``.
        :param edge_sh: Edge spherical harmonics of shape ``(E, sh_dim)``.
        :param out_nodes: Number of receiver nodes (defaults to ``sender_attr.shape[0]``).
        :param reduce: Scatter reduction (``"mean"`` or ``"sum"``).
        :param edge_mask: Optional binary float mask of shape ``(E,)`` for bucket padding.
        :param receiver_attr: Optional receiver node tensor for residual addition.
        :return: Updated receiver features of shape ``(out_nodes, out_size)``.
        :raises ValueError: If ``edge_groups != 1`` or ``reduce`` is unsupported.
        """
        if self.edge_groups != 1:
            raise ValueError("forward_single requires edge_groups == 1")
        n_out = sender_attr.shape[0] if out_nodes is None else int(out_nodes)
        res_base = sender_attr if receiver_attr is None else receiver_attr

        if edge_src.shape[0] == 0:
            out = mx.zeros((n_out, self.out_size), dtype=sender_attr.dtype)
            if not self.skip_bn_if_empty and self.batch_norm is not None:
                out = self.batch_norm(out)
        else:
            assert isinstance(self.fc, nn.Sequential)
            weights = self.fc(edge_attr)
            msg = self.tp(sender_attr[edge_src], edge_sh, weights)
            if reduce == "mean":
                out = scatter_mean(msg, edge_dst, dim_size=n_out, edge_mask=edge_mask)
            elif reduce == "sum":
                out = scatter_sum(msg, edge_dst, dim_size=n_out, edge_mask=edge_mask)
            else:
                raise ValueError(f"Unsupported reduce={reduce!r}")

            if self.batch_norm is not None:
                if self.skip_bn_if_empty and edge_mask is not None:
                    has_edges = mx.sum(edge_mask) > 0
                    out = _apply_batch_norm_with_empty_mask(
                        self.batch_norm, out, has_edges, fallback=mx.zeros_like(out)
                    )
                else:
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
        """
        Multi-group forward pass over ``(edge_src, edge_dst, edge_attr, edge_sh, edge_mask)``.

        :param node_attr: Sender node features of shape ``(N_src, in_dim)``.
        :param group_inputs: Sequence of ``edge_groups`` tuples
            ``(edge_src, edge_dst, edge_attr, edge_sh, edge_mask)``.
        :param out_nodes: Number of receiver nodes (defaults to ``node_attr.shape[0]``).
        :param reduce: Scatter reduction (``"mean"`` or ``"sum"``).
        :param receiver_attr: Optional receiver node tensor for residual addition.
        :return: Updated receiver features of shape ``(out_nodes, out_size)``.
        :raises ValueError: If ``len(group_inputs) != edge_groups`` or ``reduce`` is unsupported.
        """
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
        all_masked = True
        mask_total = mx.array(0.0, dtype=dtype)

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
            if edge_mask is None:
                all_masked = False
            else:
                mask_total = mask_total + mx.sum(edge_mask.astype(dtype))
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
            if not self.skip_bn_if_empty and self.batch_norm is not None:
                out = self.batch_norm(out)
        else:
            if reduce == "mean":
                denom = mx.maximum(total_counts, mx.array(1.0, dtype=dtype))[:, None]
                out = total_out / denom
            elif reduce == "sum":
                out = total_out
            else:
                raise ValueError(f"Unsupported reduce={reduce!r}")

            if self.batch_norm is not None:
                if self.skip_bn_if_empty and all_masked:
                    has_edges = mask_total > 0
                    out = _apply_batch_norm_with_empty_mask(
                        self.batch_norm, out, has_edges, fallback=mx.zeros_like(out)
                    )
                else:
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
    ) -> mx.array:
        """
        Alias for :meth:`forward_single` on single-group layers (``edge_groups == 1``).

        :param sender_attr: Sender node feature tensor of shape ``(N_src, in_dim)``.
        :param edge_src: Sender node indices of shape ``(E,)``.
        :param edge_dst: Receiver node indices of shape ``(E,)`` (with optional sink ``out_nodes``).
        :param edge_attr: Edge feature tensor of shape ``(E, n_edge_features)``.
        :param edge_sh: Edge spherical harmonics of shape ``(E, sh_dim)``.
        :param out_nodes: Number of receiver nodes (defaults to ``sender_attr.shape[0]``).
        :param reduce: Scatter reduction (``"mean"`` or ``"sum"``).
        :param edge_mask: Optional binary float mask of shape ``(E,)`` for bucket padding.
        :param receiver_attr: Optional receiver node tensor for residual addition.
        :return: Updated receiver features of shape ``(out_nodes, out_size)``.
        :raises ValueError: If ``edge_groups != 1`` or ``reduce`` is unsupported.
        """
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
        )


class OldTensorProductConvLayer(nn.Module):
    """Equivariant message-passing layer for ``AAOldModel`` and DiffDock-Pocket models.

    Matches ``models/tensor_layers.py:OldTensorProductConvLayer`` (blind DiffDock-L)
    and ``DiffDock-Pocket/models/score_model.py:TensorProductConvLayer`` verbatim:
    - Always uses 2-layer ``fc`` MLP (``Linear -> ReLU -> Dropout -> Linear``).
    - Selects ``FasterTensorProduct`` when ``faster=True`` (``sh_lmax=1, l <= 1``)
      and ``o3.FullyConnectedTensorProduct`` when ``faster=False``.
    - Applies optional residual **before** ``EquivariantBatchNorm`` (note both
      ``AAOldModel`` and DiffDock-Pocket instantiate every layer with ``residual=False``).
    - When ``skip_bn_if_empty=True`` (default when ``faster=True``, ``False`` by
      default when ``faster=False`` to preserve blind ``AAOldModel``), zero-edge
      inputs skip ``batch_norm`` (preserving any pre-BN residual, or returning
      exact zeros when ``residual=False``) in both eager
      (``edge_src.shape[0] == 0``) and ``mx.compile`` bucket-padded
      (all-zero ``edge_mask``) paths.
    """

    in_irreps: o3.Irreps
    sh_irreps: o3.Irreps
    out_irreps: o3.Irreps
    out_size: int
    residual: bool
    faster: bool
    skip_bn_if_empty: bool
    tp: nn.Module
    fc: nn.Sequential
    batch_norm: EquivariantBatchNorm | None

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
        faster: bool = False,
        skip_bn_if_empty: bool | None = None,
        preserve_unsimplified_sh: bool = False,
    ) -> None:
        """
        Initialize an ``OldTensorProductConvLayer``.

        :param in_irreps: Sender node input irreps.
        :param sh_irreps: Edge spherical harmonic irreps.
        :param out_irreps: Receiver node output irreps.
        :param n_edge_features: Input edge feature dimension to ``fc``.
        :param residual: Add padded residual connection before ``batch_norm`` when ``True``.
        :param batch_norm: Enable ``EquivariantBatchNorm`` on aggregated messages.
        :param dropout: Dropout probability inside ``fc``.
        :param hidden_features: Hidden width of ``fc`` (defaults to ``n_edge_features``).
        :param use_custom_kernel: Enable custom Metal tensor-product kernels when ``faster=False``.
        :param faster: Use ``FasterTensorProduct`` instead of ``o3.TensorProduct`` when ``True``.
        :param skip_bn_if_empty: When ``True``, skip ``batch_norm`` on empty edge sets
            (both ``edge_src.shape[0] == 0`` and all-zero ``edge_mask``), keeping
            pre-BN residual additions intact (returning exact zeros when ``residual=False``).
            Defaults to ``faster`` (``False`` for blind ``AAOldModel``, ``True`` for Pocket
            ``faster=True`` layers).
        :param preserve_unsimplified_sh: Preserve unsimplified ``sh_irreps`` path ordering
            when ``faster=False``.
        """
        super().__init__()
        faster_flag = bool(faster)
        _init_tp_conv_layer(
            self,
            in_irreps,
            sh_irreps,
            out_irreps,
            n_edge_features,
            residual=residual,
            batch_norm=batch_norm,
            dropout=dropout,
            hidden_features=hidden_features,
            edge_groups=1,
            tp_weights_layers=2,
            preserve_unsimplified_sh=preserve_unsimplified_sh,
            use_custom_kernel=use_custom_kernel,
            faster=faster_flag,
            skip_bn_if_empty=(
                faster_flag if skip_bn_if_empty is None else bool(skip_bn_if_empty)
            ),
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
    ) -> mx.array:
        """
        Run equivariant message passing over a single edge group.

        :param sender_attr: Sender node feature tensor of shape ``(N_src, in_dim)``.
        :param edge_src: Sender node indices of shape ``(E,)``.
        :param edge_dst: Receiver node indices of shape ``(E,)`` (with optional sink ``out_nodes``).
        :param edge_attr: Edge feature tensor of shape ``(E, n_edge_features)``.
        :param edge_sh: Edge spherical harmonics of shape ``(E, sh_dim)``.
        :param out_nodes: Number of receiver nodes (defaults to ``sender_attr.shape[0]``).
        :param reduce: Scatter reduction (``"mean"`` or ``"sum"``).
        :param edge_mask: Optional binary float mask of shape ``(E,)`` for bucket padding.
        :param receiver_attr: Optional receiver node tensor for residual addition.
        :return: Updated receiver features of shape ``(out_nodes, out_size)``.
        :raises ValueError: If ``reduce`` is not ``"mean"`` or ``"sum"``.
        """
        n_out = sender_attr.shape[0] if out_nodes is None else int(out_nodes)
        res_base = sender_attr if receiver_attr is None else receiver_attr

        if edge_src.shape[0] == 0:
            out = mx.zeros((n_out, self.out_size), dtype=sender_attr.dtype)
            if self.residual:
                out = out + _pad_right(res_base, out.shape[-1])
            if self.batch_norm is not None and not self.skip_bn_if_empty:
                out = self.batch_norm(out)
            return out.astype(sender_attr.dtype)

        weights = self.fc(edge_attr)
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
            if self.skip_bn_if_empty and edge_mask is not None:
                has_edges = mx.sum(edge_mask) > 0
                out = _apply_batch_norm_with_empty_mask(
                    self.batch_norm, out, has_edges, fallback=out
                )
            else:
                out = self.batch_norm(out)
        return out.astype(sender_attr.dtype)


__all__ = [
    "IN_LIG_EDGE_FEATURES",
    "LIG_FEATURE_DIMS",
    "REC_ATOM_FEATURE_DIMS",
    "REC_RESIDUE_FEATURE_DIMS",
    "AtomEncoder",
    "EquivariantBatchNorm",
    "FasterTensorProduct",
    "GaussianSmearing",
    "OldAtomEncoder",
    "OldTensorProductConvLayer",
    "TensorProductConvLayer",
    "get_irrep_seq",
    "get_timestep_embedding",
    "make_fc_block",
    "make_fully_connected_tp",
    "resolve_lm_config",
    "scatter_mean",
    "scatter_sum",
    "sinusoidal_embedding",
    "unsimplified_full_tp_irreps",
    "validate_lig_batch",
]
