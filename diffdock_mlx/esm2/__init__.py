"""Native MLX ESM-2 protein language model and embedding cache."""

from __future__ import annotations

import importlib
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from diffdock_mlx.esm2.cache import (
        DEFAULT_ESM2_CACHE_DIR,
        DEFAULT_ESM2_MODEL_ID,
        compute_or_load_esm2_chain_embeddings,
        compute_or_load_esm2_embeddings,
        esm2_cache_key,
        esm2_cache_path,
    )
    from diffdock_mlx.esm2.model import (
        DEFAULT_ESM2_VOCAB,
        ESM2Config,
        ESM2EncoderLayer,
        ESM2Model,
        ESM2SelfAttention,
        ESM2Tokenizer,
        map_hf_esm2_weights,
    )

_LAZY_EXPORTS: dict[str, str] = {
    # cache
    "DEFAULT_ESM2_CACHE_DIR": "diffdock_mlx.esm2.cache",
    "DEFAULT_ESM2_MODEL_ID": "diffdock_mlx.esm2.cache",
    "compute_or_load_esm2_chain_embeddings": "diffdock_mlx.esm2.cache",
    "compute_or_load_esm2_embeddings": "diffdock_mlx.esm2.cache",
    "esm2_cache_key": "diffdock_mlx.esm2.cache",
    "esm2_cache_path": "diffdock_mlx.esm2.cache",
    # model
    "DEFAULT_ESM2_VOCAB": "diffdock_mlx.esm2.model",
    "ESM2Config": "diffdock_mlx.esm2.model",
    "ESM2EncoderLayer": "diffdock_mlx.esm2.model",
    "ESM2Model": "diffdock_mlx.esm2.model",
    "ESM2SelfAttention": "diffdock_mlx.esm2.model",
    "ESM2Tokenizer": "diffdock_mlx.esm2.model",
    "map_hf_esm2_weights": "diffdock_mlx.esm2.model",
}

__all__ = [
    "DEFAULT_ESM2_CACHE_DIR",
    "DEFAULT_ESM2_MODEL_ID",
    "DEFAULT_ESM2_VOCAB",
    "ESM2Config",
    "ESM2EncoderLayer",
    "ESM2Model",
    "ESM2SelfAttention",
    "ESM2Tokenizer",
    "compute_or_load_esm2_chain_embeddings",
    "compute_or_load_esm2_embeddings",
    "esm2_cache_key",
    "esm2_cache_path",
    "map_hf_esm2_weights",
]


def __getattr__(name: str) -> Any:
    """
    Lazily resolve public ``diffdock_mlx.esm2`` symbols without eager heavy imports.

    :param name: Attribute name requested on ``diffdock_mlx.esm2``.
    :return: Resolved class, function, or constant from the owning submodule.
    :raises AttributeError: If ``name`` is not a public export of ``diffdock_mlx.esm2``.
    """
    module_name = _LAZY_EXPORTS.get(name)
    if module_name is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    module = importlib.import_module(module_name)
    return getattr(module, name)


def __dir__() -> list[str]:
    """
    Return sorted module attributes including all lazily exported symbols.

    :return: Sorted list of available attribute names on ``diffdock_mlx.esm2``.
    """
    return sorted(set(globals()) | set(__all__))
