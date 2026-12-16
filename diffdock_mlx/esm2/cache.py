"""SHA-256 disk cache and lazy-load/release wrapper for ESM-2 protein embeddings."""

from __future__ import annotations

import gc
import hashlib
import os
import sys
import tempfile
from collections.abc import Sequence
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from diffdock_mlx.esm2.model import ESM2Model

# Kept in sync with diffdock_mlx.esm2.model.DEFAULT_ESM2_MODEL_ID to avoid eager MLX/HF imports.
DEFAULT_ESM2_MODEL_ID = "facebook/esm2_t33_650M_UR50D"
DEFAULT_ESM2_CACHE_DIR = Path.home() / ".cache" / "diffdock-mlx" / "esm2"
_EMBEDDING_KEY = "embedding"
_EMBEDDING_DIM = 1280


def esm2_cache_key(sequence: str, model_id: str = DEFAULT_ESM2_MODEL_ID) -> str:
    """
    Compute the deterministic SHA-256 cache key for ``model_id + ":" + sequence``.

    :param sequence: Protein chain amino acid sequence.
    :param model_id: Hugging Face model identifier.
    :return: Hex-encoded SHA-256 digest string.
    """
    return hashlib.sha256(f"{model_id}:{sequence}".encode()).hexdigest()


def esm2_cache_path(
    sequence: str,
    cache_dir: Path | str | None = None,
    model_id: str = DEFAULT_ESM2_MODEL_ID,
) -> Path:
    """
    Return the ``.safetensors`` cache file path for a single chain sequence.

    :param sequence: Protein chain amino acid sequence.
    :param cache_dir: Optional cache root directory (defaults to ``~/.cache/diffdock-mlx/esm2``).
    :param model_id: Hugging Face model identifier.
    :return: Full ``Path`` to the chain's ``.safetensors`` cache file.
    """
    root = Path(cache_dir).expanduser() if cache_dir is not None else DEFAULT_ESM2_CACHE_DIR
    return root / f"{esm2_cache_key(sequence, model_id=model_id)}.safetensors"


def _load_cached_embedding(path: Path, expected_len: int) -> np.ndarray | None:
    """Load a cached ``(L, D)`` float32 embedding, returning ``None`` on miss or corruption."""
    if not path.is_file():
        return None
    from safetensors import SafetensorError
    from safetensors.numpy import load_file

    try:
        tensors = load_file(str(path))
        emb = tensors.get(_EMBEDDING_KEY)
        if emb is None or emb.ndim != 2 or emb.shape[0] != expected_len:
            return None
        return np.ascontiguousarray(emb, dtype=np.float32)
    except (OSError, ValueError, SafetensorError):
        return None


def _save_cached_embedding_atomic(path: Path, embedding: np.ndarray) -> None:
    """Write a ``(L, D)`` float32 embedding to ``path`` atomically via temp file + rename."""
    from safetensors.numpy import save_file

    path.parent.mkdir(parents=True, exist_ok=True)
    arr = np.ascontiguousarray(embedding, dtype=np.float32)
    fd, tmp_name = tempfile.mkstemp(
        dir=str(path.parent),
        prefix=f".{path.stem}.",
        suffix=".tmp",
    )
    os.close(fd)
    try:
        save_file({_EMBEDDING_KEY: arr}, tmp_name)
        os.replace(tmp_name, path)
    except Exception:
        if os.path.exists(tmp_name):
            os.unlink(tmp_name)
        raise


def _load_esm2_model(
    model_id: str,
    *,
    model_dir: Path | str | None = None,
) -> ESM2Model:
    """Instantiate and load the ESM-2 model (isolated helper for clean test spying)."""
    from diffdock_mlx.esm2.model import ESM2Model

    return ESM2Model.from_pretrained(model_id, local_dir=model_dir)


def compute_or_load_esm2_chain_embeddings(
    chains: Sequence[str],
    cache_dir: Path | str | None = None,
    model_id: str = DEFAULT_ESM2_MODEL_ID,
    *,
    model_dir: Path | str | None = None,
    max_tokens_per_batch: int = 4096,
) -> list[np.ndarray]:
    """
    Return per-chain ``(L_i, D)`` float32 ESM-2 embeddings in exact passed chain order.

    Only instantiates the ESM-2 model when at least one non-empty chain misses the disk
    cache, deduplicates identical missed chains within the same call, and immediately
    releases weights (``del esm_model; gc.collect()``, plus ``mx.clear_cache()`` if
    ``mlx.core`` is loaded) after atomic caching. Empty chain strings return
    ``(0, 1280)`` arrays without touching disk or loading the model.

    :param chains: Protein chain amino acid sequences in PDB file reading order.
    :param cache_dir: Directory for per-chain ``.safetensors`` cache files. Defaults to
        ``~/.cache/diffdock-mlx/esm2``.
    :param model_id: Hugging Face model identifier (default ``facebook/esm2_t33_650M_UR50D``,
        hidden size ``D = 1280``).
    :param model_dir: Optional local directory for ESM-2 model weights. When ``None``,
        resolves via :func:`diffdock_mlx.nn.weights.resolve_esm2_model_dir`
        (``./models/esm2`` or ``<DIFFDOCK_MLX_DOWNLOAD_DIR>/esm2``, with non-default
        ``model_id`` values isolated under a slug subdirectory).
    :param max_tokens_per_batch: Token budget for batching cache-miss chains together.
    :return: List of contiguous ``(L_i, D)`` float32 NumPy arrays in input chain order.
    """
    if not chains:
        return []

    root = Path(cache_dir).expanduser() if cache_dir is not None else DEFAULT_ESM2_CACHE_DIR
    per_chain: list[np.ndarray | None] = [None] * len(chains)
    missed_order: list[str] = []
    missed_indices_by_seq: dict[str, list[int]] = {}

    for idx, seq in enumerate(chains):
        if not seq:
            per_chain[idx] = np.zeros((0, _EMBEDDING_DIM), dtype=np.float32)
            continue
        cached = _load_cached_embedding(
            esm2_cache_path(seq, cache_dir=root, model_id=model_id),
            expected_len=len(seq),
        )
        if cached is not None:
            per_chain[idx] = cached
        else:
            if seq not in missed_indices_by_seq:
                missed_order.append(seq)
                missed_indices_by_seq[seq] = []
            missed_indices_by_seq[seq].append(idx)

    if missed_order:
        esm_model: ESM2Model | None = None
        try:
            esm_model = (
                _load_esm2_model(model_id, model_dir=model_dir)
                if model_dir is not None
                else _load_esm2_model(model_id)
            )
            computed = esm_model.embed_chains(
                missed_order,
                max_tokens_per_batch=max_tokens_per_batch,
            )
            for seq, emb in zip(missed_order, computed, strict=True):
                emb_f32 = np.ascontiguousarray(emb, dtype=np.float32)
                _save_cached_embedding_atomic(
                    esm2_cache_path(seq, cache_dir=root, model_id=model_id),
                    emb_f32,
                )
                for idx in missed_indices_by_seq[seq]:
                    per_chain[idx] = emb_f32
        finally:
            del esm_model
            gc.collect()
            mx_mod = sys.modules.get("mlx.core")
            if mx_mod is not None:
                mx_mod.clear_cache()

    return [arr for arr in per_chain if arr is not None]


def compute_or_load_esm2_embeddings(
    chains: Sequence[str],
    cache_dir: Path | str | None = None,
    model_id: str = DEFAULT_ESM2_MODEL_ID,
    *,
    model_dir: Path | str | None = None,
    max_tokens_per_batch: int = 4096,
) -> np.ndarray:
    """
    Compute or load cached ESM-2 embeddings, concatenated strictly in passed chain order.

    :param chains: Protein chain amino acid sequences in PDB file reading order.
    :param cache_dir: Directory for per-chain ``.safetensors`` cache files. Defaults to
        ``~/.cache/diffdock-mlx/esm2``.
    :param model_id: Hugging Face model identifier (default ``facebook/esm2_t33_650M_UR50D``,
        hidden size ``D = 1280``).
    :param model_dir: Optional local directory for ESM-2 model weights. When ``None``,
        resolves via :func:`diffdock_mlx.nn.weights.resolve_esm2_model_dir`
        (``./models/esm2`` or ``<DIFFDOCK_MLX_DOWNLOAD_DIR>/esm2``, with non-default
        ``model_id`` values isolated under a slug subdirectory).
    :param max_tokens_per_batch: Token budget for batching cache-miss chains together.
    :return: Contiguous ``np.ndarray`` of shape ``(sum(L_i), D)`` and dtype ``float32``
        (returns shape ``(0, 1280)`` when ``chains`` is empty).
    """
    per_chain = compute_or_load_esm2_chain_embeddings(
        chains,
        cache_dir=cache_dir,
        model_id=model_id,
        model_dir=model_dir,
        max_tokens_per_batch=max_tokens_per_batch,
    )
    if not per_chain:
        return np.zeros((0, _EMBEDDING_DIM), dtype=np.float32)
    return np.ascontiguousarray(np.concatenate(per_chain, axis=0), dtype=np.float32)


__all__ = [
    "DEFAULT_ESM2_CACHE_DIR",
    "DEFAULT_ESM2_MODEL_ID",
    "compute_or_load_esm2_chain_embeddings",
    "compute_or_load_esm2_embeddings",
    "esm2_cache_key",
    "esm2_cache_path",
]
