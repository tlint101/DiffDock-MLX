"""Shared atomic disk-cache helpers for SO(3) and torus diffusion lookup tables.

Pure stdlib + NumPy (never imports ``mlx``, ``scipy``, or ``torch``).
"""

from __future__ import annotations

import contextlib
import logging
import os
import tempfile
import zipfile
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any, TypeVar

import numpy as np

logger = logging.getLogger(__name__)
_T = TypeVar("_T")

CORRUPT_CACHE_ERRORS: tuple[type[BaseException], ...] = (
    OSError,
    ValueError,
    KeyError,
    TypeError,
    EOFError,
    zipfile.BadZipFile,
)


def is_file_safe(path: Path) -> bool:
    """Return ``True`` if ``path`` is a readable regular file, treating ``OSError`` as ``False``."""
    try:
        return path.is_file()
    except OSError:
        return False


def resolve_default_tables_cache_dir() -> Path:
    """Resolve default cache directory via ``XDG_CACHE_HOME``, ``HOME``, or ``tempfile.gettempdir()``."""
    xdg = os.environ.get("XDG_CACHE_HOME", "").strip()
    if xdg:
        try:
            xdg_path = Path(xdg).expanduser()
        except RuntimeError:
            xdg_path = None
        if xdg_path is not None and xdg_path.is_absolute():
            return xdg_path / "diffdock-mlx" / "tables"

    home_env = os.environ.get("HOME")
    if home_env is None or home_env.strip():
        try:
            return Path.home() / ".cache" / "diffdock-mlx" / "tables"
        except RuntimeError:
            pass
    return Path(tempfile.gettempdir()) / "diffdock-mlx" / "tables"


INITIAL_DEFAULT_TABLES_CACHE_DIR: Path = resolve_default_tables_cache_dir()
DEFAULT_TABLES_CACHE_DIR: Path = INITIAL_DEFAULT_TABLES_CACHE_DIR


def resolve_tables_cache_dir(
    cache_dir: Path | str | None = None, *, module_defaults: tuple[Path, ...] = ()
) -> Path:
    """Resolve effective cache directory from explicit override, patched defaults, or environment."""
    if cache_dir is not None:
        return Path(cache_dir).expanduser()
    for mod_default in (*module_defaults, DEFAULT_TABLES_CACHE_DIR):
        if mod_default != INITIAL_DEFAULT_TABLES_CACHE_DIR:
            return Path(mod_default).expanduser()
    return resolve_default_tables_cache_dir()


def atomic_write(path: Path, writer: Callable[[str], None], *, suffix: str) -> bool:
    """Write ``path`` atomically via temp file + ``os.replace``, degrading gracefully on ``OSError``.

    :param path: Destination cache file path.
    :param writer: Callable accepting a temporary filename and writing the payload.
    :param suffix: Temporary file extension suffix (e.g. ``".npy"`` or ``".npz"``).
    :return: ``True`` on success, ``False`` if skipped due to ``OSError``.
    """
    tmp_name: str | None = None
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp_name = tempfile.mkstemp(dir=str(path.parent), prefix=f".{path.stem}.", suffix=suffix)
        os.close(fd)
        writer(tmp_name)
        os.replace(tmp_name, path)
        return True
    except BaseException as exc:
        if tmp_name is not None:
            with contextlib.suppress(OSError):
                if os.path.exists(tmp_name):
                    os.unlink(tmp_name)
        if isinstance(exc, OSError):
            logger.warning(
                "Unable to write lookup-table cache %s (%s); continuing with in-memory table.",
                path,
                exc,
            )
            return False
        raise


def save_npy_atomic(path: Path, arr: np.ndarray) -> bool:
    """Atomically save a contiguous float64 array to ``path`` (``.npy``)."""
    return atomic_write(
        path, lambda tmp: np.save(tmp, np.ascontiguousarray(arr, dtype=np.float64)), suffix=".npy"
    )


def save_npz_atomic(path: Path, **arrays: np.ndarray) -> bool:
    """Atomically save named arrays to an uncompressed ``.npz`` archive."""
    return atomic_write(path, lambda tmp: np.savez(tmp, **arrays), suffix=".npz")


def load_npy_1d(path: Path, expected_len: int) -> np.ndarray | None:
    """Safely load a 1-D float64 ``.npy`` array of length ``expected_len`` (``allow_pickle=False``)."""
    if not is_file_safe(path):
        return None
    try:
        loaded = np.load(path, allow_pickle=False)
        if not isinstance(loaded, np.ndarray):
            if hasattr(loaded, "close"):
                loaded.close()
            return None
        arr = np.asarray(loaded, dtype=np.float64)
        return np.ascontiguousarray(arr, dtype=np.float64) if arr.shape == (expected_len,) else None
    except CORRUPT_CACHE_ERRORS:
        return None


def load_npz_arrays(
    path: Path, expected_shapes: Mapping[str, tuple[int, ...]]
) -> dict[str, np.ndarray] | None:
    """Safely load and shape-validate selected keys from an ``.npz`` cache (``allow_pickle=False``)."""
    if not is_file_safe(path):
        return None
    try:
        with np.load(path, allow_pickle=False) as data:
            out: dict[str, np.ndarray] = {}
            for key, expected_shape in expected_shapes.items():
                arr = np.asarray(data[key], dtype=np.float64)
                if arr.shape != expected_shape:
                    return None
                out[key] = np.ascontiguousarray(arr, dtype=np.float64)
            return out
    except CORRUPT_CACHE_ERRORS:
        return None


def load_cached_1d_table(
    sn_path: Path,
    npz_path: Path,
    *,
    npz_key: str,
    expected_len: int,
    sn_cache: dict[Path, np.ndarray],
    tables_cache: Mapping[Path, Any],
    table_attr: str,
) -> np.ndarray | None:
    """Resolve a 1-D score-norm cache (memory -> full table -> ``.npy`` -> single-key ``.npz``)."""
    if sn_path in sn_cache:
        return sn_cache[sn_path]
    if npz_path in tables_cache:
        arr = getattr(tables_cache[npz_path], table_attr)
        sn_cache[sn_path] = arr
        return arr
    arr = load_npy_1d(sn_path, expected_len)
    if arr is not None:
        sn_cache[sn_path] = arr
        return arr
    loaded = load_npz_arrays(npz_path, {npz_key: (expected_len,)})
    if loaded is not None:
        arr = loaded[npz_key]
        save_npy_atomic(sn_path, arr)
        sn_cache[sn_path] = arr
        return arr
    return None


def load_or_compute_tables(
    cache_path: Path,
    sn_path: Path,
    *,
    tables_cache: dict[Path, _T],
    sn_cache: dict[Path, np.ndarray],
    sn_attr: str,
    load_fn: Callable[[Path], _T | None],
    compute_fn: Callable[[], _T],
    save_fn: Callable[[Path, _T], bool],
) -> _T:
    """Load, or compute and atomically cache, a full lookup-table object plus its companion ``.npy``."""
    if cache_path in tables_cache:
        return tables_cache[cache_path]
    recomputed = False
    tables = load_fn(cache_path)
    if tables is None:
        tables = compute_fn()
        save_fn(cache_path, tables)
        recomputed = True
    sn_arr = getattr(tables, sn_attr)
    if recomputed or not is_file_safe(sn_path):
        save_npy_atomic(sn_path, sn_arr)
    tables_cache[cache_path] = tables
    sn_cache[sn_path] = sn_arr
    return tables
