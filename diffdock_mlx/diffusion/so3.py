"""IGSO(3) diffusion lookup tables and SO(3) exponential-map rotation utilities.

Matches ``gcorso/DiffDock`` ``v1.1.3`` (``utils/so3.py`` and ``utils/geometry.py``)
verbatim while caching precomputed lookup tables cleanly under
``~/.cache/diffdock-mlx/tables/`` via atomic writes (never cluttering CWD).
"""

from __future__ import annotations

import os
import tempfile
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import overload

import mlx.core as mx
import numpy as np

MIN_EPS: float = 0.0005
MAX_EPS: float = 4.0
N_EPS: int = 2000
X_N: int = 2000
L_EXPANSION: int = 2000

DEFAULT_TABLES_CACHE_DIR = Path.home() / ".cache" / "diffdock-mlx" / "tables"
_SO3_CACHE_FILENAME = "so3_tables_v1.npz"


@dataclass(frozen=True)
class SO3Tables:
    """Precomputed IGSO(3) lookup tables matching upstream ``utils/so3.py``."""

    omegas_array: np.ndarray  # (X_N,) float64
    cdf_vals: np.ndarray  # (N_EPS, X_N) float64
    score_norms: np.ndarray  # (N_EPS, X_N) float64
    exp_score_norms: np.ndarray  # (N_EPS,) float64


_CACHED_TABLES: dict[Path, SO3Tables] = {}


def _compute_so3_tables() -> SO3Tables:
    """Compute exact IGSO(3) tables via BLAS matrix multiplication (equivalent to ``so3.py``)."""
    eps_array = 10.0 ** np.linspace(np.log10(MIN_EPS), np.log10(MAX_EPS), N_EPS)
    omegas_array = np.linspace(0.0, np.pi, X_N + 1)[1:]

    l_vec = np.arange(L_EXPANSION, dtype=np.float64)[:, None]  # (L, 1)
    omega_row = omegas_array[None, :]  # (1, X_N)

    # Basis matrices independent of eps: (L, X_N)
    two_l_plus_1 = 2.0 * l_vec + 1.0
    lo = np.sin(omega_row / 2.0)
    dlo = 0.5 * np.cos(omega_row / 2.0)
    hi = np.sin((l_vec + 0.5) * omega_row)
    dhi = (l_vec + 0.5) * np.cos((l_vec + 0.5) * omega_row)

    exp_basis = two_l_plus_1 * hi / lo
    d_basis = two_l_plus_1 * (lo * dhi - hi * dlo) / (lo ** 2)

    # Gaussian weights over l for every eps: (N_EPS, L)
    l_sq = (l_vec[:, 0] * (l_vec[:, 0] + 1.0))[None, :]  # (1, L)
    weights = np.exp(-0.5 * (eps_array[:, None] ** 2) * l_sq)

    # Two float64 DGEMMs reproduce the exact upstream 2000-term truncated series
    exp_vals = weights @ exp_basis  # (N_EPS, X_N)
    d_sigma = weights @ d_basis  # (N_EPS, X_N)

    pdf_vals = exp_vals * (1.0 - np.cos(omega_row)) / np.pi
    cdf_vals = np.cumsum(pdf_vals, axis=1) / X_N * np.pi
    score_norms = d_sigma / exp_vals
    with np.errstate(invalid="ignore"):
        exp_score_norms = np.sqrt(
            np.sum((score_norms ** 2) * pdf_vals, axis=1)
            / np.sum(pdf_vals, axis=1)
            / np.pi
        )

    return SO3Tables(
        omegas_array=np.ascontiguousarray(omegas_array, dtype=np.float64),
        cdf_vals=np.ascontiguousarray(cdf_vals, dtype=np.float64),
        score_norms=np.ascontiguousarray(score_norms, dtype=np.float64),
        exp_score_norms=np.ascontiguousarray(exp_score_norms, dtype=np.float64),
    )


def _atomic_write(path: Path, writer: Callable[[str], None], *, suffix: str) -> None:
    """Write ``path`` atomically via a same-directory temp file and ``os.replace``."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(
        dir=str(path.parent),
        prefix=f".{path.stem}.",
        suffix=suffix,
    )
    os.close(fd)
    try:
        writer(tmp_name)
        os.replace(tmp_name, path)
    except Exception:
        if os.path.exists(tmp_name):
            os.unlink(tmp_name)
        raise


def _save_tables_atomic(path: Path, tables: SO3Tables) -> None:
    _atomic_write(
        path,
        lambda tmp: np.savez(
            tmp,
            omegas_array=tables.omegas_array,
            cdf_vals=tables.cdf_vals,
            score_norms=tables.score_norms,
            exp_score_norms=tables.exp_score_norms,
        ),
        suffix=".npz",
    )


def _load_tables_from_disk(path: Path) -> SO3Tables | None:
    if not path.is_file():
        return None
    try:
        with np.load(path) as data:
            omegas = np.asarray(data["omegas_array"], dtype=np.float64)
            cdf = np.asarray(data["cdf_vals"], dtype=np.float64)
            sn = np.asarray(data["score_norms"], dtype=np.float64)
            esn = np.asarray(data["exp_score_norms"], dtype=np.float64)
        if (
            omegas.shape != (X_N,)
            or cdf.shape != (N_EPS, X_N)
            or sn.shape != (N_EPS, X_N)
            or esn.shape != (N_EPS,)
        ):
            return None
        return SO3Tables(
            omegas_array=omegas,
            cdf_vals=cdf,
            score_norms=sn,
            exp_score_norms=esn,
        )
    except (OSError, ValueError, KeyError):
        return None


def get_so3_tables(cache_dir: Path | str | None = None) -> SO3Tables:
    """Load (or compute and atomically cache) IGSO(3) lookup tables."""
    root = Path(cache_dir).expanduser() if cache_dir is not None else DEFAULT_TABLES_CACHE_DIR
    cache_path = root / _SO3_CACHE_FILENAME
    if cache_path in _CACHED_TABLES:
        return _CACHED_TABLES[cache_path]

    tables = _load_tables_from_disk(cache_path)
    if tables is None:
        tables = _compute_so3_tables()
        _save_tables_atomic(cache_path, tables)

    _CACHED_TABLES[cache_path] = tables
    return tables


def _eps_to_index(eps: float | np.ndarray) -> np.ndarray | int:
    eps_arr = np.maximum(np.asarray(eps, dtype=np.float64), MIN_EPS)
    idx = (
        (np.log10(eps_arr) - np.log10(MIN_EPS))
        / (np.log10(MAX_EPS) - np.log10(MIN_EPS))
        * N_EPS
    )
    clipped = np.clip(np.around(idx), 0.0, float(N_EPS - 1)).astype(np.int64)
    if eps_arr.ndim == 0:
        return int(clipped.item())
    return clipped


def sample(
    eps: float,
    rng: np.random.Generator | None = None,
    *,
    cache_dir: Path | str | None = None,
) -> float:
    """Sample a rotation angle ``omega in (0, pi]`` from the marginal IGSO(3) density."""
    tables = get_so3_tables(cache_dir=cache_dir)
    eps_idx = int(_eps_to_index(float(eps)))
    u = float(rng.random()) if rng is not None else float(np.random.rand())
    return float(np.interp(u, tables.cdf_vals[eps_idx], tables.omegas_array))


def sample_vec(
    eps: float,
    rng: np.random.Generator | None = None,
    *,
    cache_dir: Path | str | None = None,
) -> np.ndarray:
    """Sample an axis-angle rotation vector ``(3,)`` from IGSO(3)(eps)."""
    vec = rng.standard_normal(3) if rng is not None else np.random.randn(3)
    norm = float(np.linalg.norm(vec))
    if norm < 1e-12:
        vec = np.array([1.0, 0.0, 0.0], dtype=np.float64)
    else:
        vec = vec / norm
    return (vec * sample(eps, rng=rng, cache_dir=cache_dir)).astype(np.float64)


def score_vec(
    eps: float,
    vec: np.ndarray,
    *,
    cache_dir: Path | str | None = None,
) -> np.ndarray:
    """Evaluate the IGSO(3) score vector ``grad_R log p_eps(R)`` at axis-angle ``vec``."""
    tables = get_so3_tables(cache_dir=cache_dir)
    eps_idx = int(_eps_to_index(float(eps)))
    vec_arr = np.asarray(vec, dtype=np.float64)
    om = float(np.linalg.norm(vec_arr))
    if om < 1e-12:
        return np.zeros_like(vec_arr)
    mag = float(np.interp(om, tables.omegas_array, tables.score_norms[eps_idx]))
    return mag * vec_arr / om


@overload
def score_norm(eps: mx.array, *, cache_dir: Path | str | None = None) -> mx.array: ...


@overload
def score_norm(
    eps: float | np.ndarray, *, cache_dir: Path | str | None = None
) -> np.ndarray: ...


def score_norm(
    eps: float | np.ndarray | mx.array,
    *,
    cache_dir: Path | str | None = None,
) -> np.ndarray | mx.array:
    """Look up expected IGSO(3) score norm ``sqrt(E[||s||^2] / pi)`` as float32."""
    is_mlx = isinstance(eps, mx.array)
    eps_np = np.asarray(eps, dtype=np.float64)
    tables = get_so3_tables(cache_dir=cache_dir)
    idx = _eps_to_index(eps_np)
    out = np.asarray(tables.exp_score_norms[idx], dtype=np.float32)
    if is_mlx:
        return mx.array(out, dtype=mx.float32)
    return out


def axis_angle_to_quaternion(axis_angle: np.ndarray) -> np.ndarray:
    """Convert axis-angle vector(s) ``(..., 3)`` to unit quaternion(s) ``(..., 4)`` (real-first).

    Matches ``.ref/DiffDock/utils/geometry.py:39-69`` verbatim, including the small-angle
    Taylor expansion ``0.5 - angle^2 / 48`` for ``|angle| < 1e-6``.
    """
    aa = np.asarray(axis_angle, dtype=np.float64)
    angles = np.linalg.norm(aa, axis=-1, keepdims=True)
    half_angles = 0.5 * angles
    small = np.abs(angles) < 1e-6
    safe_angles = np.where(small, 1.0, angles)
    sin_half_over_angle = np.where(
        small,
        0.5 - (angles * angles) / 48.0,
        np.sin(half_angles) / safe_angles,
    )
    return np.concatenate([np.cos(half_angles), aa * sin_half_over_angle], axis=-1)


def quaternion_to_matrix(quaternions: np.ndarray) -> np.ndarray:
    """Convert real-first quaternion(s) ``(..., 4)`` to rotation matrix(ces) ``(..., 3, 3)``."""
    q = np.asarray(quaternions, dtype=np.float64)
    r, i, j, k = q[..., 0], q[..., 1], q[..., 2], q[..., 3]
    two_s = 2.0 / np.sum(q * q, axis=-1)
    mat = np.stack(
        [
            1.0 - two_s * (j * j + k * k),
            two_s * (i * j - k * r),
            two_s * (i * k + j * r),
            two_s * (i * j + k * r),
            1.0 - two_s * (i * i + k * k),
            two_s * (j * k - i * r),
            two_s * (i * k - j * r),
            two_s * (j * k + i * r),
            1.0 - two_s * (i * i + j * j),
        ],
        axis=-1,
    )
    return mat.reshape(*q.shape[:-1], 3, 3)


def axis_angle_to_matrix(axis_angle: np.ndarray) -> np.ndarray:
    """SO(3) exponential map: axis-angle ``(..., 3)`` -> rotation matrix ``(..., 3, 3)``."""
    return quaternion_to_matrix(axis_angle_to_quaternion(axis_angle))


def apply_so3_rotation(
    pos: np.ndarray,
    rot_vec: np.ndarray,
    tr_vec: np.ndarray | None = None,
) -> np.ndarray:
    """Rotate coordinates ``(N, 3)`` around their geometric center by ``exp(rot_vec)`` (+ translation).

    Matches ``.ref/DiffDock/utils/diffusion_utils.py:36-38, 84-86`` verbatim.
    """
    pts = np.asarray(pos, dtype=np.float64)
    center = np.mean(pts, axis=0, keepdims=True)
    rot_mat = axis_angle_to_matrix(np.asarray(rot_vec, dtype=np.float64).reshape(3))
    out = (pts - center) @ rot_mat.T + center
    if tr_vec is not None:
        out = out + np.asarray(tr_vec, dtype=np.float64).reshape(1, 3)
    return out.astype(np.float32)


__all__ = [
    "DEFAULT_TABLES_CACHE_DIR",
    "L_EXPANSION",
    "MAX_EPS",
    "MIN_EPS",
    "N_EPS",
    "X_N",
    "SO3Tables",
    "apply_so3_rotation",
    "axis_angle_to_matrix",
    "axis_angle_to_quaternion",
    "get_so3_tables",
    "quaternion_to_matrix",
    "sample",
    "sample_vec",
    "score_norm",
    "score_vec",
]
