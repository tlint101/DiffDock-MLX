"""IGSO(3) diffusion lookup tables and SO(3) exponential-map rotation utilities.

Matches ``gcorso/DiffDock`` ``v1.1.3`` (``utils/so3.py`` and ``utils/geometry.py``)
and ``plainerman/DiffDock-Pocket`` (``utils/so3.py``, which omits the ``0.5`` factor
in ``exp(-l*(l+1)*eps**2)`` and uses ``MIN_EPS=0.01, MAX_EPS=2.0, N_EPS=1000``)
while caching precomputed lookup tables cleanly under
``~/.cache/diffdock-mlx/tables/`` via atomic writes (never cluttering CWD).
"""

from __future__ import annotations

import sys
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, overload

import numpy as np

from diffdock_mlx.diffusion import _cache

if TYPE_CHECKING:
    import mlx.core as mx

MIN_EPS: float = 0.0005
MAX_EPS: float = 4.0
N_EPS: int = 2000
X_N: int = 2000
L_EXPANSION: int = 2000

# DiffDock-Pocket / RLDiff IGSO(3) grid (plainerman/DiffDock-Pocket utils/so3.py)
POCKET_MIN_EPS: float = 0.01
POCKET_MAX_EPS: float = 2.0
POCKET_N_EPS: int = 1000
POCKET_X_N: int = 2000
POCKET_L_EXPANSION: int = 2000

VALID_SO3_TABLES: tuple[str, ...] = ("diffdock_l", "pocket")

DEFAULT_TABLES_CACHE_DIR: Path = _cache.DEFAULT_TABLES_CACHE_DIR
_SO3_CACHE_FILENAME = "so3_tables_v1.npz"
_SO3_SCORE_NORM_FILENAME = "so3_exp_score_norm_v1.npy"
_POCKET_SO3_CACHE_FILENAME = "pocket_so3_tables_v1.npz"
_POCKET_SO3_SCORE_NORM_FILENAME = "pocket_so3_exp_score_norm_v1.npy"


def _resolve_tables_cache_dir(cache_dir: Path | str | None = None) -> Path:
    return _cache.resolve_tables_cache_dir(cache_dir, module_defaults=(DEFAULT_TABLES_CACHE_DIR,))


@dataclass(frozen=True)
class _SO3TableSpec:
    """Grid and kernel specification for an IGSO(3) lookup table variant."""

    min_eps: float
    max_eps: float
    n_eps: int
    x_n: int
    l_expansion: int
    exp_factor: float
    cache_filename: str
    score_norm_cache_filename: str


_DIFFDOCK_L_SPEC = _SO3TableSpec(
    min_eps=MIN_EPS,
    max_eps=MAX_EPS,
    n_eps=N_EPS,
    x_n=X_N,
    l_expansion=L_EXPANSION,
    exp_factor=0.5,
    cache_filename=_SO3_CACHE_FILENAME,
    score_norm_cache_filename=_SO3_SCORE_NORM_FILENAME,
)

_POCKET_SPEC = _SO3TableSpec(
    min_eps=POCKET_MIN_EPS,
    max_eps=POCKET_MAX_EPS,
    n_eps=POCKET_N_EPS,
    x_n=POCKET_X_N,
    l_expansion=POCKET_L_EXPANSION,
    exp_factor=1.0,
    cache_filename=_POCKET_SO3_CACHE_FILENAME,
    score_norm_cache_filename=_POCKET_SO3_SCORE_NORM_FILENAME,
)


def _resolve_table_spec(table: str) -> _SO3TableSpec:
    """
    Resolve a table selector string to its grid and kernel specification.

    :param table: Table name (``"diffdock_l"`` or ``"pocket"``).
    :return: Matching :class:`_SO3TableSpec`.
    :raises ValueError: If ``table`` is not in :data:`VALID_SO3_TABLES`.
    """
    key = str(table).strip().lower()
    if key == "diffdock_l":
        return _DIFFDOCK_L_SPEC
    if key == "pocket":
        return _POCKET_SPEC
    raise ValueError(
        f"Unsupported SO(3) table {table!r}; expected one of {VALID_SO3_TABLES}."
    )


@dataclass(frozen=True)
class SO3Tables:
    """Precomputed IGSO(3) lookup tables matching upstream ``utils/so3.py``."""

    omegas_array: np.ndarray  # (X_N,) float64
    cdf_vals: np.ndarray  # (N_EPS, X_N) float64
    score_norms: np.ndarray  # (N_EPS, X_N) float64
    exp_score_norms: np.ndarray  # (N_EPS,) float64


_CACHED_TABLES: dict[Path, SO3Tables] = {}
_CACHED_EXP_SCORE_NORMS: dict[Path, np.ndarray] = {}


def _compute_so3_tables(spec: _SO3TableSpec = _DIFFDOCK_L_SPEC) -> SO3Tables:
    """
    Compute exact IGSO(3) tables via float64 BLAS matrix multiplication.

    Reproduces the truncated Fourier series in upstream ``utils/so3.py`` using
    ``exp(-spec.exp_factor * l * (l + 1) * eps**2)`` (``0.5`` for DiffDock-L,
    ``1.0`` for DiffDock-Pocket / RLDiff).

    :param spec: Grid and exponent-factor specification.
    :return: Precomputed :class:`SO3Tables` in contiguous float64 arrays.
    """
    eps_array = 10.0 ** np.linspace(
        np.log10(spec.min_eps), np.log10(spec.max_eps), spec.n_eps
    )
    omegas_array = np.linspace(0.0, np.pi, spec.x_n + 1)[1:]

    l_vec = np.arange(spec.l_expansion, dtype=np.float64)[:, None]  # (L, 1)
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
    weights = np.exp(-spec.exp_factor * (eps_array[:, None] ** 2) * l_sq)

    # Two float64 DGEMMs reproduce the exact upstream 2000-term truncated series
    exp_vals = weights @ exp_basis  # (N_EPS, X_N)
    d_sigma = weights @ d_basis  # (N_EPS, X_N)

    pdf_vals = exp_vals * (1.0 - np.cos(omega_row)) / np.pi
    cdf_vals = np.cumsum(pdf_vals, axis=1) / spec.x_n * np.pi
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


def _load_exp_score_norm_from_disk(
    path: Path, spec: _SO3TableSpec = _DIFFDOCK_L_SPEC
) -> np.ndarray | None:
    return _cache.load_npy_1d(path, spec.n_eps)


def _save_tables_atomic(path: Path, tables: SO3Tables) -> bool:
    return _cache.save_npz_atomic(
        path,
        omegas_array=tables.omegas_array,
        cdf_vals=tables.cdf_vals,
        score_norms=tables.score_norms,
        exp_score_norms=tables.exp_score_norms,
    )


def _load_tables_from_disk(
    path: Path, spec: _SO3TableSpec = _DIFFDOCK_L_SPEC
) -> SO3Tables | None:
    loaded = _cache.load_npz_arrays(
        path,
        {
            "omegas_array": (spec.x_n,),
            "cdf_vals": (spec.n_eps, spec.x_n),
            "score_norms": (spec.n_eps, spec.x_n),
            "exp_score_norms": (spec.n_eps,),
        },
    )
    return SO3Tables(**loaded) if loaded is not None else None


def _get_exp_score_norms(
    cache_dir: Path | str | None = None,
    *,
    table: str = "diffdock_l",
) -> np.ndarray:
    """
    Fast-path 16 KB / 8 KB loader for ``exp_score_norms`` without pinning full tables.

    Avoids loading or retaining the 64–96 MB ``cdf_vals`` and ``score_norms`` arrays
    in :data:`_CACHED_TABLES` during inference.

    :param cache_dir: Optional directory for cached lookup tables; defaults to
        ``$XDG_CACHE_HOME/diffdock-mlx/tables/`` or ``~/.cache/diffdock-mlx/tables/``.
    :param table: Table variant (``"diffdock_l"`` or ``"pocket"``).
    :return: Contiguous float64 ``exp_score_norms`` array of shape ``(spec.n_eps,)``.
    :raises ValueError: If ``table`` is not supported.
    """
    spec = _resolve_table_spec(table)
    root = _resolve_tables_cache_dir(cache_dir)
    sn_path = root / spec.score_norm_cache_filename
    tables_path = root / spec.cache_filename
    arr = _cache.load_cached_1d_table(
        sn_path,
        tables_path,
        npz_key="exp_score_norms",
        expected_len=spec.n_eps,
        sn_cache=_CACHED_EXP_SCORE_NORMS,
        tables_cache=_CACHED_TABLES,
        table_attr="exp_score_norms",
    )
    if arr is not None:
        return arr

    tables = _compute_so3_tables(spec=spec)
    _save_tables_atomic(tables_path, tables)
    _cache.save_npy_atomic(sn_path, tables.exp_score_norms)
    _CACHED_EXP_SCORE_NORMS[sn_path] = tables.exp_score_norms
    return tables.exp_score_norms


def get_so3_tables(
    cache_dir: Path | str | None = None,
    *,
    table: str = "diffdock_l",
) -> SO3Tables:
    """
    Load (or compute and atomically cache) IGSO(3) lookup tables.

    Also populates the lightweight ``.npy`` ``exp_score_norms`` fast cache so
    subsequent :func:`score_norm` calls do not need to open the full ``.npz`` archive.

    :param cache_dir: Optional directory for cached ``.npz``/``.npy`` tables; defaults to
        ``$XDG_CACHE_HOME/diffdock-mlx/tables/`` or ``~/.cache/diffdock-mlx/tables/``.
    :param table: Table variant — ``"diffdock_l"`` (default blind DiffDock-L v1.1.3)
        or ``"pocket"`` (DiffDock-Pocket / RLDiff).
    :return: Precomputed :class:`SO3Tables` instance.
    :raises ValueError: If ``table`` is not supported.
    """
    spec = _resolve_table_spec(table)
    root = _resolve_tables_cache_dir(cache_dir)
    return _cache.load_or_compute_tables(
        root / spec.cache_filename,
        root / spec.score_norm_cache_filename,
        tables_cache=_CACHED_TABLES,
        sn_cache=_CACHED_EXP_SCORE_NORMS,
        sn_attr="exp_score_norms",
        load_fn=lambda p: _load_tables_from_disk(p, spec=spec),
        compute_fn=lambda: _compute_so3_tables(spec=spec),
        save_fn=_save_tables_atomic,
    )


def get_pocket_so3_tables(cache_dir: Path | str | None = None) -> SO3Tables:
    """
    Load (or compute and atomically cache) the DiffDock-Pocket / RLDiff IGSO(3) tables.

    Cached separately from DiffDock-L under ``<cache_dir>/pocket_so3_tables_v1.npz``.

    :param cache_dir: Optional cache directory; defaults to ``~/.cache/diffdock-mlx/tables/``.
    :return: Precomputed Pocket :class:`SO3Tables` instance.
    """
    return get_so3_tables(cache_dir=cache_dir, table="pocket")


def _eps_to_index(
    eps: float | np.ndarray, *, spec: _SO3TableSpec = _DIFFDOCK_L_SPEC
) -> np.ndarray | int:
    """
    Map finite concentration scale(s) ``eps`` to clamped table index/indices in ``[0, n_eps - 1]``.

    :param eps: Scalar or array of finite IGSO(3) noise scales.
    :param spec: Grid specification defining ``min_eps``, ``max_eps``, and ``n_eps``.
    :return: Clamped integer index (scalar input) or ``int64`` index array.
    :raises ValueError: If ``eps`` contains ``NaN`` or ``±Inf``.
    """
    raw = np.asarray(eps, dtype=np.float64)
    if not np.isfinite(raw).all():
        raise ValueError("eps must be finite (got NaN or Inf)")
    eps_arr = np.maximum(raw, spec.min_eps)
    idx = (
        (np.log10(eps_arr) - np.log10(spec.min_eps))
        / (np.log10(spec.max_eps) - np.log10(spec.min_eps))
        * spec.n_eps
    )
    clipped = np.clip(np.around(idx), 0.0, float(spec.n_eps - 1)).astype(np.int64)
    if eps_arr.ndim == 0:
        return int(clipped.item())
    return clipped


def sample(
    eps: float,
    rng: np.random.Generator | None = None,
    *,
    cache_dir: Path | str | None = None,
    table: str = "diffdock_l",
) -> float:
    """
    Sample a rotation angle ``omega in (0, pi]`` from the marginal IGSO(3) density.

    :param eps: IGSO(3) concentration scale ``eps > 0``.
    :param rng: Optional NumPy random generator for deterministic sampling.
    :param cache_dir: Optional lookup table cache directory.
    :param table: Table variant (``"diffdock_l"`` or ``"pocket"``).
    :return: Sampled rotation angle in radians.
    :raises ValueError: If ``table`` is not supported or ``eps`` is non-finite.
    """
    spec = _resolve_table_spec(table)
    eps_idx = int(_eps_to_index(float(eps), spec=spec))
    tables = get_so3_tables(cache_dir=cache_dir, table=table)
    u = float(rng.random()) if rng is not None else float(np.random.rand())
    return float(np.interp(u, tables.cdf_vals[eps_idx], tables.omegas_array))


def pocket_so3_sample(
    eps: float,
    rng: np.random.Generator | None = None,
    *,
    cache_dir: Path | str | None = None,
) -> float:
    """
    Sample a rotation angle ``omega in (0, pi]`` from the Pocket IGSO(3) density.

    :param eps: IGSO(3) concentration scale ``eps > 0``.
    :param rng: Optional NumPy random generator for deterministic sampling.
    :param cache_dir: Optional lookup table cache directory.
    :return: Sampled rotation angle in radians.
    """
    return sample(eps, rng=rng, cache_dir=cache_dir, table="pocket")


def sample_vec(
    eps: float,
    rng: np.random.Generator | None = None,
    *,
    cache_dir: Path | str | None = None,
    table: str = "diffdock_l",
) -> np.ndarray:
    """
    Sample an axis-angle rotation vector ``(3,)`` from IGSO(3)(eps).

    :param eps: IGSO(3) concentration scale ``eps > 0``.
    :param rng: Optional NumPy random generator for deterministic sampling.
    :param cache_dir: Optional lookup table cache directory.
    :param table: Table variant (``"diffdock_l"`` or ``"pocket"``).
    :return: Axis-angle vector of shape ``(3,)`` in float64.
    :raises ValueError: If ``table`` is not supported.
    """
    vec = rng.standard_normal(3) if rng is not None else np.random.randn(3)
    norm = float(np.linalg.norm(vec))
    vec = np.array([1.0, 0.0, 0.0], dtype=np.float64) if norm < 1e-12 else vec / norm
    return (vec * sample(eps, rng=rng, cache_dir=cache_dir, table=table)).astype(np.float64)


def pocket_so3_sample_vec(
    eps: float,
    rng: np.random.Generator | None = None,
    *,
    cache_dir: Path | str | None = None,
) -> np.ndarray:
    """
    Sample an axis-angle rotation vector ``(3,)`` from the Pocket IGSO(3)(eps) table.

    :param eps: IGSO(3) concentration scale ``eps > 0``.
    :param rng: Optional NumPy random generator for deterministic sampling.
    :param cache_dir: Optional lookup table cache directory.
    :return: Axis-angle vector of shape ``(3,)`` in float64.
    """
    return sample_vec(eps, rng=rng, cache_dir=cache_dir, table="pocket")


def score_vec(
    eps: float,
    vec: np.ndarray,
    *,
    cache_dir: Path | str | None = None,
    table: str = "diffdock_l",
) -> np.ndarray:
    """
    Evaluate the IGSO(3) score vector ``grad_R log p_eps(R)`` at axis-angle ``vec``.

    :param eps: IGSO(3) concentration scale ``eps > 0``.
    :param vec: Axis-angle rotation vector of shape ``(3,)``.
    :param cache_dir: Optional lookup table cache directory.
    :param table: Table variant (``"diffdock_l"`` or ``"pocket"``).
    :return: Score vector of shape ``(3,)`` in float64.
    :raises ValueError: If ``table`` is not supported or ``eps`` is non-finite.
    """
    spec = _resolve_table_spec(table)
    eps_idx = int(_eps_to_index(float(eps), spec=spec))
    tables = get_so3_tables(cache_dir=cache_dir, table=table)
    vec_arr = np.asarray(vec, dtype=np.float64)
    om = float(np.linalg.norm(vec_arr))
    if om < 1e-12:
        return np.zeros_like(vec_arr)
    mag = float(np.interp(om, tables.omegas_array, tables.score_norms[eps_idx]))
    return mag * vec_arr / om


def pocket_so3_score_vec(
    eps: float,
    vec: np.ndarray,
    *,
    cache_dir: Path | str | None = None,
) -> np.ndarray:
    """
    Evaluate the DiffDock-Pocket IGSO(3) score vector at axis-angle ``vec``.

    :param eps: IGSO(3) concentration scale ``eps > 0``.
    :param vec: Axis-angle rotation vector of shape ``(3,)``.
    :param cache_dir: Optional lookup table cache directory.
    :return: Score vector of shape ``(3,)`` in float64.
    """
    return score_vec(eps, vec, cache_dir=cache_dir, table="pocket")


@overload
def score_norm(
    eps: mx.array,
    *,
    cache_dir: Path | str | None = None,
    table: str = "diffdock_l",
) -> mx.array: ...


@overload
def score_norm(
    eps: float | np.ndarray,
    *,
    cache_dir: Path | str | None = None,
    table: str = "diffdock_l",
) -> np.ndarray: ...


def score_norm(
    eps: float | np.ndarray | mx.array,
    *,
    cache_dir: Path | str | None = None,
    table: str = "diffdock_l",
) -> np.ndarray | mx.array:
    """
    Look up expected IGSO(3) score norm ``sqrt(E[||s||^2] / pi)`` as float32.

    Uses the lightweight ``exp_score_norms`` fast-path cache so inference never
    loads or pins the full 64–96 MB ``cdf_vals``/``score_norms`` lookup tables.

    :param eps: Scalar or array of IGSO(3) noise scales.
    :param cache_dir: Optional lookup table cache directory.
    :param table: Table variant (``"diffdock_l"`` or ``"pocket"``).
    :return: Expected score norm(s) as float32 NumPy array or ``mx.array``.
    :raises ValueError: If ``table`` is not supported or ``eps`` is non-finite.
    """
    spec = _resolve_table_spec(table)
    mx_mod = sys.modules.get("mlx.core")
    is_mlx = mx_mod is not None and isinstance(eps, mx_mod.array)
    eps_np = np.asarray(eps, dtype=np.float64)
    idx = _eps_to_index(eps_np, spec=spec)
    exp_score_norms = _get_exp_score_norms(cache_dir=cache_dir, table=table)
    raw = np.asarray(exp_score_norms[idx], dtype=np.float64)
    if not np.isfinite(raw).all():
        # Guard the 19 L=2000 Gibbs-ringing NaNs in diffdock_l (eps in [0.000995, 0.001617])
        # at lookup time, keeping _v1 disk caches bit-compatible and eps >= 0.002 untouched.
        safe_eps = np.maximum(eps_np, spec.min_eps)
        asymp = np.sqrt(3.0 / (2.0 * spec.exp_factor * np.pi)) / safe_eps
        raw = np.where(np.isfinite(raw), raw, asymp)
    out = np.asarray(raw, dtype=np.float32)
    if is_mlx and mx_mod is not None:
        return mx_mod.array(out, dtype=mx_mod.float32)
    return out


@overload
def pocket_so3_score_norm(
    eps: mx.array, *, cache_dir: Path | str | None = None
) -> mx.array: ...


@overload
def pocket_so3_score_norm(
    eps: float | np.ndarray, *, cache_dir: Path | str | None = None
) -> np.ndarray: ...


def pocket_so3_score_norm(
    eps: float | np.ndarray | mx.array,
    *,
    cache_dir: Path | str | None = None,
) -> np.ndarray | mx.array:
    """
    Look up the DiffDock-Pocket / RLDiff expected IGSO(3) score norm as float32.

    :param eps: Scalar or array of IGSO(3) noise scales.
    :param cache_dir: Optional lookup table cache directory.
    :return: Expected score norm(s) as float32 NumPy array or ``mx.array``.
    """
    return score_norm(eps, cache_dir=cache_dir, table="pocket")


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
    """
    Convert real-first quaternion(s) ``(..., 4)`` to rotation matrix(ces) ``(..., 3, 3)``.

    :param quaternions: Real-first quaternion array of shape ``(..., 4)`` with
        strictly positive finite squared norm.
    :return: Rotation matrix array of shape ``(..., 3, 3)`` in float64.
    :raises ValueError: If ``quaternions`` does not have trailing dimension 4,
        contains non-finite entries, or has zero / non-finite squared norm.
    """
    q = np.asarray(quaternions, dtype=np.float64)
    if q.ndim == 0 or q.shape[-1] != 4:
        raise ValueError(
            f"quaternions must have shape (..., 4), got {q.shape}"
        )
    if not np.isfinite(q).all():
        raise ValueError("quaternions must be finite (got NaN or Inf)")
    norm_sq = np.sum(q * q, axis=-1)
    if not np.isfinite(norm_sq).all() or np.any(norm_sq <= 0.0):
        raise ValueError(
            "quaternions must have strictly positive finite norm (got zero-norm quaternion)"
        )
    r, i, j, k = q[..., 0], q[..., 1], q[..., 2], q[..., 3]
    two_s = 2.0 / norm_sq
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
    "POCKET_L_EXPANSION",
    "POCKET_MAX_EPS",
    "POCKET_MIN_EPS",
    "POCKET_N_EPS",
    "POCKET_X_N",
    "VALID_SO3_TABLES",
    "X_N",
    "SO3Tables",
    "apply_so3_rotation",
    "axis_angle_to_matrix",
    "axis_angle_to_quaternion",
    "get_pocket_so3_tables",
    "get_so3_tables",
    "pocket_so3_sample",
    "pocket_so3_sample_vec",
    "pocket_so3_score_norm",
    "pocket_so3_score_vec",
    "quaternion_to_matrix",
    "sample",
    "sample_vec",
    "score_norm",
    "score_vec",
]
