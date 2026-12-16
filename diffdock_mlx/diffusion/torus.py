"""Wrapped normal torus ``T^m`` lookup tables, Rodrigues torsion updates, and Kabsch alignment.

Matches ``gcorso/DiffDock`` ``v1.1.3`` (``utils/torus.py``, ``utils/torsion.py``,
``utils/geometry.py``) with:
- Lookup tables cached cleanly in ``~/.cache/diffdock-mlx/tables/`` via atomic writes.
- Fast 40 KB ``score_norm`` cache (``torus_score_norm_v1.npy``) so normal inference
  never allocates or loads the full 400 MB ``(5001, 5001)`` float64 density/score grid.
- Full float64 ``p_table`` and ``score_table`` (matching upstream ``.p.npy`` /
  ``.score.npy`` to ``< 1e-12``) with mandatory ``v1.1.2`` division-by-zero guard
  (``grad / (p + eps)``).
- Exact deterministic quadrature for ``score_norm_`` (eliminating upstream's unseeded
  per-import 10k-sample Monte Carlo jitter) PLUS an explicit ``override_score_norm``
  hook accepting full tables, scalars, or ``(sigmas, values)`` mappings for exact
  golden-fixture parity tests.
- Rodrigues torsion updates on ``mask_rotate`` mobile subgraphs + SVD Kabsch alignment,
  cleanly skipping rigid ligands (``num_rot_bonds == 0``).
"""

from __future__ import annotations

import sys
from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, overload

import numpy as np

if TYPE_CHECKING:
    import mlx.core as mx

from diffdock_mlx.diffusion import _cache
from diffdock_mlx.diffusion import so3 as _so3
from diffdock_mlx.diffusion.so3 import (
    apply_so3_rotation,
    axis_angle_to_matrix,
)

DEFAULT_TABLES_CACHE_DIR: Path = _cache.DEFAULT_TABLES_CACHE_DIR

X_MIN: float = 1e-5
X_N: int = 5000
SIGMA_MIN: float = 3e-3
SIGMA_MAX: float = 2.0
SIGMA_N: int = 5000
N_TERMS: int = 100

_TORUS_CACHE_FILENAME = "torus_tables_v1.npz"
_TORUS_SCORE_NORM_FILENAME = "torus_score_norm_v1.npy"


@dataclass(frozen=True)
class TorusTables:
    """
    Precomputed wrapped-normal lookup tables on ``S^1`` (float64).

    :ivar p_table: Unnormalized wrapped-normal density grid of shape
        ``(SIGMA_N + 1, X_N + 1)``, ``float64``.
    :ivar score_table: Non-negative score magnitude grid ``|d/dx log p(x, sigma)|``
        of shape ``(SIGMA_N + 1, X_N + 1)``, ``float64``.
    :ivar score_norm_table: Expected squared score ``E[score(X, sigma)^2]`` of shape
        ``(SIGMA_N + 1,)``, ``float64``.
    """

    p_table: np.ndarray  # (SIGMA_N + 1, X_N + 1) float64
    score_table: np.ndarray  # (SIGMA_N + 1, X_N + 1) float64
    score_norm_table: np.ndarray  # (SIGMA_N + 1,) float64


_CACHED_TABLES: dict[Path, TorusTables] = {}
_CACHED_SCORE_NORMS: dict[Path, np.ndarray] = {}
_SCORE_NORM_OVERRIDE: np.ndarray | float | dict[int, float] | None = None

TorusScoreNormOverride = (
    np.ndarray
    | float
    | Mapping[float, float]
    | tuple[Sequence[float], Sequence[float]]
    | None
)


def _resolve_cache_dir(cache_dir: Path | str | None = None) -> Path:
    return _cache.resolve_tables_cache_dir(
        cache_dir, module_defaults=(DEFAULT_TABLES_CACHE_DIR, _so3.DEFAULT_TABLES_CACHE_DIR)
    )


def _sigma_to_index(sigma: float | np.ndarray) -> np.ndarray | int:
    """
    Map finite noise scale(s) ``sigma`` to clamped table index/indices in ``[0, SIGMA_N]``.

    :param sigma: Scalar or array of finite wrapped-normal noise scales.
    :return: Clamped integer index (scalar input) or ``int64`` index array.
    :raises ValueError: If ``sigma`` contains ``NaN`` or ``±Inf``.
    """
    raw = np.asarray(sigma, dtype=np.float64)
    if not np.isfinite(raw).all():
        raise ValueError("sigma must be finite (got NaN or Inf)")
    sig_arr = np.maximum(raw, SIGMA_MIN * np.pi)
    log_sig = np.log(sig_arr / np.pi)
    idx = (
        (log_sig - np.log(SIGMA_MIN))
        / (np.log(SIGMA_MAX) - np.log(SIGMA_MIN))
        * SIGMA_N
    )
    clipped = np.round(np.clip(idx, 0.0, float(SIGMA_N))).astype(np.int64)
    if sig_arr.ndim == 0:
        return int(clipped.item())
    return clipped


def set_score_norm_override(values: TorusScoreNormOverride) -> None:
    """
    Inject (or clear with ``None``) an explicit ``score_norm_`` override for parity tests.

    Accepts:
    - ``None``: clear override and revert to deterministic quadrature table.
    - ``float`` / 0-D array: return this constant for any queried ``sigma``.
    - 1-D ``np.ndarray`` of length ``SIGMA_N + 1`` (``5001``): replace full lookup table.
    - ``Mapping[float, float]`` or ``(sigmas, values)`` tuple: override specific sigma
      entries (indexed via ``_sigma_to_index``) while falling back to the cached table
      elsewhere.

    :param values: Override specification (``None``, scalar float, length-``SIGMA_N + 1``
        array, ``Mapping[float, float]``, or ``(sigmas, values)`` tuple).
    :raises ValueError: If an array override does not have shape ``()`` or
        ``(SIGMA_N + 1,)``, or if ``sigmas`` and ``values`` lengths differ.
    """
    global _SCORE_NORM_OVERRIDE
    if values is None:
        _SCORE_NORM_OVERRIDE = None
        return

    if isinstance(values, Mapping):
        _SCORE_NORM_OVERRIDE = {
            int(_sigma_to_index(float(k))): float(v) for k, v in values.items()
        }
        return

    if isinstance(values, tuple) and len(values) == 2:
        sigmas, norms = values
        _SCORE_NORM_OVERRIDE = {
            int(_sigma_to_index(float(s))): float(v) for s, v in zip(sigmas, norms, strict=True)
        }
        return

    arr = np.asarray(values, dtype=np.float64)
    if arr.ndim == 0:
        _SCORE_NORM_OVERRIDE = float(arr.item())
        return
    if arr.shape == (SIGMA_N + 1,):
        _SCORE_NORM_OVERRIDE = np.ascontiguousarray(arr, dtype=np.float64)
        return
    raise ValueError(
        f"Expected None, scalar float, ({SIGMA_N + 1},) array, or (sigmas, values) "
        f"override, got shape {arr.shape}"
    )


@contextmanager
def override_score_norm(values: TorusScoreNormOverride) -> Iterator[None]:
    """
    Temporarily override ``torus.score_norm`` (e.g. from ``score_model_golden.npz``).

    :param values: Override specification accepted by :func:`set_score_norm_override`.
    :return: Context manager restoring the previous override state on exit.
    """
    global _SCORE_NORM_OVERRIDE
    prev = _SCORE_NORM_OVERRIDE
    set_score_norm_override(values)
    try:
        yield
    finally:
        _SCORE_NORM_OVERRIDE = prev


def _compute_torus_chunks(*, store_full_tables: bool) -> tuple[
    np.ndarray | None,
    np.ndarray | None,
    np.ndarray,
]:
    """Compute wrapped-normal score_norm (and optionally full float64 p/score tables)."""
    x_grid = (10.0 ** np.linspace(np.log10(X_MIN), 0.0, X_N + 1)) * np.pi
    sigma_grid = (
        10.0 ** np.linspace(np.log10(SIGMA_MIN), np.log10(SIGMA_MAX), SIGMA_N + 1)
    ) * np.pi

    p_table = (
        np.empty((SIGMA_N + 1, X_N + 1), dtype=np.float64) if store_full_tables else None
    )
    score_table = (
        np.empty((SIGMA_N + 1, X_N + 1), dtype=np.float64) if store_full_tables else None
    )
    score_norm_table = np.empty((SIGMA_N + 1,), dtype=np.float64)

    eps_f64 = float(np.finfo(np.float64).eps)
    x_quad = np.concatenate([np.array([0.0], dtype=np.float64), x_grid])

    chunk_size = 256
    for start in range(0, SIGMA_N + 1, chunk_size):
        end = min(start + chunk_size, SIGMA_N + 1)
        sig_chunk = sigma_grid[start:end, None]  # (C, 1)
        inv_sig2 = 1.0 / (sig_chunk ** 2)
        half_inv_sig2 = 0.5 * inv_sig2

        max_sig = float(sig_chunk[-1, 0])
        k_max = min(N_TERMS, int(np.ceil(10.0 * max_sig / (2.0 * np.pi))) + 2)

        p_acc = np.zeros((end - start, X_N + 1), dtype=np.float64)
        g_acc = np.zeros((end - start, X_N + 1), dtype=np.float64)
        p0_acc = np.zeros((end - start, 1), dtype=np.float64)

        for i in range(-k_max, k_max + 1):
            shift = 2.0 * np.pi * i
            shifted = x_grid[None, :] + shift
            w = np.exp(-(shifted ** 2) * half_inv_sig2)
            p_acc += w
            g_acc += (shifted * inv_sig2) * w
            p0_acc += np.exp(-(shift ** 2) * half_inv_sig2)

        # Mandatory v1.1.2 division-by-zero guard
        s_chunk = g_acc / (p_acc + eps_f64)

        if p_table is not None and score_table is not None:
            p_table[start:end] = p_acc
            score_table[start:end] = s_chunk

        # Exact deterministic quadrature for E[score(X)^2] over [0, pi]
        p_full = np.concatenate([p0_acc, p_acc], axis=1)
        s2p_full = np.concatenate(
            [np.zeros((end - start, 1), dtype=np.float64), (s_chunk ** 2) * p_acc],
            axis=1,
        )
        num = np.trapezoid(s2p_full, x_quad, axis=1)
        den = np.trapezoid(p_full, x_quad, axis=1)
        score_norm_table[start:end] = num / np.maximum(den, eps_f64)

    return p_table, score_table, score_norm_table


def _compute_torus_tables() -> TorusTables:
    """Compute full float64 wrapped-normal density, score, and Fisher score_norm tables."""
    p_table, score_table, score_norm_table = _compute_torus_chunks(store_full_tables=True)
    assert p_table is not None and score_table is not None
    return TorusTables(
        p_table=p_table,
        score_table=score_table,
        score_norm_table=score_norm_table,
    )


def _load_tables_from_disk(path: Path) -> TorusTables | None:
    loaded = _cache.load_npz_arrays(
        path,
        {
            "p_table": (SIGMA_N + 1, X_N + 1),
            "score_table": (SIGMA_N + 1, X_N + 1),
            "score_norm_table": (SIGMA_N + 1,),
        },
    )
    return TorusTables(**loaded) if loaded is not None else None


def _load_score_norm_table(cache_dir: Path | str | None = None) -> np.ndarray:
    """
    Fast-path 40 KB loader for ``score_norm_table`` (avoids 400 MB grid during inference).

    :param cache_dir: Optional lookup-table cache directory override.
    :return: Contiguous float64 ``score_norm_table`` array of shape ``(SIGMA_N + 1,)``.
    """
    root = _resolve_cache_dir(cache_dir)
    sn_path = root / _TORUS_SCORE_NORM_FILENAME
    full_path = root / _TORUS_CACHE_FILENAME
    arr = _cache.load_cached_1d_table(
        sn_path,
        full_path,
        npz_key="score_norm_table",
        expected_len=SIGMA_N + 1,
        sn_cache=_CACHED_SCORE_NORMS,
        tables_cache=_CACHED_TABLES,
        table_attr="score_norm_table",
    )
    if arr is not None:
        return arr

    _, _, arr = _compute_torus_chunks(store_full_tables=False)
    _cache.save_npy_atomic(sn_path, arr)
    _CACHED_SCORE_NORMS[sn_path] = arr
    return arr


def get_torus_tables(cache_dir: Path | str | None = None) -> TorusTables:
    """
    Load (or compute and atomically cache) full float64 wrapped-normal torus tables.

    :param cache_dir: Optional directory for cached ``.npz``/``.npy`` tables; defaults to
        ``$XDG_CACHE_HOME/diffdock-mlx/tables/`` or ``~/.cache/diffdock-mlx/tables/``.
    :return: Precomputed :class:`TorusTables` instance.
    """
    root = _resolve_cache_dir(cache_dir)
    return _cache.load_or_compute_tables(
        root / _TORUS_CACHE_FILENAME,
        root / _TORUS_SCORE_NORM_FILENAME,
        tables_cache=_CACHED_TABLES,
        sn_cache=_CACHED_SCORE_NORMS,
        sn_attr="score_norm_table",
        load_fn=_load_tables_from_disk,
        compute_fn=_compute_torus_tables,
        save_fn=lambda p, t: _cache.save_npz_atomic(
            p,
            p_table=t.p_table,
            score_table=t.score_table,
            score_norm_table=t.score_norm_table,
        ),
    )


def _x_to_index(x_wrapped: np.ndarray) -> np.ndarray:
    """
    Map finite wrapped angle(s) in ``[-pi, pi]`` to clamped table index/indices in ``[0, X_N]``.

    :param x_wrapped: Finite wrapped angle array in radians.
    :return: Clamped ``int64`` index array.
    :raises ValueError: If ``x_wrapped`` contains ``NaN`` or ``±Inf``.
    """
    raw = np.asarray(x_wrapped, dtype=np.float64)
    if not np.isfinite(raw).all():
        raise ValueError("x must be finite (got NaN or Inf)")
    abs_x = np.maximum(np.abs(raw), X_MIN * np.pi)
    log_x = np.log(abs_x / np.pi)
    idx = (log_x - np.log(X_MIN)) / (0.0 - np.log(X_MIN)) * X_N
    return np.round(np.clip(idx, 0.0, float(X_N))).astype(np.int64)


def p(
    x: float | np.ndarray,
    sigma: float | np.ndarray,
    *,
    cache_dir: Path | str | None = None,
) -> np.ndarray:
    """
    Look up unnormalized wrapped-normal density ``p(x, sigma)``.

    :param x: Finite angle(s) in radians.
    :param sigma: Finite noise scale(s).
    :param cache_dir: Optional lookup-table cache directory.
    :return: Density value(s) as float64 NumPy array.
    :raises ValueError: If ``x`` or ``sigma`` contains ``NaN`` or ``±Inf``.
    """
    raw_x = np.asarray(x, dtype=np.float64)
    if not np.isfinite(raw_x).all():
        raise ValueError("x must be finite (got NaN or Inf)")
    s_idx = _sigma_to_index(sigma)
    x_arr = (raw_x + np.pi) % (2.0 * np.pi) - np.pi
    x_idx = _x_to_index(x_arr)
    tables = get_torus_tables(cache_dir=cache_dir)
    return np.asarray(tables.p_table[s_idx, x_idx], dtype=np.float64)


def score(
    x: float | np.ndarray,
    sigma: float | np.ndarray,
    *,
    cache_dir: Path | str | None = None,
) -> np.ndarray:
    """
    Look up wrapped-normal score ``d/dx log p(x, sigma)``.

    :param x: Finite angle(s) in radians.
    :param sigma: Finite noise scale(s).
    :param cache_dir: Optional lookup-table cache directory.
    :return: Score value(s) as float64 NumPy array.
    :raises ValueError: If ``x`` or ``sigma`` contains ``NaN`` or ``±Inf``.
    """
    raw_x = np.asarray(x, dtype=np.float64)
    if not np.isfinite(raw_x).all():
        raise ValueError("x must be finite (got NaN or Inf)")
    s_idx = _sigma_to_index(sigma)
    x_arr = (raw_x + np.pi) % (2.0 * np.pi) - np.pi
    sign = np.sign(x_arr)
    x_idx = _x_to_index(x_arr)
    tables = get_torus_tables(cache_dir=cache_dir)
    return np.asarray(-sign * tables.score_table[s_idx, x_idx], dtype=np.float64)


@overload
def score_norm(sigma: mx.array, *, cache_dir: Path | str | None = None) -> mx.array: ...


@overload
def score_norm(
    sigma: float | np.ndarray, *, cache_dir: Path | str | None = None
) -> np.ndarray: ...


def score_norm(
    sigma: float | np.ndarray | mx.array,
    *,
    cache_dir: Path | str | None = None,
) -> np.ndarray | mx.array:
    """
    Look up expected squared torus score ``E[score(X, sigma)^2]``.

    Uses the lightweight 40 KB ``torus_score_norm_v1.npy`` fast-path cache (or any active
    :func:`override_score_norm` override) without loading the full density/score grid.

    :param sigma: Scalar or array of finite wrapped-normal noise scales.
    :param cache_dir: Optional lookup-table cache directory.
    :return: Expected squared score(s) as ``float64`` NumPy array or ``float32`` ``mx.array``.
    :raises ValueError: If ``sigma`` contains ``NaN`` or ``±Inf``.
    """
    mx_mod = sys.modules.get("mlx.core")
    is_mlx = mx_mod is not None and isinstance(sigma, mx_mod.array)
    sig_np = np.asarray(sigma, dtype=np.float64)
    idx = _sigma_to_index(sig_np)

    if isinstance(_SCORE_NORM_OVERRIDE, float):
        out = np.full(sig_np.shape, _SCORE_NORM_OVERRIDE, dtype=np.float64)
    elif isinstance(_SCORE_NORM_OVERRIDE, np.ndarray):
        out = np.asarray(_SCORE_NORM_OVERRIDE[idx], dtype=np.float64)
    elif isinstance(_SCORE_NORM_OVERRIDE, dict):
        base = _load_score_norm_table(cache_dir=cache_dir)
        out = np.asarray(base[idx], dtype=np.float64)
        idx_arr = np.asarray(idx, dtype=np.int64)
        if out.ndim == 0:
            idx_val = int(idx_arr.item())
            if idx_val in _SCORE_NORM_OVERRIDE:
                out = np.asarray(_SCORE_NORM_OVERRIDE[idx_val], dtype=np.float64)
        else:
            out = out.copy()
            for flat_i, idx_val in enumerate(idx_arr.ravel()):
                override_val = _SCORE_NORM_OVERRIDE.get(int(idx_val))
                if override_val is not None:
                    out.ravel()[flat_i] = override_val
    else:
        base = _load_score_norm_table(cache_dir=cache_dir)
        out = np.asarray(base[idx], dtype=np.float64)

    if is_mlx and mx_mod is not None:
        return mx_mod.array(out.astype(np.float32), dtype=mx_mod.float32)
    return out


def modify_conformer_torsion_angles(
    pos: np.ndarray,
    rotatable_edges: np.ndarray,
    mask_rotate: np.ndarray,
    torsion_updates: np.ndarray,
) -> np.ndarray:
    """
    Apply sequential Rodrigues torsion updates on mobile subgraphs ``mask_rotate``.

    Matches upstream ``gcorso/DiffDock`` ``utils/torsion.py`` verbatim (inwards convention:
    axis vector ``pos[u] - pos[v]``, rotating atoms where ``mask_rotate[idx]`` is True
    around pivot ``pos[v]``). Cleanly returns a copy of ``pos`` when ``num_rot_bonds == 0``.

    :param pos: Atom coordinates of shape ``(N, 3)``.
    :param rotatable_edges: Rotatable bond atom-index pairs of shape ``(K, 2)``.
    :param mask_rotate: Boolean mobile-subgraph masks of shape ``(K, N)``.
    :param torsion_updates: Torsion angle deltas in radians of shape ``(K,)``.
    :return: Updated coordinates of shape ``(N, 3)`` as ``float32``.
    :raises ValueError: If ``rotatable_edges``, ``mask_rotate``, or ``torsion_updates``
        shapes are incompatible, or if ``mask_rotate`` orientation is invalid.
    """
    coords = np.array(pos, dtype=np.float64, copy=True)
    edges = np.asarray(rotatable_edges, dtype=np.int64)
    updates = np.asarray(torsion_updates, dtype=np.float64).reshape(-1)

    if edges.size == 0:
        return coords.astype(np.float32)

    if edges.ndim != 2 or edges.shape[1] != 2:
        raise ValueError(f"rotatable_edges must have shape (K, 2), got {edges.shape}")
    masks = np.asarray(mask_rotate, dtype=bool)
    if masks.shape != (edges.shape[0], coords.shape[0]):
        raise ValueError(
            f"mask_rotate shape {masks.shape} incompatible with "
            f"K={edges.shape[0]} rotatable edges and N={coords.shape[0]} atoms"
        )
    if updates.shape[0] != edges.shape[0]:
        raise ValueError(
            f"torsion_updates length {updates.shape[0]} != num_rot_bonds {edges.shape[0]}"
        )

    for idx_edge in range(edges.shape[0]):
        angle = float(updates[idx_edge])
        if angle == 0.0:
            continue
        u = int(edges[idx_edge, 0])
        v = int(edges[idx_edge, 1])
        mask = masks[idx_edge]
        if mask[u] or not mask[v]:
            raise ValueError(
                f"Invalid mask_rotate orientation at rotatable edge {idx_edge} ({u}->{v}): "
                f"expected mask[u]=False and mask[v]=True"
            )
        rot_vec = coords[u] - coords[v]  # positive rotation if pointing inwards
        norm = float(np.linalg.norm(rot_vec))
        if norm < 1e-12:
            continue
        rot_mat = axis_angle_to_matrix(rot_vec * (angle / norm))
        pivot = coords[v]
        coords[mask] = (coords[mask] - pivot) @ rot_mat.T + pivot

    return coords.astype(np.float32)


def rigid_transform_Kabsch_3D(
    mobile_pos: np.ndarray,
    ref_pos: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Compute optimal proper rigid transform ``(R, t)`` aligning ``mobile_pos`` to ``ref_pos``.

    :param mobile_pos: ``(N, 3)`` mobile coordinates.
    :param ref_pos: ``(N, 3)`` reference coordinates.
    :return: ``(R, t)`` with ``R`` shape ``(3, 3)`` (``det(R) == +1``) and ``t`` shape ``(3,)``
        such that ``aligned = mobile_pos @ R.T + t`` minimizes RMSD to ``ref_pos``.
    :raises ValueError: If ``mobile_pos`` and ``ref_pos`` are not matching ``(N, 3)`` arrays.
    """
    a = np.asarray(mobile_pos, dtype=np.float64)
    b = np.asarray(ref_pos, dtype=np.float64)
    if a.ndim != 2 or a.shape[1] != 3 or b.shape != a.shape:
        raise ValueError(
            f"Kabsch alignment requires matching (N, 3) arrays, got {a.shape} and {b.shape}"
        )
    if a.shape[0] == 0:
        return np.eye(3, dtype=np.float64), np.zeros(3, dtype=np.float64)

    centroid_a = np.mean(a, axis=0)
    centroid_b = np.mean(b, axis=0)
    am = a - centroid_a
    bm = b - centroid_b
    h_mat = am.T @ bm

    if not np.isfinite(h_mat).all():
        return np.eye(3, dtype=np.float64), centroid_b - centroid_a

    u_mat, _, vt_mat = np.linalg.svd(h_mat)
    rot = vt_mat.T @ u_mat.T
    if np.linalg.det(rot) < 0.0:
        rot = (vt_mat.T * np.array([1.0, 1.0, -1.0], dtype=np.float64)) @ u_mat.T

    trans = -rot @ centroid_a + centroid_b
    return rot, trans


def align_conformer_kabsch(mobile_pos: np.ndarray, ref_pos: np.ndarray) -> np.ndarray:
    """
    Align ``mobile_pos`` onto ``ref_pos`` via proper SO(3) Kabsch alignment.

    :param mobile_pos: Mobile atom coordinates of shape ``(N, 3)``.
    :param ref_pos: Reference atom coordinates of shape ``(N, 3)``.
    :return: Kabsch-aligned coordinates of shape ``(N, 3)`` as ``float32``.
    :raises ValueError: If ``mobile_pos`` and ``ref_pos`` are not matching ``(N, 3)`` arrays.
    """
    a = np.asarray(mobile_pos, dtype=np.float64)
    rot, trans = rigid_transform_Kabsch_3D(a, ref_pos)
    return (a @ rot.T + trans).astype(np.float32)


def modify_conformer_coordinates(
    pos: np.ndarray,
    tr_update: np.ndarray,
    rot_update: np.ndarray,
    torsion_updates: np.ndarray | None = None,
    rotatable_edges: np.ndarray | None = None,
    mask_rotate: np.ndarray | None = None,
) -> np.ndarray:
    """
    Apply full ``SE(3) x T^m`` conformer update (translation, SO(3) rotation, Kabsch torsion).

    Cleanly skips torsion updates and Kabsch alignment when ``torsion_updates`` is ``None``
    or empty (rigid ligands with ``num_rot_bonds == 0``).

    :param pos: Input ligand coordinates of shape ``(N, 3)``.
    :param tr_update: Translation update vector of shape ``(3,)``.
    :param rot_update: Axis-angle SO(3) rotation update vector of shape ``(3,)`` in radians.
    :param torsion_updates: Optional torsion angle deltas of shape ``(K,)`` in radians.
    :param rotatable_edges: Optional rotatable bond atom-index pairs of shape ``(K, 2)``.
    :param mask_rotate: Optional boolean mobile-subgraph masks of shape ``(K, N)``.
    :return: Updated conformer coordinates of shape ``(N, 3)`` as ``float32``.
    :raises ValueError: If torsion arrays have incompatible shapes or invalid mask orientation.
    """
    rigid_new_pos = apply_so3_rotation(pos, rot_update, tr_vec=tr_update)

    if (
        torsion_updates is None
        or rotatable_edges is None
        or mask_rotate is None
        or np.asarray(torsion_updates).size == 0
        or np.asarray(rotatable_edges).size == 0
    ):
        return rigid_new_pos

    flexible_new_pos = modify_conformer_torsion_angles(
        rigid_new_pos,
        rotatable_edges=rotatable_edges,
        mask_rotate=mask_rotate,
        torsion_updates=torsion_updates,
    )
    return align_conformer_kabsch(flexible_new_pos, rigid_new_pos)


__all__ = [
    "TorusScoreNormOverride",
    "TorusTables",
    "align_conformer_kabsch",
    "get_torus_tables",
    "modify_conformer_coordinates",
    "modify_conformer_torsion_angles",
    "override_score_norm",
    "p",
    "rigid_transform_Kabsch_3D",
    "score",
    "score_norm",
    "set_score_norm_override",
]
