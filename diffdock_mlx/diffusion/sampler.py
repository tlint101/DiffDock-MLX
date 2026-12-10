"""Reverse diffusion SDE/ODE sampler primitives for DiffDock-MLX.

Matches ``gcorso/DiffDock`` ``v1.1.3`` (``utils/sampling.py``) verbatim:
- Deterministic per-sample RNG seeding from ``(base_seed, complex_id, sample_idx)``.
- ``randomize_position`` using ``std_rec * initial_noise_std_proportion / 1.73`` when
  ``initial_noise_std_proportion >= 0`` (default ``1.4601642460337794``), uniform SO(3)
  rotation, and uniform torsion randomization on ``[-pi, pi)`` (skipped when
  ``num_rot_bonds == 0``).
- ``reverse_diffusion_step`` implementing both reverse SDE (``ode=False``) and
  probability-flow ODE (``ode=True``), exact Chroma low-temperature scaling equations
  (``temp_sampling_*``, ``temp_psi_*``, ``temp_sigma_data_*``), mandatory ``v1.1.3``
  ``NaN``/``Inf`` score clamping before rotation/Kabsch updates, and optional injected
  noise ``(z_tr, z_rot, z_tor)`` for exact golden-trajectory parity testing.
"""

from __future__ import annotations

import hashlib
import logging
import math
from typing import Any

import numpy as np
from scipy.spatial.transform import Rotation

from diffdock_mlx.config import InferenceConfig, ModelConfig
from diffdock_mlx.diffusion.schedules import diffusion_coefficients
from diffdock_mlx.diffusion.torus import (
    modify_conformer_coordinates,
    modify_conformer_torsion_angles,
)

logger = logging.getLogger(__name__)


def make_sample_rng(
    base_seed: int | None,
    complex_id: str,
    sample_idx: int,
) -> np.random.Generator:
    """Derive a deterministic per-sample NumPy RNG from ``(base_seed, complex_id, sample_idx)``."""
    if base_seed is None:
        return np.random.default_rng()
    digest = hashlib.sha256(f"{base_seed}:{complex_id}:{sample_idx}".encode()).digest()
    return np.random.default_rng(int.from_bytes(digest[:8], "little"))


def _resolve_rotatable_edges(
    rotatable_edges: np.ndarray | None = None,
    edge_index: np.ndarray | None = None,
    edge_mask: np.ndarray | None = None,
) -> np.ndarray | None:
    if rotatable_edges is not None:
        return np.asarray(rotatable_edges, dtype=np.int64)
    if edge_index is not None and edge_mask is not None:
        ei = np.asarray(edge_index, dtype=np.int64)
        mask = np.asarray(edge_mask, dtype=bool)
        if ei.ndim == 2 and ei.shape[0] == 2:
            return ei.T[mask]
        if ei.ndim == 2 and ei.shape[1] == 2:
            return ei[mask]
        raise ValueError(f"Expected edge_index of shape (2, E) or (E, 2), got {ei.shape}")
    return None


def randomize_position(
    lig_pos: np.ndarray,
    rec_pos: np.ndarray,
    tr_sigma_max: float = 19.0,
    initial_noise_std_proportion: float = 1.4601642460337794,
    *,
    no_torsion: bool = False,
    no_random: bool = False,
    choose_residue: bool = False,
    rotatable_edges: np.ndarray | None = None,
    edge_index: np.ndarray | None = None,
    edge_mask: np.ndarray | None = None,
    mask_rotate: np.ndarray | None = None,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """Initialize a ligand conformer pose in the origin-centered receptor frame.

    Matches ``.ref/DiffDock/utils/sampling.py:16-58`` verbatim:
    1. If flexible and ``not no_torsion``, apply uniform torsion angles in ``[-pi, pi)``.
    2. Center ligand at origin, apply uniform random SO(3) rotation, shift to
       ``center_pocket = mean(rec_pos, axis=0)``.
    3. If ``not no_random``:
       - If ``choose_residue``: Gaussian around a randomly chosen receptor ``CA`` (``std=0.01``).
       - Else if ``initial_noise_std_proportion >= 0``: Gaussian with
         ``std = sqrt(mean(sum(rec_pos**2, axis=1))) * initial_noise_std_proportion / 1.73``.
       - Else: Gaussian with ``std = -initial_noise_std_proportion * tr_sigma_max``.
    """
    gen = rng if rng is not None else np.random.default_rng()
    pos = np.array(lig_pos, dtype=np.float32, copy=True)
    rec = np.asarray(rec_pos, dtype=np.float64)
    center_pocket = np.mean(rec, axis=0)

    rot_edges = _resolve_rotatable_edges(rotatable_edges, edge_index, edge_mask)
    if (
        not no_torsion
        and rot_edges is not None
        and mask_rotate is not None
        and rot_edges.shape[0] > 0
    ):
        torsion_updates = gen.uniform(low=-np.pi, high=np.pi, size=rot_edges.shape[0])
        pos = modify_conformer_torsion_angles(
            pos,
            rotatable_edges=rot_edges,
            mask_rotate=mask_rotate,
            torsion_updates=torsion_updates,
        )

    mol_center = np.mean(pos, axis=0, keepdims=True)
    rand_rot = Rotation.random(random_state=gen).as_matrix().astype(np.float32)
    pos = (pos - mol_center) @ rand_rot.T + center_pocket.astype(np.float32)

    if not no_random:
        if choose_residue:
            idx = int(gen.integers(0, rec.shape[0]))
            tr_update = gen.normal(loc=rec[idx], scale=0.01, size=(1, 3))
        elif initial_noise_std_proportion >= 0.0:
            std_rec = float(np.sqrt(np.mean(np.sum(rec ** 2, axis=1))))
            std_tr = std_rec * float(initial_noise_std_proportion) / 1.73
            tr_update = gen.normal(loc=0.0, scale=std_tr, size=(1, 3))
        else:
            std_tr = -float(initial_noise_std_proportion) * float(tr_sigma_max)
            tr_update = gen.normal(loc=0.0, scale=std_tr, size=(1, 3))
        pos = pos + tr_update.astype(np.float32)

    return pos.astype(np.float32)


def _clamp_nonfinite(arr: np.ndarray) -> tuple[np.ndarray, bool]:
    """Clamp ``NaN``/``Inf`` values to ``±0.01 * mean(|finite|)`` (``v1.1.3`` stability fix)."""
    if arr.size == 0 or np.isfinite(arr).all():
        return arr, False
    finite_mask = np.isfinite(arr)
    eps = float(0.01 * np.mean(np.abs(arr[finite_mask]))) if np.any(finite_mask) else 0.0
    cleaned = np.nan_to_num(arr, nan=eps, posinf=eps, neginf=-eps)
    return cleaned, True


def sanitize_scores(
    tr_score: Any,
    rot_score: Any,
    tor_score: Any | None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray | None, bool]:
    """Convert scores to float64 numpy arrays and clamp any ``NaN``/``Inf`` entries."""
    tr_arr = np.asarray(tr_score, dtype=np.float64).reshape(3)
    rot_arr = np.asarray(rot_score, dtype=np.float64).reshape(3)
    tor_arr = (
        None
        if tor_score is None
        else np.asarray(tor_score, dtype=np.float64).reshape(-1)
    )

    tr_clean, tr_bad = _clamp_nonfinite(tr_arr)
    rot_clean, rot_bad = _clamp_nonfinite(rot_arr)
    if tor_arr is not None:
        tor_clean, tor_bad = _clamp_nonfinite(tor_arr)
    else:
        tor_clean, tor_bad = None, False

    had_nonfinite = tr_bad or rot_bad or tor_bad
    if had_nonfinite:
        logger.warning("Non-finite diffusion score detected; clamped NaN/Inf values safely.")
    return tr_clean, rot_clean, tor_clean, had_nonfinite


def _compute_component_update(
    score: np.ndarray,
    sigma: float,
    sigma_min: float,
    sigma_max: float,
    g: float,
    dt: float,
    *,
    ode: bool,
    no_noise: bool,
    temp_sampling: float,
    temp_psi: float,
    temp_sigma_data: float,
    rng: np.random.Generator,
    z_override: np.ndarray | None = None,
) -> np.ndarray:
    """Compute one component's reverse SDE or probability-flow ODE perturbation."""
    if ode:
        if temp_sampling != 1.0:
            sigma_data = math.exp(
                temp_sigma_data * math.log(sigma_max)
                + (1.0 - temp_sigma_data) * math.log(sigma_min)
            )
            lam = (sigma_data + sigma) / (sigma_data + sigma / temp_sampling)
            return 0.5 * (g ** 2) * dt * lam * score
        return 0.5 * (g ** 2) * dt * score

    if no_noise:
        z = np.zeros_like(score, dtype=np.float64)
    elif z_override is not None:
        z = np.asarray(z_override, dtype=np.float64).reshape(score.shape)
    else:
        z = rng.standard_normal(score.shape)

    if temp_sampling != 1.0:
        sigma_data = math.exp(
            temp_sigma_data * math.log(sigma_max)
            + (1.0 - temp_sigma_data) * math.log(sigma_min)
        )
        lam = (sigma_data + sigma) / (sigma_data + sigma / temp_sampling)
        drift = (g ** 2) * dt * (lam + temp_sampling * temp_psi / 2.0) * score
        diffusion = g * math.sqrt(dt * (1.0 + temp_psi)) * z
        return drift + diffusion

    return (g ** 2) * dt * score + g * math.sqrt(dt) * z


def compute_perturbations(
    scores: tuple[Any, Any, Any | None],
    sigmas: tuple[float, float, float],
    dt: float | tuple[float, float, float],
    cfg: InferenceConfig,
    score_cfg: ModelConfig,
    *,
    no_noise: bool = False,
    rng: np.random.Generator | None = None,
    noise: tuple[np.ndarray | None, np.ndarray | None, np.ndarray | None] | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
    """Compute sanitized ``(tr_perturb, rot_perturb, tor_perturb)`` for one reverse step."""
    tr_score, rot_score, tor_score, _ = sanitize_scores(scores[0], scores[1], scores[2])
    tr_sigma, rot_sigma, tor_sigma = float(sigmas[0]), float(sigmas[1]), float(sigmas[2])
    if isinstance(dt, tuple):
        dt_tr, dt_rot, dt_tor = float(dt[0]), float(dt[1]), float(dt[2])
    else:
        dt_tr = dt_rot = dt_tor = float(dt)

    tr_g, rot_g, tor_g = diffusion_coefficients(tr_sigma, rot_sigma, tor_sigma, score_cfg)
    gen = rng if rng is not None else np.random.default_rng()
    effective_no_noise = bool(no_noise or cfg.ode or cfg.no_random)
    z_tr_ov, z_rot_ov, z_tor_ov = noise if noise is not None else (None, None, None)

    temp_s = cfg.temp_sampling
    temp_p = cfg.temp_psi
    temp_d = cfg.temp_sigma_data

    tr_perturb = _compute_component_update(
        tr_score,
        tr_sigma,
        score_cfg.tr_sigma_min,
        score_cfg.tr_sigma_max,
        tr_g,
        dt_tr,
        ode=cfg.ode,
        no_noise=effective_no_noise,
        temp_sampling=temp_s[0],
        temp_psi=temp_p[0],
        temp_sigma_data=temp_d[0],
        rng=gen,
        z_override=z_tr_ov,
    )
    rot_perturb = _compute_component_update(
        rot_score,
        rot_sigma,
        score_cfg.rot_sigma_min,
        score_cfg.rot_sigma_max,
        rot_g,
        dt_rot,
        ode=cfg.ode,
        no_noise=effective_no_noise,
        temp_sampling=temp_s[1],
        temp_psi=temp_p[1],
        temp_sigma_data=temp_d[1],
        rng=gen,
        z_override=z_rot_ov,
    )

    if score_cfg.no_torsion or tor_score is None or tor_score.size == 0:
        tor_perturb: np.ndarray | None = None
    else:
        tor_perturb = _compute_component_update(
            tor_score,
            tor_sigma,
            score_cfg.tor_sigma_min,
            score_cfg.tor_sigma_max,
            tor_g,
            dt_tor,
            ode=cfg.ode,
            no_noise=effective_no_noise,
            temp_sampling=temp_s[2],
            temp_psi=temp_p[2],
            temp_sigma_data=temp_d[2],
            rng=gen,
            z_override=z_tor_ov,
        )

    return tr_perturb, rot_perturb, tor_perturb


def reverse_diffusion_step(
    pos: np.ndarray,
    scores: tuple[Any, Any, Any | None],
    sigmas: tuple[float, float, float],
    dt: float | tuple[float, float, float],
    cfg: InferenceConfig,
    score_cfg: ModelConfig,
    *,
    no_noise: bool = False,
    rotatable_edges: np.ndarray | None = None,
    edge_index: np.ndarray | None = None,
    edge_mask: np.ndarray | None = None,
    mask_rotate: np.ndarray | None = None,
    rng: np.random.Generator | None = None,
    noise: tuple[np.ndarray | None, np.ndarray | None, np.ndarray | None] | None = None,
) -> np.ndarray:
    """
    Execute one complete reverse SDE or ODE diffusion step on ligand pose ``(N, 3)``.

    :param pos: Current ligand heavy-atom coordinates ``(N, 3)`` in the origin-centered frame.
    :param scores: ``(tr_score, rot_score, tor_score)`` predicted by the score model.
    :param sigmas: ``(tr_sigma, rot_sigma, tor_sigma)`` for the current timestep.
    :param dt: Step size ``dt`` (or ``(dt_tr, dt_rot, dt_tor)``).
    :param cfg: ``InferenceConfig`` controlling ODE/SDE mode and low-temperature parameters.
    :param score_cfg: ``ModelConfig`` supplying sigma min/max bounds and ``no_torsion``.
    :param no_noise: If ``True``, zeroes stochastic noise (e.g., final step with
        ``no_final_step_noise=True``).
    :param rotatable_edges: Optional ``(K, 2)`` rotatable bond indices (or supply
        ``edge_index`` + ``edge_mask``).
    :param edge_index: Optional covalent ligand edge index ``(2, E)`` used with ``edge_mask``
        when ``rotatable_edges`` is not provided.
    :param edge_mask: Optional boolean rotatable-edge mask ``(E,)`` paired with ``edge_index``.
    :param mask_rotate: Optional ``(K, N)`` boolean mobile-subgraph masks.
    :param rng: Per-sample ``np.random.Generator``.
    :param noise: Optional injected ``(z_tr, z_rot, z_tor)`` standard normal arrays for
        deterministic golden-trajectory parity testing.
    :return: Updated ligand coordinates ``(N, 3)`` as ``float32`` ``np.ndarray``.
    """
    tr_perturb, rot_perturb, tor_perturb = compute_perturbations(
        scores=scores,
        sigmas=sigmas,
        dt=dt,
        cfg=cfg,
        score_cfg=score_cfg,
        no_noise=no_noise,
        rng=rng,
        noise=noise,
    )
    rot_edges = _resolve_rotatable_edges(rotatable_edges, edge_index, edge_mask)
    return modify_conformer_coordinates(
        pos=np.asarray(pos, dtype=np.float32),
        tr_update=tr_perturb,
        rot_update=rot_perturb,
        torsion_updates=tor_perturb,
        rotatable_edges=rot_edges,
        mask_rotate=mask_rotate,
    )


__all__ = [
    "compute_perturbations",
    "make_sample_rng",
    "randomize_position",
    "reverse_diffusion_step",
    "sanitize_scores",
]
