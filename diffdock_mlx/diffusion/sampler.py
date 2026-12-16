"""Reverse diffusion SDE/ODE sampler primitives for DiffDock-MLX.

Matches ``gcorso/DiffDock`` ``v1.1.3`` (``utils/sampling.py``) and
``oxpig/RLDiff`` / ``plainerman/DiffDock-Pocket`` (``src/inference_sampling.py`` and
``utils/sampling.py``) verbatim:

- Deterministic per-sample RNG seeding from ``(base_seed, complex_id, sample_idx)``.
- ``randomize_position`` supporting both:
  - **Blind mode (DiffDock-L v1.1.3):** ``std_rec * initial_noise_std_proportion / 1.73``
    when ``initial_noise_std_proportion >= 0`` (default ``1.4601642460337794``), optional
    ``choose_residue``, centering on ``mean(rec_pos)``, uniform SO(3) rotation, and uniform
    torsion randomization on ``[-pi, pi)`` (skipped when ``num_rot_bonds == 0``).
  - **Pocket mode (DiffDock-Pocket / RLDiff):** centers ligand at ``pocket_center``
    (default origin ``[0, 0, 0]`` in pocket-cropped coordinates), applies uniform torsion
    and SO(3) rotation perturbations, and adds isotropic Gaussian translation noise
    ``N(0, tr_sigma_max^2 I_3)`` (``tr_sigma_max = 5.0``) unless ``no_random`` or
    ``no_random_pocket`` is set.
- ``reverse_diffusion_step`` implementing both reverse SDE (``ode=False``) and
  probability-flow ODE (``ode=True``), exact Chroma low-temperature scaling equations
  (``temp_sampling_*``, ``temp_psi_*``, ``temp_sigma_data_*``; skipped cleanly when
  ``temp_sampling == 1.0``), configurable ``rot_g_mode`` (``"diffdock_l"``, ``"rldiff"``,
  ``"diffdock_pocket"``), mandatory ``v1.1.3`` ``NaN``/``Inf`` score clamping before
  rotation/Kabsch updates, and optional injected noise ``(z_tr, z_rot, z_tor)`` for
  exact golden-trajectory parity testing.
- ``sample_poses`` orchestrating batched reverse diffusion for both blind
  ``DiffDockScoreModel`` and pocket ``DiffDockAllAtomScoreModel`` (auto-detected via
  ``isinstance``).
"""

from __future__ import annotations

import hashlib
import logging
import math
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
from scipy.spatial.transform import Rotation

from diffdock_mlx.config import InferenceConfig, ModelConfig, load_inference_config
from diffdock_mlx.diffusion.schedules import (
    diffusion_coefficients,
    get_step_dt,
    get_t_schedule,
    t_to_sigma,
)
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
    """
    Derive a deterministic per-sample NumPy RNG from ``(base_seed, complex_id, sample_idx)``.

    :param base_seed: Base integer seed, or ``None`` for non-deterministic OS entropy.
    :param complex_id: Complex identifier mixed into the SHA-256 digest.
    :param sample_idx: Zero-based pose index within the complex.
    :return: Seeded ``np.random.Generator`` instance.
    """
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


def _parse_centered_pocket_center(
    pocket_center: np.ndarray | Sequence[float] | None,
) -> np.ndarray:
    """Validate and convert an optional 3D pocket center in the centered receptor frame."""
    if pocket_center is None:
        return np.zeros((3,), dtype=np.float64)
    arr = np.asarray(pocket_center, dtype=np.float64)
    if arr.size != 3:
        raise ValueError(
            f"pocket_center must contain exactly 3 coordinates, got shape {arr.shape}"
        )
    vec = arr.reshape(3)
    if not np.isfinite(vec).all():
        raise ValueError(f"pocket_center coordinates must be finite, got {vec.tolist()!r}")
    return vec


def randomize_position(
    lig_pos: np.ndarray,
    rec_pos: np.ndarray | None = None,
    tr_sigma_max: float = 19.0,
    initial_noise_std_proportion: float = 1.4601642460337794,
    *,
    no_torsion: bool = False,
    no_random: bool = False,
    no_random_pocket: bool = False,
    choose_residue: bool = False,
    pocket_mode: bool = False,
    pocket_center: np.ndarray | Sequence[float] | None = None,
    receptor: Any | None = None,
    rotatable_edges: np.ndarray | None = None,
    edge_index: np.ndarray | None = None,
    edge_mask: np.ndarray | None = None,
    mask_rotate: np.ndarray | None = None,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """
    Initialize a ligand conformer pose in the origin-centered receptor or pocket frame.

    Supports both upstream DiffDock prior conventions:

    - **Blind DiffDock-L (default, ``.ref/DiffDock/utils/sampling.py:16-58``):**
      1. If flexible and ``not no_torsion``, apply uniform torsion angles in ``[-pi, pi)``.
      2. Center ligand at origin, apply uniform random SO(3) rotation, shift to
         ``center_pocket = mean(rec_pos, axis=0)``.
      3. If ``not no_random``:
         - If ``choose_residue``: Gaussian around a randomly chosen receptor ``CA``
           (``std=0.01``).
         - Else if ``initial_noise_std_proportion >= 0``: Gaussian with
           ``std = sqrt(mean(sum(rec_pos**2, axis=1))) * initial_noise_std_proportion / 1.73``.
         - Else (``initial_noise_std_proportion < 0``): Gaussian with
           ``std = -initial_noise_std_proportion * tr_sigma_max``.
    - **Pocket DiffDock-Pocket / RLDiff (``pocket_mode=True``, ``pocket_center`` given,
      or ``receptor.is_pocket_cropped=True``):**
      Matches ``DiffDock-Pocket/utils/sampling.py:16-61`` and ``RLDiff`` verbatim:
      1. If flexible and ``not no_torsion``, apply uniform torsion angles in ``[-pi, pi)``.
      2. Center ligand at origin, apply uniform random SO(3) rotation, shift to
         ``pocket_center`` (default ``[0, 0, 0]`` = raw pocket center in pocket-cropped
         coordinates).
      3. If ``not no_random`` and ``not no_random_pocket``: add isotropic Gaussian
         translation noise ``N(0, std_tr^2 I_3)`` where ``std_tr = tr_sigma_max``
         (or ``-initial_noise_std_proportion * tr_sigma_max`` when a negative scale is
         supplied, which equals ``tr_sigma_max`` for the default ``-1.0``).

    :param lig_pos: Initial ligand heavy-atom coordinates of shape ``(N_lig, 3)``.
    :param rec_pos: Receptor C-alpha coordinates of shape ``(N_rec, 3)`` (required in
        blind mode unless ``receptor`` is supplied; optional in pocket mode).
    :param tr_sigma_max: Maximum translational noise scale (``19.0`` blind, ``5.0`` pocket).
    :param initial_noise_std_proportion: Receptor-radius multiplier in blind mode
        (default ``1.4601642460337794``); negative values use sigma-scaled translation
        noise ``std_tr = -initial_noise_std_proportion * tr_sigma_max`` (without
        forcing pocket mode).
    :param no_torsion: Skip random torsion perturbations when ``True``.
    :param no_random: Skip random translation perturbation when ``True``.
    :param no_random_pocket: Skip pocket translation perturbation when ``True`` (retaining
        torsion and SO(3) orientation randomization around ``pocket_center``).
    :param choose_residue: In blind mode, place ligand near a random receptor C-alpha.
    :param pocket_mode: Explicitly enable DiffDock-Pocket / RLDiff pocket prior mode.
    :param pocket_center: Optional target pocket center ``(3,)`` in the centered receptor
        frame (defaults to ``[0, 0, 0]`` in pocket mode).
    :param receptor: Optional ``ReceptorData``; auto-activates pocket mode when
        ``receptor.is_pocket_cropped`` is ``True``.
    :param rotatable_edges: Optional ``(K, 2)`` rotatable bond indices (or supply
        ``edge_index`` + ``edge_mask``).
    :param edge_index: Optional covalent ligand edge index ``(2, E)`` paired with
        ``edge_mask``.
    :param edge_mask: Optional boolean rotatable-edge mask ``(E,)``.
    :param mask_rotate: Optional ``(K, N_lig)`` boolean mobile-subgraph masks.
    :param rng: Optional per-sample ``np.random.Generator``.
    :return: Initialized ligand coordinates of shape ``(N_lig, 3)`` as ``float32``.
    :raises ValueError: If ``rec_pos`` is missing in blind mode or ``pocket_center`` is invalid.
    """
    gen = rng if rng is not None else np.random.default_rng()
    pos = np.array(lig_pos, dtype=np.float32, copy=True)

    is_pocket = bool(
        pocket_mode
        or pocket_center is not None
        or (receptor is not None and bool(getattr(receptor, "is_pocket_cropped", False)))
    )

    rec: np.ndarray | None
    if is_pocket:
        center_pocket = _parse_centered_pocket_center(pocket_center)
        rec = None
    else:
        raw_rec = rec_pos if rec_pos is not None else getattr(receptor, "ca_coords", None)
        if raw_rec is None:
            raise ValueError("rec_pos (or receptor) is required when pocket_mode is False")
        rec = np.asarray(raw_rec, dtype=np.float64)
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

    if is_pocket:
        if not no_random and not no_random_pocket:
            std_tr = (
                -float(initial_noise_std_proportion) * float(tr_sigma_max)
                if float(initial_noise_std_proportion) < 0.0
                else float(tr_sigma_max)
            )
            tr_update = gen.normal(loc=0.0, scale=std_tr, size=(1, 3))
            pos = pos + tr_update.astype(np.float32)
    elif not no_random:
        assert rec is not None
        if choose_residue:
            idx = int(gen.integers(0, rec.shape[0]))
            tr_update = gen.normal(loc=rec[idx] - center_pocket, scale=0.01, size=(1, 3))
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
    """
    Convert scores to float64 NumPy arrays and clamp any ``NaN``/``Inf`` entries.

    :param tr_score: Translation score vector of shape ``(3,)`` or ``(1, 3)``.
    :param rot_score: Rotation score vector of shape ``(3,)`` or ``(1, 3)``.
    :param tor_score: Optional torsion score vector of shape ``(K,)`` or ``None``.
    :return: Tuple ``(tr_clean, rot_clean, tor_clean, had_nonfinite)``.
    """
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
    """
    Compute one component's reverse SDE or probability-flow ODE perturbation.

    :param score: Sanitized score vector for the current component.
    :param sigma: Current noise scale ``sigma >= 0``.
    :param sigma_min: Minimum noise scale bound ``sigma_min > 0``.
    :param sigma_max: Maximum noise scale bound ``sigma_max >= sigma_min``.
    :param g: SDE diffusion coefficient ``g(t)``.
    :param dt: Non-negative reverse diffusion step size ``dt >= 0``.
    :param ode: If ``True``, use deterministic probability-flow ODE drift.
    :param no_noise: If ``True``, suppress stochastic Gaussian noise.
    :param temp_sampling: Chroma inverse-temperature scale (``> 0``).
    :param temp_psi: Chroma Langevin churn parameter (``>= -1.0``).
    :param temp_sigma_data: Log-space interpolation exponent for ``sigma_data``.
    :param rng: Per-sample ``np.random.Generator``.
    :param z_override: Optional injected standard normal array.
    :return: Component update array with the same shape as ``score``.
    :raises ValueError: If ``temp_sampling <= 0``, ``temp_psi < -1``, ``dt < 0``,
        ``sigma < 0``, sigma bounds are invalid, or any scalar parameter is non-finite.
    """
    if (
        isinstance(temp_sampling, bool)
        or not math.isfinite(temp_sampling)
        or temp_sampling <= 0.0
    ):
        raise ValueError(
            f"temp_sampling must be finite and positive, got {temp_sampling!r}"
        )
    if (
        isinstance(temp_psi, bool)
        or not math.isfinite(temp_psi)
        or temp_psi < -1.0
    ):
        raise ValueError(
            f"temp_psi must be finite and >= -1.0, got {temp_psi!r}"
        )
    if isinstance(temp_sigma_data, bool) or not math.isfinite(temp_sigma_data):
        raise ValueError(
            f"temp_sigma_data must be finite, got {temp_sigma_data!r}"
        )
    if isinstance(dt, bool) or not math.isfinite(dt) or dt < 0.0:
        raise ValueError(f"dt must be finite and non-negative, got {dt!r}")
    if isinstance(sigma, bool) or not math.isfinite(sigma) or sigma < 0.0:
        raise ValueError(f"sigma must be finite and non-negative, got {sigma!r}")
    if temp_sampling != 1.0:
        if (
            isinstance(sigma_min, bool)
            or not math.isfinite(sigma_min)
            or sigma_min <= 0.0
        ):
            raise ValueError(
                f"sigma_min must be finite and positive, got {sigma_min!r}"
            )
        if (
            isinstance(sigma_max, bool)
            or not math.isfinite(sigma_max)
            or sigma_max < sigma_min
        ):
            raise ValueError(
                f"sigma_max ({sigma_max!r}) must be finite and >= sigma_min ({sigma_min!r})"
            )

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
    rot_g_mode: str = "diffdock_l",
    rng: np.random.Generator | None = None,
    noise: tuple[np.ndarray | None, np.ndarray | None, np.ndarray | None] | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
    """
    Compute sanitized ``(tr_perturb, rot_perturb, tor_perturb)`` for one reverse step.

    :param scores: ``(tr_score, rot_score, tor_score)`` predicted by the score model.
    :param sigmas: ``(tr_sigma, rot_sigma, tor_sigma)`` for the current timestep.
    :param dt: Step size ``dt`` (or ``(dt_tr, dt_rot, dt_tor)``).
    :param cfg: ``InferenceConfig`` controlling ODE/SDE mode and low-temperature parameters.
    :param score_cfg: ``ModelConfig`` supplying sigma min/max bounds and ``no_torsion``.
    :param no_noise: If ``True``, zeroes stochastic noise.
    :param rot_g_mode: Rotational SDE diffusion coefficient convention (``"diffdock_l"``,
        ``"rldiff"``, or ``"diffdock_pocket"``).
    :param rng: Optional per-sample ``np.random.Generator``.
    :param noise: Optional injected ``(z_tr, z_rot, z_tor)`` standard normal arrays.
    :return: Tuple ``(tr_perturb, rot_perturb, tor_perturb)``.
    :raises ValueError: If ``rot_g_mode``, temperature parameters, ``dt``, or sigma bounds
        are invalid.
    """
    tr_score, rot_score, tor_score, _ = sanitize_scores(scores[0], scores[1], scores[2])
    tr_sigma, rot_sigma, tor_sigma = float(sigmas[0]), float(sigmas[1]), float(sigmas[2])
    if isinstance(dt, tuple):
        dt_tr, dt_rot, dt_tor = float(dt[0]), float(dt[1]), float(dt[2])
    else:
        dt_tr = dt_rot = dt_tor = float(dt)

    tr_g, rot_g, tor_g = diffusion_coefficients(
        tr_sigma,
        rot_sigma,
        tor_sigma,
        score_cfg,
        rot_g_mode=rot_g_mode,
    )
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
    rot_g_mode: str = "diffdock_l",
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
    :param rot_g_mode: Rotational SDE diffusion coefficient convention (``"diffdock_l"``,
        ``"rldiff"``, or ``"diffdock_pocket"``).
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
        rot_g_mode=rot_g_mode,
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


def _is_scalar_number(value: Any) -> bool:
    if isinstance(value, bool):
        return False
    if isinstance(value, (int, float, np.integer, np.floating)):
        return True
    return isinstance(value, np.ndarray) and value.ndim == 0


def _extract_step_scalar(
    spec: Any,
    *,
    step_idx: int,
    actual_steps: int,
    label: str,
) -> float | None:
    if spec is None:
        return None
    if _is_scalar_number(spec):
        return float(np.asarray(spec).item())
    if isinstance(spec, (Sequence, np.ndarray)) and not isinstance(spec, (str, bytes)):
        arr = np.asarray(spec, dtype=np.float64).reshape(-1)
        if arr.shape[0] != actual_steps:
            raise ValueError(
                f"{label} override length ({arr.shape[0]}) != actual_steps ({actual_steps})"
            )
        return float(arr[step_idx])
    raise TypeError(f"Unsupported {label} override type: {spec.__class__.__name__}")


def _parse_single_step_score_norm_override(
    value: Any,
) -> tuple[float | None, float | None]:
    if value is None:
        return None, None
    if _is_scalar_number(value):
        return float(np.asarray(value).item()), None
    if isinstance(value, Mapping):
        valid_so3_keys = ("so3", "so3_score_norm", "rot")
        valid_tor_keys = ("torus", "torus_score_norm", "tor")
        unknown = set(value.keys()) - set(valid_so3_keys) - set(valid_tor_keys)
        if unknown:
            raise ValueError(f"Unknown keys in override_score_norm: {sorted(unknown)!r}")
        so3_ov: float | None = None
        for k in valid_so3_keys:
            if value.get(k) is not None:
                so3_ov = float(np.asarray(value[k]).item())
                break
        tor_ov: float | None = None
        for k in valid_tor_keys:
            if value.get(k) is not None:
                tor_ov = float(np.asarray(value[k]).item())
                break
        return so3_ov, tor_ov
    if isinstance(value, (Sequence, np.ndarray)) and not isinstance(value, (str, bytes)):
        seq = list(value)
        if len(seq) != 2:
            raise ValueError(
                "Single-step sequence override_score_norm must have length 2: "
                "(so3_score_norm, torus_score_norm)"
            )
        return (
            None if seq[0] is None else float(np.asarray(seq[0]).item()),
            None if seq[1] is None else float(np.asarray(seq[1]).item()),
        )
    raise TypeError(f"Unsupported override_score_norm type: {value.__class__.__name__}")


def _resolve_step_score_norm_override(
    override_score_norm: Any | None,
    *,
    step_idx: int,
    actual_steps: int,
    rot_sigma: float,
    tor_sigma: float,
) -> tuple[float | None, float | None]:
    """Resolve optional per-step or constant ``(so3_score_norm, torus_score_norm)`` overrides."""
    if override_score_norm is None:
        return None, None
    if callable(override_score_norm):
        return _parse_single_step_score_norm_override(
            override_score_norm(step_idx, rot_sigma, tor_sigma)
        )
    if _is_scalar_number(override_score_norm):
        return float(np.asarray(override_score_norm).item()), None
    if isinstance(override_score_norm, Mapping):
        valid_so3_keys = ("so3", "so3_score_norm", "so3_score_norms", "rot")
        valid_tor_keys = ("torus", "torus_score_norm", "torus_score_norms", "tor")
        unknown = set(override_score_norm.keys()) - set(valid_so3_keys) - set(valid_tor_keys)
        if unknown:
            raise ValueError(f"Unknown keys in override_score_norm: {sorted(unknown)!r}")
        so3_spec = None
        for k in valid_so3_keys:
            if override_score_norm.get(k) is not None:
                so3_spec = override_score_norm[k]
                break
        tor_spec = None
        for k in valid_tor_keys:
            if override_score_norm.get(k) is not None:
                tor_spec = override_score_norm[k]
                break
        return (
            _extract_step_scalar(
                so3_spec, step_idx=step_idx, actual_steps=actual_steps, label="so3_score_norm"
            ),
            _extract_step_scalar(
                tor_spec,
                step_idx=step_idx,
                actual_steps=actual_steps,
                label="torus_score_norm",
            ),
        )
    if isinstance(override_score_norm, (Sequence, np.ndarray)) and not isinstance(
        override_score_norm, (str, bytes)
    ):
        seq = list(override_score_norm)
        if len(seq) == 2:
            a, b = seq[0], seq[1]
            # Constant pair of scalars/None: (so3_val, torus_val)
            if (a is None or _is_scalar_number(a)) and (b is None or _is_scalar_number(b)):
                return (
                    None if a is None else float(np.asarray(a).item()),
                    None if b is None else float(np.asarray(b).item()),
                )
            # Pair of per-step arrays/sequences: (so3_norms[T], torus_norms[T])
            is_per_step_entry_list = (
                actual_steps == 2
                and isinstance(override_score_norm, list)
                and (isinstance(a, (Mapping, tuple)) or isinstance(b, (Mapping, tuple)))
            )
            if not is_per_step_entry_list:
                return (
                    _extract_step_scalar(
                        a,
                        step_idx=step_idx,
                        actual_steps=actual_steps,
                        label="so3_score_norm",
                    ),
                    _extract_step_scalar(
                        b,
                        step_idx=step_idx,
                        actual_steps=actual_steps,
                        label="torus_score_norm",
                    ),
                )
        if len(seq) == actual_steps:
            return _parse_single_step_score_norm_override(seq[step_idx])
        raise ValueError(
            f"Sequence override_score_norm must have length 2 or actual_steps ({actual_steps}), "
            f"got {len(seq)}"
        )
    raise TypeError(
        f"Unsupported override_score_norm type: {override_score_norm.__class__.__name__}"
    )


def _slice_pose_noise(
    step_noise_cur: tuple[np.ndarray | None, np.ndarray | None, np.ndarray | None] | None,
    *,
    idx: int,
    n_samples: int,
    k_rot: int,
) -> tuple[np.ndarray | None, np.ndarray | None, np.ndarray | None] | None:
    """Slice per-step injected Gaussian noise ``(z_tr, z_rot, z_tor)`` for pose ``idx``."""
    if step_noise_cur is None:
        return None
    z_tr_raw, z_rot_raw, z_tor_raw = step_noise_cur

    def _slice_vec3(raw: np.ndarray | None, label: str) -> np.ndarray | None:
        if raw is None:
            return None
        arr = np.asarray(raw, dtype=np.float64)
        if arr.ndim == 1 and arr.shape == (3,):
            if n_samples != 1:
                raise ValueError(
                    f"{label} noise has shape (3,) for single pose, but n_samples={n_samples}"
                )
            return arr
        if arr.ndim == 2 and arr.shape == (n_samples, 3):
            return arr[idx]
        raise ValueError(
            f"Expected {label} noise shape ({n_samples}, 3) or (3,), got {arr.shape}"
        )

    z_tr_j = _slice_vec3(z_tr_raw, "tr_z")
    z_rot_j = _slice_vec3(z_rot_raw, "rot_z")

    if z_tor_raw is None or k_rot == 0:
        z_tor_j: np.ndarray | None = None
    else:
        tor_arr = np.asarray(z_tor_raw, dtype=np.float64)
        if tor_arr.ndim == 2 and tor_arr.shape == (n_samples, k_rot):
            z_tor_j = tor_arr[idx]
        elif tor_arr.ndim == 1 and tor_arr.shape == (n_samples * k_rot,):
            z_tor_j = tor_arr[idx * k_rot : (idx + 1) * k_rot]
        elif n_samples == 1 and tor_arr.size == k_rot:
            z_tor_j = tor_arr.reshape(k_rot)
        else:
            raise ValueError(
                f"Expected tor_z noise shape ({n_samples}, {k_rot}) or ({n_samples * k_rot},), "
                f"got {tor_arr.shape}"
            )
    return (z_tr_j, z_rot_j, z_tor_j)


def sample_poses(
    score_model: Any,
    score_cfg: ModelConfig,
    ligand: Any,
    receptor: Any,
    rec_graph: Any,
    *,
    full_rec_x: np.ndarray | None = None,
    esm_embeddings: np.ndarray | None = None,
    cfg: InferenceConfig | None = None,
    complex_id: str = "complex",
    seed: int | None = None,
    rec_emb_cache: Any | None = None,
    pocket_center: np.ndarray | Sequence[float] | None = None,
    initial_poses: Sequence[np.ndarray] | None = None,
    sample_rngs: Sequence[np.random.Generator] | None = None,
    rot_g_mode: str | None = None,
    override_score_norm: Any | None = None,
    step_noise: Sequence[
        tuple[np.ndarray | None, np.ndarray | None, np.ndarray | None]
    ]
    | None = None,
    bucket_pad: bool = True,
    use_compiled: bool = True,
    return_trajectory: bool = False,
) -> list[np.ndarray] | tuple[list[np.ndarray], list[list[np.ndarray]]]:
    """
    Run batched reverse diffusion sampling for blind or pocket-targeted docking.

    Automatically dispatches between:
    - **Pocket all-atom score model** (:class:`~diffdock_mlx.nn.pocket_score_model.DiffDockAllAtomScoreModel`):
      builds dynamic step graphs via
      :func:`~diffdock_mlx.featurization.graph.build_all_atom_score_graph`, prepares
      batched inputs via
      :func:`~diffdock_mlx.nn.pocket_score_model.prepare_all_atom_score_inputs_batch`
      with Pocket IGSO(3) score norms (``so3.score_norm(..., table="pocket")``), uses
      ``rot_g_mode="rldiff"`` by default, and initializes from the pocket prior around
      ``pocket_center`` (default origin ``[0, 0, 0]``).
    - **Blind coarse-grained score model** (:class:`~diffdock_mlx.nn.score_model.DiffDockScoreModel`):
      preserves the exact blind DiffDock-L v1.1.3 sampling path (``build_score_graph``,
      optional ``rec_emb_cache``, DiffDock-L IGSO(3) table, and blind prior).

    :param score_model: Loaded ``DiffDockScoreModel`` or ``DiffDockAllAtomScoreModel``
        (may be ``None`` when ``cfg.no_model`` is ``True``).
    :param score_cfg: Score :class:`~diffdock_mlx.config.ModelConfig` supplying graph
        cutoffs, sigma bounds, and ``no_torsion``.
    :param ligand: Featurized :class:`~diffdock_mlx.featurization.ligand.LigandData`.
    :param receptor: Parsed (or pocket-cropped)
        :class:`~diffdock_mlx.featurization.protein.ReceptorData`.
    :param rec_graph: Static :class:`~diffdock_mlx.featurization.graph.ReceptorGraph`.
    :param full_rec_x: Optional pre-concatenated ``[residue_features, esm_embeddings]``
        float32 array of shape ``(N_rec, 1 + D_esm)``.
    :param esm_embeddings: Optional receptor ESM-2 embeddings ``(N_rec, D_esm)`` used when
        ``full_rec_x`` is not supplied.
    :param cfg: Optional :class:`~diffdock_mlx.config.InferenceConfig`. Defaults to
        bundled blind or pocket defaults matching ``score_model``.
    :param complex_id: Identifier used for deterministic per-sample RNG seeding.
    :param seed: Optional base integer seed (overrides ``cfg.seed`` when provided).
    :param rec_emb_cache: Optional precomputed ``ReceptorEmbeddingCache`` for blind
        ``DiffDockScoreModel``.
    :param pocket_center: Optional pocket center ``(3,)`` in the centered receptor frame
        for initial prior sampling (defaults to ``[0, 0, 0]`` in pocket mode).
    :param initial_poses: Optional pre-initialized list of ``(N_lig, 3)`` ligand poses;
        skips ``randomize_position`` when supplied (useful for deterministic replay).
    :param sample_rngs: Optional sequence of per-sample ``np.random.Generator`` instances.
    :param rot_g_mode: Optional rotational diffusion coefficient override (``"diffdock_l"``,
        ``"rldiff"``, or ``"diffdock_pocket"``). Defaults to ``"rldiff"`` in pocket mode
        and ``"diffdock_l"`` in blind mode.
    :param override_score_norm: Optional score-norm override for deterministic golden
        replay (scalar, ``(so3, torus)`` pair of scalars or length-``actual_steps`` arrays,
        mapping with ``so3``/``torus`` keys, per-step sequence, or callable).
    :param step_noise: Optional length-``actual_steps`` sequence of
        ``(z_tr, z_rot, z_tor)`` standard normal arrays injected per step for
        deterministic golden-trajectory parity testing.
    :param bucket_pad: Pad graph edge arrays to fixed buckets for ``mx.compile``
        (default ``True``).
    :param use_compiled: Invoke ``score_model.compiled_forward`` when available
        (default ``True``).
    :param return_trajectory: If ``True``, return ``(final_poses, trajectory)`` where
        ``trajectory`` has length ``actual_steps + 1`` (initial pose plus each step).
    :return: Final list of ``N`` ligand coordinate arrays ``(N_lig, 3)`` in ``float32``
        (centered frame), or ``(final_poses, trajectory)`` when ``return_trajectory=True``.
    :raises ValueError: If ``sample_rngs``, ``step_noise``, or ``override_score_norm``
        dimensions do not match the batch or step count.
    """
    import mlx.core as mx

    from diffdock_mlx.diffusion import so3, torus
    from diffdock_mlx.featurization.graph import (
        build_all_atom_score_graph,
        build_score_graph,
    )
    from diffdock_mlx.nn.pocket_score_model import (
        DiffDockAllAtomScoreModel,
        prepare_all_atom_score_inputs_batch,
    )
    from diffdock_mlx.nn.score_model import (
        prepare_score_inputs_batch,
        prepare_score_inputs_from_graph,
    )

    is_pocket_model = isinstance(score_model, DiffDockAllAtomScoreModel)
    eff_cfg = (
        cfg
        if cfg is not None
        else load_inference_config(
            cli_overrides={"type": "pocket" if is_pocket_model else "blind"}
        )
    )
    is_pocket_mode = bool(
        is_pocket_model
        or eff_cfg.type == "pocket"
        or bool(getattr(receptor, "is_pocket_cropped", False))
    )
    eff_rot_g_mode = (
        rot_g_mode
        if rot_g_mode is not None
        else ("rldiff" if is_pocket_mode else "diffdock_l")
    )
    so3_table = "pocket" if is_pocket_model else "diffdock_l"
    eff_seed = seed if seed is not None else eff_cfg.seed

    resolved_full_rec_x = full_rec_x
    if resolved_full_rec_x is None and esm_embeddings is not None:
        resolved_full_rec_x = np.concatenate(
            [
                np.asarray(receptor.residue_features, dtype=np.float32),
                np.asarray(esm_embeddings, dtype=np.float32),
            ],
            axis=1,
        )

    if initial_poses is not None:
        poses: list[np.ndarray] = [
            np.array(p, dtype=np.float32, copy=True) for p in initial_poses
        ]
        n_samples = len(poses)
        if sample_rngs is not None:
            if len(sample_rngs) != n_samples:
                raise ValueError(
                    f"sample_rngs length ({len(sample_rngs)}) != initial_poses length ({n_samples})"
                )
            rngs = list(sample_rngs)
        else:
            rngs = [make_sample_rng(eff_seed, complex_id, i) for i in range(n_samples)]
    else:
        n_samples = int(eff_cfg.poses)
        if sample_rngs is not None:
            if len(sample_rngs) != n_samples:
                raise ValueError(
                    f"sample_rngs length ({len(sample_rngs)}) != poses ({n_samples})"
                )
            rngs = list(sample_rngs)
        else:
            rngs = [make_sample_rng(eff_seed, complex_id, i) for i in range(n_samples)]
        poses = [
            randomize_position(
                ligand.pos,
                receptor.ca_coords,
                tr_sigma_max=score_cfg.tr_sigma_max,
                initial_noise_std_proportion=eff_cfg.initial_noise_std_proportion,
                no_torsion=score_cfg.no_torsion,
                no_random=eff_cfg.no_random,
                no_random_pocket=eff_cfg.no_random_pocket,
                choose_residue=eff_cfg.choose_residue,
                pocket_mode=is_pocket_mode,
                pocket_center=pocket_center,
                receptor=receptor,
                edge_index=ligand.edge_index,
                edge_mask=ligand.edge_mask,
                mask_rotate=ligand.mask_rotate,
                rng=rngs[i],
            )
            for i in range(n_samples)
        ]

    if n_samples == 0:
        return ([], [[]]) if return_trajectory else []

    eff_batch = max(1, min(int(eff_cfg.batch_size), n_samples))
    k_rot = int(ligand.num_rot_bonds)
    t_schedule = get_t_schedule(
        sigma_schedule=eff_cfg.sigma_schedule,
        inference_steps=eff_cfg.inference_steps,
        inf_sched_alpha=eff_cfg.inf_sched_alpha,
        inf_sched_beta=eff_cfg.inf_sched_beta,
    )
    actual_steps = eff_cfg.effective_steps
    if actual_steps <= 0 or actual_steps > len(t_schedule):
        raise ValueError(
            f"actual_steps ({actual_steps}) must be in [1, len(t_schedule)={len(t_schedule)}]"
        )
    if step_noise is not None and len(step_noise) != actual_steps:
        raise ValueError(
            f"step_noise length ({len(step_noise)}) != actual_steps ({actual_steps})"
        )

    lig_max_radius = float(
        getattr(score_cfg, "lig_max_radius", getattr(score_cfg, "max_radius", 5.0))
    )
    trajectory: list[list[np.ndarray]] | None = (
        [[p.copy() for p in poses]] if return_trajectory else None
    )

    for step_idx in range(actual_steps):
        t_cur = float(t_schedule[step_idx])
        dt = get_step_dt(t_schedule, step_idx, actual_steps)
        tr_sigma, rot_sigma, tor_sigma = t_to_sigma(t_cur, score_cfg)
        tr_sig_f, rot_sig_f, tor_sig_f = (
            float(tr_sigma),
            float(rot_sigma),
            float(tor_sigma),
        )

        is_final = step_idx == actual_steps - 1
        no_noise = bool(
            eff_cfg.ode
            or eff_cfg.no_random
            or (eff_cfg.no_final_step_noise and is_final)
        )

        if not eff_cfg.no_model:
            ov_so3, ov_tor = _resolve_step_score_norm_override(
                override_score_norm,
                step_idx=step_idx,
                actual_steps=actual_steps,
                rot_sigma=rot_sig_f,
                tor_sigma=tor_sig_f,
            )
            so3_sn = (
                float(ov_so3)
                if ov_so3 is not None
                else float(
                    np.asarray(so3.score_norm(rot_sig_f, table=so3_table)).reshape(-1)[0]
                )
            )
            torus_sn = (
                float(ov_tor)
                if ov_tor is not None
                else float(np.asarray(torus.score_norm(tor_sig_f)).reshape(-1)[0])
            )
        else:
            so3_sn = 1.0
            torus_sn = 1.0

        step_noise_cur = step_noise[step_idx] if step_noise is not None else None

        for start in range(0, n_samples, eff_batch):
            chunk = range(start, min(start + eff_batch, n_samples))
            if eff_cfg.no_model:
                tr_np = np.zeros((len(chunk), 3), dtype=np.float32)
                rot_np = np.zeros((len(chunk), 3), dtype=np.float32)
                tor_np = np.zeros((len(chunk) * k_rot,), dtype=np.float32)
            elif is_pocket_model:
                step_graphs = [
                    build_all_atom_score_graph(
                        ligand=ligand,
                        receptor=receptor,
                        receptor_graph=rec_graph,
                        lig_pos=poses[idx],
                        tr_sigma=tr_sig_f,
                        lig_max_radius=lig_max_radius,
                        dynamic_max_cross=score_cfg.dynamic_max_cross,
                        cross_max_distance=score_cfg.cross_max_distance,
                        cross_cutoff_weight=score_cfg.cross_cutoff_weight,
                        cross_cutoff_bias=score_cfg.cross_cutoff_bias,
                        crop_beyond_cutoff=score_cfg.crop_beyond,
                    )
                    for idx in chunk
                ]
                step_inputs = prepare_all_atom_score_inputs_batch(
                    step_graphs=step_graphs,
                    ligand=ligand,
                    esm_embeddings=None,
                    t_tr=t_cur,
                    t_rot=t_cur,
                    t_tor=t_cur,
                    tr_sigma=tr_sig_f,
                    rot_sigma=rot_sig_f,
                    tor_sigma=tor_sig_f,
                    so3_score_norm=so3_sn,
                    torus_score_norm=torus_sn,
                    full_rec_x=resolved_full_rec_x,
                    bucket_pad=bucket_pad,
                )
                if use_compiled and hasattr(score_model, "compiled_forward"):
                    tr_scores, rot_scores, tor_scores = score_model.compiled_forward(
                        step_inputs
                    )
                else:
                    tr_scores, rot_scores, tor_scores = score_model(step_inputs)
                mx.eval(tr_scores, rot_scores, tor_scores)
                tr_np = np.asarray(tr_scores)
                rot_np = np.asarray(rot_scores)
                tor_np = np.asarray(tor_scores)
            else:
                step_graphs_blind = [
                    build_score_graph(
                        ligand=ligand,
                        receptor=receptor,
                        receptor_graph=rec_graph,
                        lig_pos=poses[idx],
                        tr_sigma=tr_sig_f,
                        lig_max_radius=lig_max_radius,
                        dynamic_max_cross=score_cfg.dynamic_max_cross,
                        cross_max_distance=score_cfg.cross_max_distance,
                        cross_cutoff_weight=score_cfg.cross_cutoff_weight,
                        cross_cutoff_bias=score_cfg.cross_cutoff_bias,
                        crop_beyond_cutoff=score_cfg.crop_beyond,
                    )
                    for idx in chunk
                ]
                if len(step_graphs_blind) == 1:
                    step_inputs_blind = prepare_score_inputs_from_graph(
                        step_graph=step_graphs_blind[0],
                        ligand=ligand,
                        esm_embeddings=None,
                        t_tr=t_cur,
                        t_rot=t_cur,
                        t_tor=t_cur,
                        tr_sigma=tr_sig_f,
                        rot_sigma=rot_sig_f,
                        tor_sigma=tor_sig_f,
                        so3_score_norm=so3_sn,
                        torus_score_norm=torus_sn,
                        rec_cache=rec_emb_cache,
                        full_rec_x=resolved_full_rec_x,
                        bucket_pad=bucket_pad,
                    )
                else:
                    step_inputs_blind = prepare_score_inputs_batch(
                        step_graphs=step_graphs_blind,
                        ligand=ligand,
                        esm_embeddings=None,
                        t_tr=t_cur,
                        t_rot=t_cur,
                        t_tor=t_cur,
                        tr_sigma=tr_sig_f,
                        rot_sigma=rot_sig_f,
                        tor_sigma=tor_sig_f,
                        so3_score_norm=so3_sn,
                        torus_score_norm=torus_sn,
                        rec_cache=rec_emb_cache,
                        full_rec_x=resolved_full_rec_x,
                        bucket_pad=bucket_pad,
                    )
                if use_compiled and hasattr(score_model, "compiled_forward"):
                    tr_scores, rot_scores, tor_scores = score_model.compiled_forward(
                        step_inputs_blind
                    )
                else:
                    tr_scores, rot_scores, tor_scores = score_model(step_inputs_blind)
                mx.eval(tr_scores, rot_scores, tor_scores)
                tr_np = np.asarray(tr_scores)
                rot_np = np.asarray(rot_scores)
                tor_np = np.asarray(tor_scores)

            for j, idx in enumerate(chunk):
                tor_j = (
                    tor_np[j * k_rot : (j + 1) * k_rot]
                    if (k_rot > 0 and tor_np.size > 0)
                    else tor_np[:0]
                )
                noise_j = _slice_pose_noise(
                    step_noise_cur, idx=idx, n_samples=n_samples, k_rot=k_rot
                )
                poses[idx] = reverse_diffusion_step(
                    pos=poses[idx],
                    scores=(tr_np[j], rot_np[j], tor_j),
                    sigmas=(tr_sig_f, rot_sig_f, tor_sig_f),
                    dt=dt,
                    cfg=eff_cfg,
                    score_cfg=score_cfg,
                    no_noise=no_noise,
                    rot_g_mode=eff_rot_g_mode,
                    edge_index=ligand.edge_index,
                    edge_mask=ligand.edge_mask,
                    mask_rotate=ligand.mask_rotate,
                    rng=rngs[idx],
                    noise=noise_j,
                )

        if trajectory is not None:
            trajectory.append([p.copy() for p in poses])

    if trajectory is not None:
        return poses, trajectory
    return poses


__all__ = [
    "compute_perturbations",
    "make_sample_rng",
    "randomize_position",
    "reverse_diffusion_step",
    "sample_poses",
    "sanitize_scores",
]
