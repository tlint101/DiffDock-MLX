"""Diffusion time schedules, sigma mappings, and SDE diffusion coefficients.

Matches ``gcorso/DiffDock`` ``v1.1.3`` (``utils/diffusion_utils.py`` and
``utils/sampling.py``) and ``oxpig/RLDiff`` (``src/inference_sampling.py``) verbatim:
- ``get_t_schedule('expbeta', inference_steps=20, ...)`` returns length ``inference_steps``
  (``[1.0, 0.95, ..., 0.05]``).
- Step size ``dt`` at index ``t_idx`` out of ``actual_steps`` is
  ``schedule[t_idx] - schedule[t_idx + 1]`` for ``t_idx < actual_steps - 1`` and
  ``schedule[t_idx]`` on the final step (matching ``sampling.py:98-100``, so at
  ``actual_steps=19, inference_steps=20``, step 18 jumps ``0.10 -> 0.0``).
- Diffusion coefficients default to ``sigma * sqrt(2 * ln(sigma_max / sigma_min))``
  for translation, rotation, and torsion (``rot_g_mode="diffdock_l"`` and
  ``rot_g_mode="rldiff"``), with optional ``rot_g_mode="diffdock_pocket"`` for
  vanilla non-RL ``DiffDock-Pocket`` (``2 * sigma * sqrt(ln(sigma_max / sigma_min))``).
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from typing import Any

import numpy as np
from scipy.stats import beta

VALID_ROT_G_MODES: tuple[str, ...] = ("diffdock_l", "rldiff", "diffdock_pocket")


def t_to_sigma_individual(
    t: float | np.ndarray,
    schedule_type: str,
    sigma_min: float,
    sigma_max: float,
) -> float | np.ndarray:
    """
    Map diffusion time ``t in [0, 1]`` to noise scale ``sigma(t)``.

    :param t: Diffusion time(s) in ``[0, 1]``.
    :param schedule_type: Schedule family (``"exponential"`` or ``"expbeta"``).
    :param sigma_min: Minimum noise scale at ``t = 0``.
    :param sigma_max: Maximum noise scale at ``t = 1``.
    :return: Noise scale(s) ``sigma(t)`` matching the scalar/array shape of ``t``.
    :raises ValueError: If ``schedule_type`` is not supported.
    """
    if schedule_type in ("exponential", "expbeta"):
        return (sigma_min ** (1.0 - t)) * (sigma_max ** t)
    raise ValueError(f"Unsupported schedule_type: {schedule_type!r}")


def _get_param(obj: Any, key: str) -> float:
    if isinstance(obj, Mapping):
        return float(obj[key])
    return float(getattr(obj, key))


def _is_config_like(obj: Any) -> bool:
    if isinstance(obj, Mapping):
        return "tr_sigma_min" in obj
    return hasattr(obj, "tr_sigma_min")


def t_to_sigma(
    t_tr: float | np.ndarray,
    t_rot: float | np.ndarray | Any = None,
    t_tor: float | np.ndarray | None = None,
    args: Any = None,
) -> tuple[float | np.ndarray, float | np.ndarray, float | np.ndarray]:
    """
    Compute ``(tr_sigma, rot_sigma, tor_sigma)`` from diffusion timesteps.

    Supports both:
    - Upstream 4-arg form: ``t_to_sigma(t_tr, t_rot, t_tor, model_cfg)``
    - Shared-timestep 2-arg form: ``t_to_sigma(t_cur, model_cfg)``

    :param t_tr: Translation diffusion time in ``[0, 1]`` (or shared time in 2-arg form).
    :param t_rot: Rotation diffusion time in ``[0, 1]``, or ``ModelConfig``/mapping in
        2-arg form.
    :param t_tor: Torsion diffusion time in ``[0, 1]`` (defaults to ``t_tr`` in 2-arg form).
    :param args: :class:`~diffdock_mlx.config.ModelConfig` or mapping supplying
        ``{tr,rot,tor}_sigma_{min,max}`` bounds.
    :return: Tuple ``(tr_sigma, rot_sigma, tor_sigma)`` of noise scales.
    :raises ValueError: If no config/mapping object with sigma bounds is supplied.
    """
    if args is None and t_tor is None and t_rot is not None and _is_config_like(t_rot):
        args = t_rot
        t_rot = t_tr
        t_tor = t_tr
    elif args is not None and t_rot is None and t_tor is None:
        t_rot = t_tr
        t_tor = t_tr

    if args is None:
        raise ValueError("t_to_sigma requires a ModelConfig/args object with sigma bounds")

    tr_min, tr_max = _get_param(args, "tr_sigma_min"), _get_param(args, "tr_sigma_max")
    rot_min, rot_max = _get_param(args, "rot_sigma_min"), _get_param(args, "rot_sigma_max")
    tor_min, tor_max = _get_param(args, "tor_sigma_min"), _get_param(args, "tor_sigma_max")

    tr_sigma = (tr_min ** (1.0 - t_tr)) * (tr_max ** t_tr)
    rot_sigma = (rot_min ** (1.0 - t_rot)) * (rot_max ** t_rot)
    tor_sigma = (tor_min ** (1.0 - t_tor)) * (tor_max ** t_tor)
    return tr_sigma, rot_sigma, tor_sigma


def get_t_schedule(
    sigma_schedule: str = "expbeta",
    inference_steps: int = 20,
    inf_sched_alpha: float = 1.0,
    inf_sched_beta: float = 1.0,
    t_max: float = 1.0,
) -> np.ndarray:
    """
    Construct the reverse diffusion time schedule matching upstream ``diffusion_utils.py``.

    Returns a float64 array of length ``inference_steps`` starting at ``t_max`` and
    ending at the final positive step before ``0.0`` (e.g. for ``inference_steps=20,
    alpha=1, beta=1``: ``[1.0, 0.95, ..., 0.05]``).

    :param sigma_schedule: Schedule name (currently ``"expbeta"``).
    :param inference_steps: Number of schedule grid points (must be ``>= 1``).
    :param inf_sched_alpha: Beta distribution shape ``alpha > 0``.
    :param inf_sched_beta: Beta distribution shape ``beta > 0``.
    :param t_max: Starting diffusion time in ``(0, 1]``.
    :return: Contiguous float64 schedule array of shape ``(inference_steps,)``.
    :raises ValueError: If ``inference_steps <= 0``, ``sigma_schedule`` is unsupported,
        ``inf_sched_alpha <= 0``, ``inf_sched_beta <= 0``, ``t_max`` is outside ``(0, 1]``,
        or any parameter is non-finite.
    """
    if isinstance(inference_steps, bool) or inference_steps <= 0:
        raise ValueError(f"inference_steps must be positive, got {inference_steps!r}")
    if sigma_schedule == "expbeta":
        if (
            isinstance(inf_sched_alpha, bool)
            or not math.isfinite(inf_sched_alpha)
            or inf_sched_alpha <= 0.0
        ):
            raise ValueError(
                f"inf_sched_alpha must be finite and positive, got {inf_sched_alpha!r}"
            )
        if (
            isinstance(inf_sched_beta, bool)
            or not math.isfinite(inf_sched_beta)
            or inf_sched_beta <= 0.0
        ):
            raise ValueError(
                f"inf_sched_beta must be finite and positive, got {inf_sched_beta!r}"
            )
        if (
            isinstance(t_max, bool)
            or not math.isfinite(t_max)
            or t_max <= 0.0
            or t_max > 1.0
        ):
            raise ValueError(f"t_max must be finite and in (0, 1], got {t_max!r}")
        lin_max = float(beta.cdf(t_max, a=inf_sched_alpha, b=inf_sched_beta))
        c = np.linspace(lin_max, 0.0, inference_steps + 1)[:-1]
        return np.asarray(beta.ppf(c, a=inf_sched_alpha, b=inf_sched_beta), dtype=np.float64)
    raise ValueError(f"Unsupported sigma_schedule: {sigma_schedule!r}")


def get_step_dt(schedule: np.ndarray, step_idx: int, actual_steps: int) -> float:
    """
    Compute exact upstream step size ``dt`` at ``step_idx`` (``sampling.py:98-100``).

    For ``step_idx < actual_steps - 1``: ``schedule[step_idx] - schedule[step_idx + 1]``.
    For the final step ``step_idx == actual_steps - 1``: ``schedule[step_idx]``.

    :param schedule: Non-empty 1-D reverse-diffusion time schedule array.
    :param step_idx: Zero-based step index in ``[0, actual_steps)``.
    :param actual_steps: Number of executed steps in ``[1, len(schedule)]``.
    :return: Positive step size ``dt`` as ``float``.
    :raises ValueError: If ``schedule`` is not a non-empty 1-D array or ``actual_steps``
        is outside ``[1, len(schedule)]``.
    :raises IndexError: If ``step_idx`` is outside ``[0, actual_steps)``.
    """
    sched = np.asarray(schedule, dtype=np.float64)
    if sched.ndim != 1 or sched.shape[0] == 0:
        raise ValueError(
            f"schedule must be a non-empty 1-D array, got shape {sched.shape}"
        )
    if isinstance(actual_steps, bool) or actual_steps < 1 or actual_steps > sched.shape[0]:
        raise ValueError(
            f"actual_steps ({actual_steps}) must be in [1, len(schedule)={sched.shape[0]}]"
        )
    if isinstance(step_idx, bool) or step_idx < 0 or step_idx >= actual_steps:
        raise IndexError(f"step_idx {step_idx} out of range for actual_steps={actual_steps}")
    if step_idx < actual_steps - 1:
        return float(sched[step_idx] - sched[step_idx + 1])
    return float(sched[step_idx])


def _validate_sigma_bounds(sigma_min: float, sigma_max: float) -> tuple[float, float]:
    """
    Validate finite noise-scale bounds ``0 < sigma_min <= sigma_max``.

    :param sigma_min: Minimum noise scale bound.
    :param sigma_max: Maximum noise scale bound.
    :return: Validated ``(sigma_min, sigma_max)`` float tuple.
    :raises ValueError: If either bound is non-finite, ``sigma_min <= 0``, or
        ``sigma_max < sigma_min``.
    """
    if isinstance(sigma_min, bool) or not math.isfinite(sigma_min) or sigma_min <= 0.0:
        raise ValueError(f"sigma_min must be finite and positive, got {sigma_min!r}")
    if isinstance(sigma_max, bool) or not math.isfinite(sigma_max) or sigma_max < sigma_min:
        raise ValueError(
            f"sigma_max ({sigma_max!r}) must be finite and >= sigma_min ({sigma_min!r})"
        )
    return float(sigma_min), float(sigma_max)


def _diffusion_g(
    sigma: float | np.ndarray,
    sigma_min: float,
    sigma_max: float,
) -> float | np.ndarray:
    """
    SDE diffusion coefficient ``sigma * sqrt(2 * ln(sigma_max / sigma_min))``.

    :param sigma: Noise scale at the current timestep.
    :param sigma_min: Minimum noise scale bound (``> 0``).
    :param sigma_max: Maximum noise scale bound (``>= sigma_min``).
    :return: Diffusion coefficient ``g(t)``.
    :raises ValueError: If ``sigma_min <= 0``, ``sigma_max < sigma_min``, or either bound
        is non-finite.
    """
    s_min, s_max = _validate_sigma_bounds(sigma_min, sigma_max)
    return sigma * math.sqrt(2.0 * math.log(s_max / s_min))


g_tr = g_tor = _diffusion_g


def g_rot(
    sigma: float | np.ndarray,
    sigma_min: float,
    sigma_max: float,
    rot_g_mode: str = "diffdock_l",
) -> float | np.ndarray:
    """
    Rotational SDE diffusion coefficient ``rot_g`` on SO(3).

    - ``"diffdock_l"`` (default, DiffDock v1.1.3 ``utils/sampling.py:134``) and
      ``"rldiff"`` (``RLDiff/src/inference_sampling.py:63``):
      ``sigma * sqrt(2 * ln(sigma_max / sigma_min))``.
    - ``"diffdock_pocket"`` (vanilla ``DiffDock-Pocket/utils/sampling.py:130``):
      ``2 * sigma * sqrt(ln(sigma_max / sigma_min))``.

    :param sigma: Rotational noise scale ``rot_sigma(t)``.
    :param sigma_min: Minimum rotational noise scale bound (``> 0``).
    :param sigma_max: Maximum rotational noise scale bound (``>= sigma_min``).
    :param rot_g_mode: Coefficient convention (``"diffdock_l"``, ``"rldiff"``, or
        ``"diffdock_pocket"``).
    :return: Rotational diffusion coefficient ``rot_g(t)``.
    :raises ValueError: If ``rot_g_mode`` is not in :data:`VALID_ROT_G_MODES` or
        sigma bounds are invalid.
    """
    mode = str(rot_g_mode).strip().lower()
    if mode not in VALID_ROT_G_MODES:
        raise ValueError(
            f"Unsupported rot_g_mode {rot_g_mode!r}; expected one of {VALID_ROT_G_MODES}."
        )
    s_min, s_max = _validate_sigma_bounds(sigma_min, sigma_max)
    if mode in ("diffdock_l", "rldiff"):
        return sigma * math.sqrt(2.0 * math.log(s_max / s_min))
    return 2.0 * sigma * math.sqrt(math.log(s_max / s_min))


def diffusion_coefficients(
    tr_sigma: float,
    rot_sigma: float,
    tor_sigma: float,
    args: Any,
    rot_g_mode: str = "diffdock_l",
) -> tuple[float, float, float]:
    """
    Compute ``(tr_g, rot_g, tor_g)`` using sigma bounds from ``args`` / ``ModelConfig``.

    :param tr_sigma: Translation noise scale at the current timestep.
    :param rot_sigma: Rotation noise scale at the current timestep.
    :param tor_sigma: Torsion noise scale at the current timestep.
    :param args: :class:`~diffdock_mlx.config.ModelConfig` or mapping with sigma bounds.
    :param rot_g_mode: Rotational coefficient convention (``"diffdock_l"``, ``"rldiff"``,
        or ``"diffdock_pocket"``).
    :return: Tuple ``(tr_g, rot_g, tor_g)`` of float SDE diffusion coefficients.
    :raises ValueError: If ``rot_g_mode`` is not supported.
    """
    return (
        float(g_tr(tr_sigma, _get_param(args, "tr_sigma_min"), _get_param(args, "tr_sigma_max"))),
        float(
            g_rot(
                rot_sigma,
                _get_param(args, "rot_sigma_min"),
                _get_param(args, "rot_sigma_max"),
                rot_g_mode=rot_g_mode,
            )
        ),
        float(
            g_tor(tor_sigma, _get_param(args, "tor_sigma_min"), _get_param(args, "tor_sigma_max"))
        ),
    )


__all__ = [
    "VALID_ROT_G_MODES",
    "diffusion_coefficients",
    "g_rot",
    "g_tor",
    "g_tr",
    "get_step_dt",
    "get_t_schedule",
    "t_to_sigma",
    "t_to_sigma_individual",
]
