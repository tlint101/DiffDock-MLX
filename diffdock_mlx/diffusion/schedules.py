"""Diffusion time schedules, sigma mappings, and SDE diffusion coefficients.

Matches ``gcorso/DiffDock`` ``v1.1.3`` (``utils/diffusion_utils.py`` and
``utils/sampling.py``) verbatim:
- ``get_t_schedule('expbeta', inference_steps=20, ...)`` returns length ``inference_steps``
  (``[1.0, 0.95, ..., 0.05]``).
- Step size ``dt`` at index ``t_idx`` out of ``actual_steps`` is
  ``schedule[t_idx] - schedule[t_idx + 1]`` for ``t_idx < actual_steps - 1`` and
  ``schedule[t_idx]`` on the final step (matching ``sampling.py:98-100``, so at
  ``actual_steps=19, inference_steps=20``, step 18 jumps ``0.10 -> 0.0``).
- All three diffusion coefficients use ``sqrt(2 * ln(sigma_max / sigma_min))``
  (verified verbatim in ``sampling.py:133-134, 149``).
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from typing import Any

import numpy as np
from scipy.stats import beta


def t_to_sigma_individual(
    t: float | np.ndarray,
    schedule_type: str,
    sigma_min: float,
    sigma_max: float,
) -> float | np.ndarray:
    """Map diffusion time ``t in [0, 1]`` to noise scale ``sigma(t)``."""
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
    """Compute ``(tr_sigma, rot_sigma, tor_sigma)`` from diffusion timesteps.

    Supports both:
    - Upstream 4-arg form: ``t_to_sigma(t_tr, t_rot, t_tor, model_cfg)``
    - Shared-timestep 2-arg form: ``t_to_sigma(t_cur, model_cfg)``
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
    """Construct the reverse diffusion time schedule matching upstream ``diffusion_utils.py``.

    Returns a float64 array of length ``inference_steps`` starting at ``t_max`` and
    ending at the final positive step before ``0.0`` (e.g. for ``inference_steps=20,
    alpha=1, beta=1``: ``[1.0, 0.95, ..., 0.05]``).
    """
    if inference_steps <= 0:
        raise ValueError(f"inference_steps must be positive, got {inference_steps}")
    if sigma_schedule == "expbeta":
        lin_max = beta.cdf(t_max, a=inf_sched_alpha, b=inf_sched_beta)
        c = np.linspace(lin_max, 0.0, inference_steps + 1)[:-1]
        return np.asarray(beta.ppf(c, a=inf_sched_alpha, b=inf_sched_beta), dtype=np.float64)
    raise ValueError(f"Unsupported sigma_schedule: {sigma_schedule!r}")


def get_step_dt(schedule: np.ndarray, step_idx: int, actual_steps: int) -> float:
    """Compute exact upstream step size ``dt`` at ``step_idx`` (``sampling.py:98-100``).

    For ``step_idx < actual_steps - 1``: ``schedule[step_idx] - schedule[step_idx + 1]``.
    For the final step ``step_idx == actual_steps - 1``: ``schedule[step_idx]``.
    """
    if step_idx < 0 or step_idx >= actual_steps:
        raise IndexError(f"step_idx {step_idx} out of range for actual_steps={actual_steps}")
    if step_idx < actual_steps - 1:
        return float(schedule[step_idx] - schedule[step_idx + 1])
    return float(schedule[step_idx])


def _diffusion_g(
    sigma: float | np.ndarray,
    sigma_min: float,
    sigma_max: float,
) -> float | np.ndarray:
    """SDE diffusion coefficient ``sigma * sqrt(2 * ln(sigma_max / sigma_min))``.

    Identical for translation, rotation, and torsion per ``sampling.py:133-134, 149``.
    """
    return sigma * math.sqrt(2.0 * math.log(sigma_max / sigma_min))


g_tr = g_rot = g_tor = _diffusion_g


def diffusion_coefficients(
    tr_sigma: float,
    rot_sigma: float,
    tor_sigma: float,
    args: Any,
) -> tuple[float, float, float]:
    """Compute ``(tr_g, rot_g, tor_g)`` using sigma bounds from ``args`` / ``ModelConfig``."""
    return (
        float(g_tr(tr_sigma, _get_param(args, "tr_sigma_min"), _get_param(args, "tr_sigma_max"))),
        float(
            g_rot(rot_sigma, _get_param(args, "rot_sigma_min"), _get_param(args, "rot_sigma_max"))
        ),
        float(
            g_tor(tor_sigma, _get_param(args, "tor_sigma_min"), _get_param(args, "tor_sigma_max"))
        ),
    )


__all__ = [
    "diffusion_coefficients",
    "g_rot",
    "g_tor",
    "g_tr",
    "get_step_dt",
    "get_t_schedule",
    "t_to_sigma",
    "t_to_sigma_individual",
]
