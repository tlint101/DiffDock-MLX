"""Reverse diffusion schedules, SO(3)/torus geometry, and SDE/ODE sampler."""

from __future__ import annotations

import importlib
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from diffdock_mlx.diffusion.sampler import (
        compute_perturbations,
        make_sample_rng,
        randomize_position,
        reverse_diffusion_step,
        sample_poses,
        sanitize_scores,
    )
    from diffdock_mlx.diffusion.schedules import (
        VALID_ROT_G_MODES,
        diffusion_coefficients,
        g_rot,
        g_tor,
        g_tr,
        get_step_dt,
        get_t_schedule,
        t_to_sigma,
        t_to_sigma_individual,
    )
    from diffdock_mlx.diffusion.so3 import (
        DEFAULT_TABLES_CACHE_DIR,
        SO3Tables,
        apply_so3_rotation,
        axis_angle_to_matrix,
        axis_angle_to_quaternion,
        get_so3_tables,
        quaternion_to_matrix,
    )
    from diffdock_mlx.diffusion.torus import (
        TorusTables,
        align_conformer_kabsch,
        get_torus_tables,
        modify_conformer_coordinates,
        modify_conformer_torsion_angles,
        override_score_norm,
        rigid_transform_Kabsch_3D,
        set_score_norm_override,
    )

_LAZY_EXPORTS: dict[str, str] = {
    # sampler
    "compute_perturbations": "diffdock_mlx.diffusion.sampler",
    "make_sample_rng": "diffdock_mlx.diffusion.sampler",
    "randomize_position": "diffdock_mlx.diffusion.sampler",
    "reverse_diffusion_step": "diffdock_mlx.diffusion.sampler",
    "sample_poses": "diffdock_mlx.diffusion.sampler",
    "sanitize_scores": "diffdock_mlx.diffusion.sampler",
    # schedules
    "VALID_ROT_G_MODES": "diffdock_mlx.diffusion.schedules",
    "diffusion_coefficients": "diffdock_mlx.diffusion.schedules",
    "g_rot": "diffdock_mlx.diffusion.schedules",
    "g_tor": "diffdock_mlx.diffusion.schedules",
    "g_tr": "diffdock_mlx.diffusion.schedules",
    "get_step_dt": "diffdock_mlx.diffusion.schedules",
    "get_t_schedule": "diffdock_mlx.diffusion.schedules",
    "t_to_sigma": "diffdock_mlx.diffusion.schedules",
    "t_to_sigma_individual": "diffdock_mlx.diffusion.schedules",
    # so3
    "DEFAULT_TABLES_CACHE_DIR": "diffdock_mlx.diffusion.so3",
    "SO3Tables": "diffdock_mlx.diffusion.so3",
    "apply_so3_rotation": "diffdock_mlx.diffusion.so3",
    "axis_angle_to_matrix": "diffdock_mlx.diffusion.so3",
    "axis_angle_to_quaternion": "diffdock_mlx.diffusion.so3",
    "get_so3_tables": "diffdock_mlx.diffusion.so3",
    "quaternion_to_matrix": "diffdock_mlx.diffusion.so3",
    # torus
    "TorusTables": "diffdock_mlx.diffusion.torus",
    "align_conformer_kabsch": "diffdock_mlx.diffusion.torus",
    "get_torus_tables": "diffdock_mlx.diffusion.torus",
    "modify_conformer_coordinates": "diffdock_mlx.diffusion.torus",
    "modify_conformer_torsion_angles": "diffdock_mlx.diffusion.torus",
    "override_score_norm": "diffdock_mlx.diffusion.torus",
    "rigid_transform_Kabsch_3D": "diffdock_mlx.diffusion.torus",
    "set_score_norm_override": "diffdock_mlx.diffusion.torus",
}

__all__ = [
    "DEFAULT_TABLES_CACHE_DIR",
    "VALID_ROT_G_MODES",
    "SO3Tables",
    "TorusTables",
    "align_conformer_kabsch",
    "apply_so3_rotation",
    "axis_angle_to_matrix",
    "axis_angle_to_quaternion",
    "compute_perturbations",
    "diffusion_coefficients",
    "g_rot",
    "g_tor",
    "g_tr",
    "get_so3_tables",
    "get_step_dt",
    "get_t_schedule",
    "get_torus_tables",
    "make_sample_rng",
    "modify_conformer_coordinates",
    "modify_conformer_torsion_angles",
    "override_score_norm",
    "quaternion_to_matrix",
    "randomize_position",
    "reverse_diffusion_step",
    "rigid_transform_Kabsch_3D",
    "sample_poses",
    "sanitize_scores",
    "set_score_norm_override",
    "t_to_sigma",
    "t_to_sigma_individual",
]


def __getattr__(name: str) -> Any:
    """
    Lazily resolve public ``diffdock_mlx.diffusion`` symbols without eager heavy imports.

    :param name: Attribute name requested on ``diffdock_mlx.diffusion``.
    :return: Resolved class, function, or constant from the owning submodule.
    :raises AttributeError: If ``name`` is not a public export of ``diffdock_mlx.diffusion``.
    """
    module_name = _LAZY_EXPORTS.get(name)
    if module_name is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    module = importlib.import_module(module_name)
    return getattr(module, name)


def __dir__() -> list[str]:
    """
    Return sorted module attributes including all lazily exported symbols.

    :return: Sorted list of available attribute names on ``diffdock_mlx.diffusion``.
    """
    return sorted(set(globals()) | set(__all__))
