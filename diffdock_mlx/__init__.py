"""DiffDock-MLX: Pure-MLX inference port of DiffDock-L on Apple Silicon."""

from __future__ import annotations

from typing import TYPE_CHECKING

from diffdock_mlx.config import InferenceConfig, load_inference_config

if TYPE_CHECKING:
    from diffdock_mlx.cli import DiffDock, dock_batch, dock_complex
    from diffdock_mlx.io.sdf import pose_filter

__version__ = "0.1.0"
__all__ = [
    "DiffDock",
    "InferenceConfig",
    "__version__",
    "dock_batch",
    "dock_complex",
    "load_inference_config",
    "pose_filter",
]


def __getattr__(name: str):
    """
    Lazily resolve top-level inference API symbols without eager heavy imports.

    :param name: Attribute name requested on ``diffdock_mlx``.
    :return: Resolved class or function object.
    :raises AttributeError: If ``name`` is not a public top-level export.
    """
    if name == "DiffDock":
        from diffdock_mlx.cli import DiffDock

        return DiffDock
    if name == "dock_batch":
        from diffdock_mlx.cli import dock_batch

        return dock_batch
    if name == "dock_complex":
        from diffdock_mlx.cli import dock_complex

        return dock_complex
    if name == "pose_filter":
        from diffdock_mlx.io.sdf import pose_filter

        return pose_filter
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
