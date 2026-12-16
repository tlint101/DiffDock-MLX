"""SE(3)-equivariant neural network layers, score model, confidence model, and weight loading."""

from __future__ import annotations

import importlib
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from diffdock_mlx.nn.confidence_model import (
        ConfidenceModelInputs,
        DiffDockConfidenceModel,
        prepare_confidence_inputs,
        prepare_confidence_inputs_batch,
        prepare_confidence_inputs_from_graph,
    )
    from diffdock_mlx.nn.equivariant import (
        IN_LIG_EDGE_FEATURES,
        LIG_FEATURE_DIMS,
        REC_ATOM_FEATURE_DIMS,
        REC_RESIDUE_FEATURE_DIMS,
        AtomEncoder,
        EquivariantBatchNorm,
        FasterTensorProduct,
        GaussianSmearing,
        OldAtomEncoder,
        OldTensorProductConvLayer,
        TensorProductConvLayer,
        get_irrep_seq,
        get_timestep_embedding,
        scatter_mean,
        scatter_sum,
        unsimplified_full_tp_irreps,
    )
    from diffdock_mlx.nn.pocket_score_model import (
        AllAtomScoreModelInputs,
        DiffDockAllAtomScoreModel,
        prepare_all_atom_score_inputs,
        prepare_all_atom_score_inputs_batch,
        prepare_all_atom_score_inputs_from_graph,
    )
    from diffdock_mlx.nn.score_model import (
        DiffDockScoreModel,
        ReceptorEmbeddingCache,
        ScoreModelInputs,
        prepare_score_inputs,
        prepare_score_inputs_batch,
        prepare_score_inputs_from_graph,
    )
    from diffdock_mlx.nn.weights import (
        DEFAULT_HF_REPO_ID,
        DEFAULT_HF_REVISION,
        is_esm2_model_dir,
        is_offline_mode,
        load_model_parameters,
        load_score_and_confidence_models,
        load_single_model,
        repo_id_slug,
        resolve_download_dir,
        resolve_esm2_model_dir,
        resolve_model_dirs,
    )

_LAZY_EXPORTS: dict[str, str] = {
    # confidence_model
    "ConfidenceModelInputs": "diffdock_mlx.nn.confidence_model",
    "DiffDockConfidenceModel": "diffdock_mlx.nn.confidence_model",
    "prepare_confidence_inputs": "diffdock_mlx.nn.confidence_model",
    "prepare_confidence_inputs_batch": "diffdock_mlx.nn.confidence_model",
    "prepare_confidence_inputs_from_graph": "diffdock_mlx.nn.confidence_model",
    # equivariant
    "IN_LIG_EDGE_FEATURES": "diffdock_mlx.nn.equivariant",
    "LIG_FEATURE_DIMS": "diffdock_mlx.nn.equivariant",
    "REC_ATOM_FEATURE_DIMS": "diffdock_mlx.nn.equivariant",
    "REC_RESIDUE_FEATURE_DIMS": "diffdock_mlx.nn.equivariant",
    "AtomEncoder": "diffdock_mlx.nn.equivariant",
    "EquivariantBatchNorm": "diffdock_mlx.nn.equivariant",
    "FasterTensorProduct": "diffdock_mlx.nn.equivariant",
    "GaussianSmearing": "diffdock_mlx.nn.equivariant",
    "OldAtomEncoder": "diffdock_mlx.nn.equivariant",
    "OldTensorProductConvLayer": "diffdock_mlx.nn.equivariant",
    "TensorProductConvLayer": "diffdock_mlx.nn.equivariant",
    "get_irrep_seq": "diffdock_mlx.nn.equivariant",
    "get_timestep_embedding": "diffdock_mlx.nn.equivariant",
    "scatter_mean": "diffdock_mlx.nn.equivariant",
    "scatter_sum": "diffdock_mlx.nn.equivariant",
    "unsimplified_full_tp_irreps": "diffdock_mlx.nn.equivariant",
    # pocket_score_model
    "AllAtomScoreModelInputs": "diffdock_mlx.nn.pocket_score_model",
    "DiffDockAllAtomScoreModel": "diffdock_mlx.nn.pocket_score_model",
    "prepare_all_atom_score_inputs": "diffdock_mlx.nn.pocket_score_model",
    "prepare_all_atom_score_inputs_batch": "diffdock_mlx.nn.pocket_score_model",
    "prepare_all_atom_score_inputs_from_graph": "diffdock_mlx.nn.pocket_score_model",
    # score_model
    "DiffDockScoreModel": "diffdock_mlx.nn.score_model",
    "ReceptorEmbeddingCache": "diffdock_mlx.nn.score_model",
    "ScoreModelInputs": "diffdock_mlx.nn.score_model",
    "prepare_score_inputs": "diffdock_mlx.nn.score_model",
    "prepare_score_inputs_batch": "diffdock_mlx.nn.score_model",
    "prepare_score_inputs_from_graph": "diffdock_mlx.nn.score_model",
    # weights
    "DEFAULT_HF_REPO_ID": "diffdock_mlx.nn.weights",
    "DEFAULT_HF_REVISION": "diffdock_mlx.nn.weights",
    "is_esm2_model_dir": "diffdock_mlx.nn.weights",
    "is_offline_mode": "diffdock_mlx.nn.weights",
    "load_model_parameters": "diffdock_mlx.nn.weights",
    "load_score_and_confidence_models": "diffdock_mlx.nn.weights",
    "load_single_model": "diffdock_mlx.nn.weights",
    "repo_id_slug": "diffdock_mlx.nn.weights",
    "resolve_download_dir": "diffdock_mlx.nn.weights",
    "resolve_esm2_model_dir": "diffdock_mlx.nn.weights",
    "resolve_model_dirs": "diffdock_mlx.nn.weights",
}

__all__ = [
    "DEFAULT_HF_REPO_ID",
    "DEFAULT_HF_REVISION",
    "IN_LIG_EDGE_FEATURES",
    "LIG_FEATURE_DIMS",
    "REC_ATOM_FEATURE_DIMS",
    "REC_RESIDUE_FEATURE_DIMS",
    "AllAtomScoreModelInputs",
    "AtomEncoder",
    "ConfidenceModelInputs",
    "DiffDockAllAtomScoreModel",
    "DiffDockConfidenceModel",
    "DiffDockScoreModel",
    "EquivariantBatchNorm",
    "FasterTensorProduct",
    "GaussianSmearing",
    "OldAtomEncoder",
    "OldTensorProductConvLayer",
    "ReceptorEmbeddingCache",
    "ScoreModelInputs",
    "TensorProductConvLayer",
    "get_irrep_seq",
    "get_timestep_embedding",
    "is_esm2_model_dir",
    "is_offline_mode",
    "load_model_parameters",
    "load_score_and_confidence_models",
    "load_single_model",
    "prepare_all_atom_score_inputs",
    "prepare_all_atom_score_inputs_batch",
    "prepare_all_atom_score_inputs_from_graph",
    "prepare_confidence_inputs",
    "prepare_confidence_inputs_batch",
    "prepare_confidence_inputs_from_graph",
    "prepare_score_inputs",
    "prepare_score_inputs_batch",
    "prepare_score_inputs_from_graph",
    "repo_id_slug",
    "resolve_download_dir",
    "resolve_esm2_model_dir",
    "resolve_model_dirs",
    "scatter_mean",
    "scatter_sum",
    "unsimplified_full_tp_irreps",
]


def __getattr__(name: str) -> Any:
    """
    Lazily resolve public ``diffdock_mlx.nn`` symbols without eager heavy imports.

    :param name: Attribute name requested on ``diffdock_mlx.nn``.
    :return: Resolved class, function, or constant from the owning submodule.
    :raises AttributeError: If ``name`` is not a public export of ``diffdock_mlx.nn``.
    """
    module_name = _LAZY_EXPORTS.get(name)
    if module_name is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    module = importlib.import_module(module_name)
    return getattr(module, name)


def __dir__() -> list[str]:
    """
    Return sorted module attributes including all lazily exported symbols.

    :return: Sorted list of available attribute names on ``diffdock_mlx.nn``.
    """
    return sorted(set(globals()) | set(__all__))
