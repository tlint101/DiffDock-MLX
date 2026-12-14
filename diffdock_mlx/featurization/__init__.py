"""Molecular/protein featurization and heterogeneous graph construction for DiffDock-MLX."""

from __future__ import annotations

import importlib
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from diffdock_mlx.featurization.graph import (
        EDGE_BUCKETS,
        AllAtomScoreStepGraph,
        ConfidenceGraph,
        CroppedReceptor,
        PaddedEdges,
        ReceptorGraph,
        ScoreStepGraph,
        build_all_atom_score_graph,
        build_confidence_graph,
        build_ligand_dynamic_edges,
        build_receptor_graph,
        build_score_graph,
        build_torsion_bond_graph,
        compute_cross_cutoff,
        crop_beyond,
        knn_graph,
        pad_diffdock_edges,
        pad_edges_to_bucket,
        radius,
        radius_graph,
        select_edge_bucket,
        subgraph_relabel,
    )
    from diffdock_mlx.featurization.ligand import (
        ALLOWABLE_FEATURES,
        BOND_TYPE_TO_IDX,
        IN_LIG_EDGE_FEATURES,
        LIG_FEATURE_DIMS,
        LigandData,
        build_ligand_covalent_graph,
        featurize_ligand_atoms,
        generate_conformer,
        get_transformation_mask,
        prepare_ligand_conformer,
        read_molecule,
        safe_index,
    )
    from diffdock_mlx.featurization.protein import (
        AA_LONG_TO_SHORT,
        AA_SHORT_TO_LONG,
        ATOM_ORDER,
        POSSIBLE_AMINO_ACIDS,
        POSSIBLE_ATOM_TYPE_2,
        POSSIBLE_ATOM_TYPE_3,
        REC_ATOM_FEATURE_DIMS,
        REC_RESIDUE_FEATURE_DIMS,
        ReceptorData,
        crop_receptor_to_pocket,
        extract_ref_ligand_xyz,
        parse_receptor_pdb,
        resolve_pocket_center,
    )

_LAZY_EXPORTS: dict[str, str] = {
    # graph
    "EDGE_BUCKETS": "diffdock_mlx.featurization.graph",
    "AllAtomScoreStepGraph": "diffdock_mlx.featurization.graph",
    "ConfidenceGraph": "diffdock_mlx.featurization.graph",
    "CroppedReceptor": "diffdock_mlx.featurization.graph",
    "PaddedEdges": "diffdock_mlx.featurization.graph",
    "ReceptorGraph": "diffdock_mlx.featurization.graph",
    "ScoreStepGraph": "diffdock_mlx.featurization.graph",
    "build_all_atom_score_graph": "diffdock_mlx.featurization.graph",
    "build_confidence_graph": "diffdock_mlx.featurization.graph",
    "build_ligand_dynamic_edges": "diffdock_mlx.featurization.graph",
    "build_receptor_graph": "diffdock_mlx.featurization.graph",
    "build_score_graph": "diffdock_mlx.featurization.graph",
    "build_torsion_bond_graph": "diffdock_mlx.featurization.graph",
    "compute_cross_cutoff": "diffdock_mlx.featurization.graph",
    "crop_beyond": "diffdock_mlx.featurization.graph",
    "knn_graph": "diffdock_mlx.featurization.graph",
    "pad_diffdock_edges": "diffdock_mlx.featurization.graph",
    "pad_edges_to_bucket": "diffdock_mlx.featurization.graph",
    "radius": "diffdock_mlx.featurization.graph",
    "radius_graph": "diffdock_mlx.featurization.graph",
    "select_edge_bucket": "diffdock_mlx.featurization.graph",
    "subgraph_relabel": "diffdock_mlx.featurization.graph",
    # ligand
    "ALLOWABLE_FEATURES": "diffdock_mlx.featurization.ligand",
    "BOND_TYPE_TO_IDX": "diffdock_mlx.featurization.ligand",
    "IN_LIG_EDGE_FEATURES": "diffdock_mlx.featurization.ligand",
    "LIG_FEATURE_DIMS": "diffdock_mlx.featurization.ligand",
    "LigandData": "diffdock_mlx.featurization.ligand",
    "build_ligand_covalent_graph": "diffdock_mlx.featurization.ligand",
    "featurize_ligand_atoms": "diffdock_mlx.featurization.ligand",
    "generate_conformer": "diffdock_mlx.featurization.ligand",
    "get_transformation_mask": "diffdock_mlx.featurization.ligand",
    "prepare_ligand_conformer": "diffdock_mlx.featurization.ligand",
    "read_molecule": "diffdock_mlx.featurization.ligand",
    "safe_index": "diffdock_mlx.featurization.ligand",
    # protein
    "AA_LONG_TO_SHORT": "diffdock_mlx.featurization.protein",
    "AA_SHORT_TO_LONG": "diffdock_mlx.featurization.protein",
    "ATOM_ORDER": "diffdock_mlx.featurization.protein",
    "POSSIBLE_AMINO_ACIDS": "diffdock_mlx.featurization.protein",
    "POSSIBLE_ATOM_TYPE_2": "diffdock_mlx.featurization.protein",
    "POSSIBLE_ATOM_TYPE_3": "diffdock_mlx.featurization.protein",
    "REC_ATOM_FEATURE_DIMS": "diffdock_mlx.featurization.protein",
    "REC_RESIDUE_FEATURE_DIMS": "diffdock_mlx.featurization.protein",
    "ReceptorData": "diffdock_mlx.featurization.protein",
    "crop_receptor_to_pocket": "diffdock_mlx.featurization.protein",
    "extract_ref_ligand_xyz": "diffdock_mlx.featurization.protein",
    "parse_receptor_pdb": "diffdock_mlx.featurization.protein",
    "resolve_pocket_center": "diffdock_mlx.featurization.protein",
}

__all__ = [
    "AA_LONG_TO_SHORT",
    "AA_SHORT_TO_LONG",
    "ALLOWABLE_FEATURES",
    "ATOM_ORDER",
    "BOND_TYPE_TO_IDX",
    "EDGE_BUCKETS",
    "IN_LIG_EDGE_FEATURES",
    "LIG_FEATURE_DIMS",
    "POSSIBLE_AMINO_ACIDS",
    "POSSIBLE_ATOM_TYPE_2",
    "POSSIBLE_ATOM_TYPE_3",
    "REC_ATOM_FEATURE_DIMS",
    "REC_RESIDUE_FEATURE_DIMS",
    "AllAtomScoreStepGraph",
    "ConfidenceGraph",
    "CroppedReceptor",
    "LigandData",
    "PaddedEdges",
    "ReceptorData",
    "ReceptorGraph",
    "ScoreStepGraph",
    "build_all_atom_score_graph",
    "build_confidence_graph",
    "build_ligand_covalent_graph",
    "build_ligand_dynamic_edges",
    "build_receptor_graph",
    "build_score_graph",
    "build_torsion_bond_graph",
    "compute_cross_cutoff",
    "crop_beyond",
    "crop_receptor_to_pocket",
    "extract_ref_ligand_xyz",
    "featurize_ligand_atoms",
    "generate_conformer",
    "get_transformation_mask",
    "knn_graph",
    "pad_diffdock_edges",
    "pad_edges_to_bucket",
    "parse_receptor_pdb",
    "prepare_ligand_conformer",
    "radius",
    "radius_graph",
    "read_molecule",
    "resolve_pocket_center",
    "safe_index",
    "select_edge_bucket",
    "subgraph_relabel",
]


def __getattr__(name: str) -> Any:
    """
    Lazily resolve public ``diffdock_mlx.featurization`` symbols without eager heavy imports.

    :param name: Attribute name requested on ``diffdock_mlx.featurization``.
    :return: Resolved class, function, or constant from the owning submodule.
    :raises AttributeError: If ``name`` is not a public export of ``diffdock_mlx.featurization``.
    """
    module_name = _LAZY_EXPORTS.get(name)
    if module_name is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    module = importlib.import_module(module_name)
    return getattr(module, name)


def __dir__() -> list[str]:
    """
    Return sorted module attributes including all lazily exported symbols.

    :return: Sorted list of available attribute names on ``diffdock_mlx.featurization``.
    """
    return sorted(set(globals()) | set(__all__))
