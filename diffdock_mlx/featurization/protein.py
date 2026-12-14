"""Rigid single- and multi-chain protein PDB parsing and featurization.

Pure-BioPython / NumPy implementation (zero PyTorch, zero ProDy) matching upstream
``gcorso/DiffDock`` (``v1.1.3``) ``datasets/process_mols.py``, ``datasets/constants.py``,
and ``datasets/parse_chi.py`` verbatim on C-alpha coordinates, heavy-atom coordinates,
residue sequences, ``rec_residue_feature_dims``, and ``rec_atom_feature_dims``, while
enforcing the mandatory ``v1.1.3`` strict PDB file chain-order fix (never sorting
chain IDs alphabetically independently from coordinates).
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from Bio.PDB import PDBParser
from Bio.PDB.Residue import DisorderedResidue
from rdkit import Chem
from rdkit.Chem import GetPeriodicTable
from scipy.spatial.distance import cdist

from diffdock_mlx.featurization.ligand import (
    ALLOWABLE_FEATURES,
    read_molecule,
    safe_index,
)

_PERIODIC_TABLE = GetPeriodicTable()
_WATER_RESNAMES: frozenset[str] = frozenset({"HOH", "WAT"})

# Exact verbatim amino-acid maps from `.ref/DiffDock/datasets/constants.py`.
THREE_TO_ONE: dict[str, str] = {
    "ALA": "A",
    "ARG": "R",
    "ASN": "N",
    "ASP": "D",
    "CYS": "C",
    "GLN": "Q",
    "GLU": "E",
    "GLY": "G",
    "HIS": "H",
    "ILE": "I",
    "LEU": "L",
    "LYS": "K",
    "MET": "M",
    "MSE": "M",
    "PHE": "F",
    "PRO": "P",
    "PYL": "O",
    "SER": "S",
    "SEC": "U",
    "THR": "T",
    "TRP": "W",
    "TYR": "Y",
    "VAL": "V",
    "ASX": "B",
    "GLX": "Z",
    "XAA": "X",
    "XLE": "J",
}

AA_NAME_TO_IDX: dict[str, int] = {
    "ALA": 0,
    "ARG": 1,
    "ASN": 2,
    "ASP": 3,
    "CYS": 4,
    "GLU": 5,
    "GLN": 6,
    "GLY": 7,
    "HIS": 8,
    "ILE": 9,
    "LEU": 10,
    "LYS": 11,
    "MET": 12,
    "PHE": 13,
    "PRO": 14,
    "SER": 15,
    "THR": 16,
    "TRP": 17,
    "TYR": 18,
    "VAL": 19,
    "MSE": 12,
}

AA_SHORT_TO_LONG: dict[str, str] = {
    "C": "CYS",
    "D": "ASP",
    "S": "SER",
    "Q": "GLN",
    "K": "LYS",
    "I": "ILE",
    "P": "PRO",
    "T": "THR",
    "F": "PHE",
    "N": "ASN",
    "G": "GLY",
    "H": "HIS",
    "L": "LEU",
    "R": "ARG",
    "W": "TRP",
    "A": "ALA",
    "V": "VAL",
    "E": "GLU",
    "Y": "TYR",
    "M": "MET",
}

AA_SHORT_TO_IDX: dict[str, int] = {
    aa_short: AA_NAME_TO_IDX[aa_long] for aa_short, aa_long in AA_SHORT_TO_LONG.items()
}
AA_IDX_TO_SHORT: dict[int, str] = {
    aa_idx: aa_short for aa_short, aa_idx in AA_SHORT_TO_IDX.items()
}
AA_LONG_TO_SHORT: dict[str, str] = {
    aa_long: aa_short for aa_short, aa_long in AA_SHORT_TO_LONG.items()
}
AA_LONG_TO_SHORT["MSE"] = "M"

# Canonical up-to-14 heavy atoms per residue (`atom_order[res][1]` is ALWAYS `'CA'`).
ATOM_ORDER: dict[str, list[str]] = {
    "G": ["N", "CA", "C", "O"],
    "A": ["N", "CA", "C", "O", "CB"],
    "S": ["N", "CA", "C", "O", "CB", "OG"],
    "C": ["N", "CA", "C", "O", "CB", "SG"],
    "T": ["N", "CA", "C", "O", "CB", "OG1", "CG2"],
    "P": ["N", "CA", "C", "O", "CB", "CG", "CD"],
    "V": ["N", "CA", "C", "O", "CB", "CG1", "CG2"],
    "M": ["N", "CA", "C", "O", "CB", "CG", "SD", "CE"],
    "N": ["N", "CA", "C", "O", "CB", "CG", "OD1", "ND2"],
    "I": ["N", "CA", "C", "O", "CB", "CG1", "CG2", "CD1"],
    "L": ["N", "CA", "C", "O", "CB", "CG", "CD1", "CD2"],
    "D": ["N", "CA", "C", "O", "CB", "CG", "OD1", "OD2"],
    "E": ["N", "CA", "C", "O", "CB", "CG", "CD", "OE1", "OE2"],
    "K": ["N", "CA", "C", "O", "CB", "CG", "CD", "CE", "NZ"],
    "Q": ["N", "CA", "C", "O", "CB", "CG", "CD", "OE1", "NE2"],
    "H": ["N", "CA", "C", "O", "CB", "CG", "ND1", "CD2", "CE1", "NE2"],
    "F": ["N", "CA", "C", "O", "CB", "CG", "CD1", "CD2", "CE1", "CE2", "CZ"],
    "R": ["N", "CA", "C", "O", "CB", "CG", "CD", "NE", "CZ", "NH1", "NH2"],
    "Y": ["N", "CA", "C", "O", "CB", "CG", "CD1", "CD2", "CE1", "CE2", "CZ", "OH"],
    "W": ["N", "CA", "C", "O", "CB", "CG", "CD1", "CD2", "CE2", "CE3", "NE1", "CZ2", "CZ3", "CH2"],
    "X": ["N", "CA", "C", "O"],
}

# Exact receptor feature tables from `.ref/DiffDock/datasets/process_mols.py:48-87`.
POSSIBLE_AMINO_ACIDS: list[str] = [
    "ALA", "ARG", "ASN", "ASP", "CYS", "GLN", "GLU", "GLY", "HIS", "ILE",
    "LEU", "LYS", "MET", "PHE", "PRO", "SER", "THR", "TRP", "TYR", "VAL",
    "HIP", "HIE", "TPO", "HID", "LEV", "MEU", "PTR", "GLV", "CYT", "SEP",
    "HIZ", "CYM", "GLM", "ASQ", "TYS", "CYX", "GLZ", "misc",
]

POSSIBLE_ATOM_TYPE_2: list[str] = [
    "C*", "CA", "CB", "CD", "CE", "CG", "CH", "CZ",
    "N*", "ND", "NE", "NH", "NZ",
    "O*", "OD", "OE", "OG", "OH", "OX",
    "S*", "SD", "SG", "misc",
]

POSSIBLE_ATOM_TYPE_3: list[str] = [
    "C", "CA", "CB", "CD", "CD1", "CD2", "CE", "CE1", "CE2", "CE3",
    "CG", "CG1", "CG2", "CH2", "CZ", "CZ2", "CZ3",
    "N", "ND1", "ND2", "NE", "NE1", "NE2", "NH1", "NH2", "NZ",
    "O", "OD1", "OD2", "OE1", "OE2", "OG", "OG1", "OH", "OXT",
    "SD", "SG", "misc",
]

REC_RESIDUE_FEATURE_DIMS: tuple[list[int], int] = ([len(POSSIBLE_AMINO_ACIDS)], 0)

REC_ATOM_FEATURE_DIMS: tuple[list[int], int] = (
    [
        len(POSSIBLE_AMINO_ACIDS),
        len(ALLOWABLE_FEATURES["possible_atomic_num_list"]),
        len(POSSIBLE_ATOM_TYPE_2),
        len(POSSIBLE_ATOM_TYPE_3),
    ],
    0,
)

# Exact 47-entry ProDy `flags.AMINOACIDS` -> `AAMAP` table so BioPython `parse_receptor_pdb`
# selects the identical protein residue set (including MSE and standard/modified AAs while
# excluding waters HOH, ligands, nucleic acids, and metal ions such as CA) and maps to
# identical 1-letter sequence codes as upstream ProDy `pdb.ca.getSequence()`.
_PRODY_AMINOACIDS_TO_ONE: dict[str, str] = {
    "ALA": "A",
    "ARG": "R",
    "ARN": "R",
    "ASH": "D",
    "ASN": "N",
    "ASP": "D",
    "ASX": "B",
    "CME": "C",
    "CSB": "C",
    "CSO": "C",
    "CYS": "C",
    "CYX": "X",
    "GLH": "E",
    "GLN": "Q",
    "GLU": "E",
    "GLX": "Z",
    "GLY": "G",
    "HID": "X",
    "HIE": "H",
    "HIP": "H",
    "HIS": "H",
    "HISD": "X",
    "HISE": "X",
    "HISP": "X",
    "HSD": "H",
    "HSE": "S",
    "HSP": "X",
    "ILE": "I",
    "LEU": "L",
    "LYN": "K",
    "LYS": "K",
    "MEN": "N",
    "MET": "M",
    "MSE": "M",
    "PHD": "D",
    "PHE": "F",
    "PRO": "P",
    "PTR": "Y",
    "SEC": "A",
    "SEP": "S",
    "SER": "S",
    "THR": "T",
    "TPO": "T",
    "TRP": "W",
    "TYM": "W",
    "TYR": "Y",
    "VAL": "V",
    "XAA": "X",
    "XLE": "J",
}


@dataclass
class ReceptorData:
    """
    Rigid single- or multi-chain receptor structure and categorical features.

    All residues, chains, coordinates, features, and ``chain_sequences`` are stored
    strictly in **PDB file reading order** (never alphabetically sorted), guaranteeing
    1-to-1 alignment between concatenated per-chain ESM-2 embeddings and 3D coordinates.

    :ivar ca_coords: Centered C-alpha coordinates in Ångströms, shape ``(N_res, 3)``,
        ``float32``.
    :ivar original_center: Mean raw C-alpha coordinate subtracted during centering,
        shape ``(1, 3)``, ``float32`` (zeros if ``center=False``).
    :ivar residue_features: Categorical residue indices in ``POSSIBLE_AMINO_ACIDS``,
        shape ``(N_res, 1)``, ``int64``.
    :ivar sequence: Full concatenated 1-letter residue sequence (length ``N_res``).
    :ivar chain_names: Unique chain identifiers in strict PDB file appearance order
        (e.g. ``['L', 'H']`` for ``1a0q``).
    :ivar chain_sequences: Per-chain ESM-2 sequences in exact ``chain_names`` order
        (non-canonical residues mapped to ``'G'`` matching upstream
        ``datasets/parse_chi.py:get_onehot_sequence``).
    :ivar chain_ids: Per-residue 0-based index into ``chain_names``, shape ``(N_res,)``,
        ``int64``.
    :ivar atom_coords: Centered receptor heavy-atom coordinates when ``all_atoms=True``,
        shape ``(N_atoms, 3)``, ``float32``; else ``None``.
    :ivar atom_features: Categorical heavy-atom features ``rec_atom_feature_dims`` when
        ``all_atoms=True``, shape ``(N_atoms, 4)``, ``int64``; else ``None``.
    :ivar atom_to_res_index: Parent residue index ``0 .. N_res - 1`` for each heavy atom
        when ``all_atoms=True``, shape ``(N_atoms,)``, ``int64``; else ``None``.
    :ivar hetatm_coords: Centered non-water ``HETATM`` / cofactor heavy-atom coordinates
        collected when ``include_hetatm=True`` and ``all_atoms=True``, shape
        ``(N_hetatm, 3)``, ``float32``; else ``None``.
    :ivar hetatm_features: Categorical 4-column ``rec_atom_feature_dims`` features for
        ``hetatm_coords``, shape ``(N_hetatm, 4)``, ``int64``; else ``None``.
    :ivar pocket_atom_coords: Optional centered coordinates of all PDB atoms (including
        hydrogens) across polymer residues for exact upstream ``PocketSelector``
        distance evaluation during :func:`crop_receptor_to_pocket`, shape
        ``(N_all_res_atoms, 3)``, ``float32``; else ``None``.
    :ivar pocket_atom_to_res_index: Parent residue index for each row of
        ``pocket_atom_coords``, shape ``(N_all_res_atoms,)``, ``int64``; else ``None``.
    :ivar pdb_atom_coords: Optional centered polymer heavy-atom coordinates in strict
        BioPython PDB reading order (preserving terminal ``OXT`` and residue order for
        DiffDock-Pocket parity), shape ``(N_pdb_atoms, 3)``, ``float32``; else ``None``.
    :ivar pdb_atom_features: Categorical 4-column ``rec_atom_feature_dims`` features
        corresponding to ``pdb_atom_coords`` (mapping element ``'CD' -> 'C'``), shape
        ``(N_pdb_atoms, 4)``, ``int64``; else ``None``.
    :ivar pdb_atom_to_res_index: Parent residue index for each row of
        ``pdb_atom_coords``, shape ``(N_pdb_atoms,)``, ``int64``; else ``None``.
    :ivar is_pocket_cropped: ``True`` when produced by :func:`crop_receptor_to_pocket`
        (signals DiffDock-Pocket receptor graph conventions in
        :func:`diffdock_mlx.featurization.graph.build_receptor_graph`).
    """

    ca_coords: np.ndarray
    original_center: np.ndarray
    residue_features: np.ndarray
    sequence: str
    chain_names: list[str]
    chain_sequences: list[str]
    chain_ids: np.ndarray
    atom_coords: np.ndarray | None = None
    atom_features: np.ndarray | None = None
    atom_to_res_index: np.ndarray | None = None
    hetatm_coords: np.ndarray | None = None
    hetatm_features: np.ndarray | None = None
    pocket_atom_coords: np.ndarray | None = None
    pocket_atom_to_res_index: np.ndarray | None = None
    pdb_atom_coords: np.ndarray | None = None
    pdb_atom_features: np.ndarray | None = None
    pdb_atom_to_res_index: np.ndarray | None = None
    is_pocket_cropped: bool = False

    @property
    def num_residues(self) -> int:
        return int(self.ca_coords.shape[0])

    @property
    def num_atoms(self) -> int:
        return 0 if self.atom_coords is None else int(self.atom_coords.shape[0])

    @property
    def num_hetatm(self) -> int:
        return 0 if self.hetatm_coords is None else int(self.hetatm_coords.shape[0])

    @property
    def all_atoms(self) -> bool:
        return self.atom_coords is not None


def _pick_atom(residue: Any, atom_name: str) -> Any | None:
    """Select an atom matching upstream ProDy default ``altloc=' A'`` behavior.

    For disordered atoms, prefers blank altloc ``' '``, then ``'A'``, then BioPython's
    selected child. For non-disordered atoms, ignores alternate conformations other
    than ``' '`` and ``'A'`` (matching ProDy's ``which_altlocs = ' A'``).
    """
    if atom_name not in residue:
        return None
    atom = residue[atom_name]
    if atom.is_disordered():
        if " " in atom.child_dict:
            return atom.child_dict[" "]
        if "A" in atom.child_dict:
            return atom.child_dict["A"]
        return atom.selected_child
    if atom.get_altloc() not in (" ", "A"):
        return None
    return atom


def _resolve_residue(residue: Any) -> Any | None:
    """Resolve ``DisorderedResidue`` (point-mutation altlocs) to its primary child."""
    if not isinstance(residue, DisorderedResidue):
        return residue

    # Prefer the child whose CA atom has altloc ' ' or 'A' and is a recognized amino acid.
    fallback: Any | None = None
    for child in residue.disordered_get_list():
        resname = child.get_resname().strip()
        if resname not in _PRODY_AMINOACIDS_TO_ONE:
            continue
        if fallback is None:
            fallback = child
        if _pick_atom(child, "CA") is not None:
            return child
    return fallback


def _extract_atom_features_for_residue(
    aa1: str,
    resname: str,
    atom_present_mask: list[bool],
) -> np.ndarray:
    """Build ``(K, 4)`` int64 receptor heavy-atom features for one residue.

    Matches ``.ref/DiffDock/datasets/process_mols.py:get_moad_atom_feats`` verbatim,
    with a clean guard for non-standard amino acids not in ``AA_SHORT_TO_LONG``.
    """
    atomic_num_list = ALLOWABLE_FEATURES["possible_atomic_num_list"]
    res_long = AA_SHORT_TO_LONG.get(aa1, "misc")
    order_key = AA_LONG_TO_SHORT.get(resname, "X")
    res_order = ATOM_ORDER[order_key]

    aa_feat_idx = safe_index(POSSIBLE_AMINO_ACIDS, res_long)
    rows: list[list[int]] = []
    for idx, present in enumerate(atom_present_mask):
        if not present:
            continue
        if aa1 == "-" or aa1 not in AA_SHORT_TO_LONG:
            rows.append(
                [
                    safe_index(POSSIBLE_AMINO_ACIDS, "misc"),
                    safe_index(atomic_num_list, "misc"),
                    safe_index(POSSIBLE_ATOM_TYPE_2, "misc"),
                    safe_index(POSSIBLE_ATOM_TYPE_3, "misc"),
                ]
            )
        elif idx >= len(res_order):
            rows.append(
                [
                    aa_feat_idx,
                    safe_index(atomic_num_list, "misc"),
                    safe_index(POSSIBLE_ATOM_TYPE_2, "misc"),
                    safe_index(POSSIBLE_ATOM_TYPE_3, "misc"),
                ]
            )
        else:
            atom_name = res_order[idx]
            try:
                atomic_num = int(_PERIODIC_TABLE.GetAtomicNumber(atom_name[:1]))
            except (RuntimeError, ValueError):
                atomic_num = -1
            rows.append(
                [
                    aa_feat_idx,
                    safe_index(atomic_num_list, atomic_num),
                    safe_index(POSSIBLE_ATOM_TYPE_2, (atom_name + "*")[:2]),
                    safe_index(POSSIBLE_ATOM_TYPE_3, atom_name),
                ]
            )

    if not rows:
        return np.zeros((0, 4), dtype=np.int64)
    return np.asarray(rows, dtype=np.int64)


def _resolve_atom(atom: Any) -> Any | None:
    """Resolve a BioPython atom or ``DisorderedAtom`` to its primary altloc child.

    Prefers blank altloc ``' '``, then ``'A'``, then BioPython's selected child,
    ignoring non-disordered alternate conformations other than ``' '`` and ``'A'``.

    :param atom: BioPython ``Atom`` or ``DisorderedAtom`` instance.
    :return: Resolved BioPython ``Atom``, or ``None`` if excluded by altloc rules.
    """
    if atom.is_disordered():
        if " " in atom.child_dict:
            return atom.child_dict[" "]
        if "A" in atom.child_dict:
            return atom.child_dict["A"]
        return atom.selected_child
    if atom.get_altloc() not in (" ", "A"):
        return None
    return atom


def _featurize_pdb_atom(atom: Any, resname: str) -> tuple[list[int], int]:
    """Compute 4-column ``rec_atom_feature_dims`` features and atomic number for a BioPython atom.

    Matches ``DiffDock-Pocket/datasets/process_mols.py:get_rec_atom_feat`` and
    ``get_rec_misc_atom_feat`` verbatim, including ``element == 'CD' -> 'C'`` mapping
    and case-normalized periodic-table lookup (e.g. ``'ZN' -> 'Zn'``).

    :param atom: Resolved BioPython ``Atom`` instance.
    :param resname: Stripped parent residue name (e.g. ``'ALA'``, ``'ATP'``, ``'CAD'``).
    :return: Tuple ``(feature_row, atomic_num)`` where ``feature_row`` has length 4 and
        ``atomic_num`` is the integer atomic number (or ``-1`` if unrecognized).
    """
    atom_name = str(atom.get_name()).strip()
    raw_elem = str(getattr(atom, "element", "") or "").strip()
    if not raw_elem:
        alpha = "".join(ch for ch in atom_name if ch.isalpha())
        raw_elem = alpha[:1] if alpha else ""
    if raw_elem.upper() == "CD":
        raw_elem = "C"

    atomic_num = -1
    if raw_elem:
        try:
            atomic_num = int(_PERIODIC_TABLE.GetAtomicNumber(raw_elem.lower().capitalize()))
        except (RuntimeError, ValueError):
            atomic_num = -1

    feat_row = [
        safe_index(POSSIBLE_AMINO_ACIDS, resname),
        safe_index(ALLOWABLE_FEATURES["possible_atomic_num_list"], atomic_num),
        safe_index(POSSIBLE_ATOM_TYPE_2, (atom_name + "*")[:2]),
        safe_index(POSSIBLE_ATOM_TYPE_3, atom_name),
    ]
    return feat_row, atomic_num


def _get_residue_segid(res: Any, ca_atom: Any | None = None) -> str:
    """Return the stripped PDB segment identifier (columns 73–76) for a residue.

    BioPython ``PDBParser`` stores ``segid`` on ``Residue`` (via ``res.segid`` /
    ``res.get_segid()``); ``ca_atom`` is consulted only as a fallback for custom
    objects that attach ``segid`` at the atom level.

    :param res: Resolved BioPython ``Residue`` instance.
    :param ca_atom: Optional resolved C-alpha ``Atom`` fallback.
    :return: Stripped segment identifier string (empty if blank/absent).
    """
    raw_segid = (
        res.get_segid() if hasattr(res, "get_segid") else getattr(res, "segid", "")
    )
    segid = str(raw_segid or "").strip()
    if not segid and ca_atom is not None:
        atom_segid = (
            ca_atom.get_segid()
            if hasattr(ca_atom, "get_segid")
            else getattr(ca_atom, "segid", "")
        )
        segid = str(atom_segid or "").strip()
    return segid


def parse_receptor_pdb(
    pdb_path: str | Path,
    *,
    all_atoms: bool = False,
    center: bool = True,
    include_hetatm: bool = False,
) -> ReceptorData:
    """
    Parse a rigid single- or multi-chain PDB structure via BioPython.

    Extracts C-alpha coordinates, residue features, per-chain sequences in **strict PDB
    file reading order** (mandatory ``v1.1.3`` fix — never sorting chain IDs
    alphabetically), optionally all heavy-atom coordinates/features for all-atom
    models, and optionally non-water ``HETATM`` / cofactor heavy atoms across all
    chains (while keeping ``chain_sequences`` strictly polymer-only so ESM-2 alignment
    is never corrupted).

    :param pdb_path: Path to the receptor ``.pdb`` file.
    :param all_atoms: If ``True``, also extract receptor heavy-atom coordinates,
        4-column ``rec_atom_feature_dims`` features, and ``atom_to_res_index``.
    :param center: If ``True`` (default), subtract ``original_center = mean(ca_coords)``
        from ``ca_coords`` (and ``atom_coords`` / ``hetatm_coords`` when present),
        matching upstream ``utils/inference_utils.py:231-239``.
    :param include_hetatm: If ``True`` (and ``all_atoms=True``), also collect non-water
        (``resname not in {"HOH", "WAT"}``) ``HETATM`` / cofactor heavy atoms across
        all chains (stripping hydrogens via ``atomic_num != 1`` and mapping element
        ``'CD' -> 'C'``) for integration during :func:`crop_receptor_to_pocket`.
    :return: ``ReceptorData`` with origin-centered coordinates and file-ordered chains.
    :raises FileNotFoundError: If ``pdb_path`` does not exist.
    :raises ValueError: If no models or valid protein residues are found in the PDB,
        or if any extracted coordinates contain non-finite values.
    """
    path = Path(pdb_path)
    if not path.is_file():
        raise FileNotFoundError(f"Receptor PDB file does not exist: {path}")

    parser = PDBParser(QUIET=True)
    structure = parser.get_structure("receptor", str(path))
    models = list(structure.get_models())
    if not models:
        raise ValueError(f"No models found in PDB file: {path}")
    model = models[0]

    seq_chars: list[str] = []
    esm_chars_by_chain: list[list[str]] = []
    chain_names: list[str] = []
    current_chain_run_key: tuple[str, str] | None = None
    residue_chain_ids: list[int] = []
    residue_feat_rows: list[int] = []
    ca_coords_list: list[np.ndarray] = []

    atom_coords_chunks: list[np.ndarray] = []
    atom_feats_chunks: list[np.ndarray] = []
    atom_to_res_chunks: list[np.ndarray] = []

    pocket_atom_coords_chunks: list[np.ndarray] = []
    pocket_atom_to_res_chunks: list[np.ndarray] = []

    pdb_atom_coords_chunks: list[np.ndarray] = []
    pdb_atom_feats_chunks: list[np.ndarray] = []
    pdb_atom_to_res_chunks: list[np.ndarray] = []

    hetatm_coords_list: list[np.ndarray] = []
    hetatm_feats_list: list[list[int]] = []

    res_counter = 0
    for chain in model.get_chains():
        chain_residues = list(chain.get_residues())

        # Collect distinct non-empty segids from standard polymer ATOM residues
        # (not H_*) with valid CA atoms. If a chain has exactly one unique ATOM
        # segid, HETATM modified amino acids (e.g. MSE) with a blank segid
        # inherit it so the biological ESM-2 sequence stays unbroken.
        atom_segids: set[str] = set()
        for raw_res in chain_residues:
            res = _resolve_residue(raw_res)
            if res is None or str(res.id[0]).startswith("H_"):
                continue
            resname = res.get_resname().strip()
            if resname not in _PRODY_AMINOACIDS_TO_ONE:
                continue
            ca_atom = _pick_atom(res, "CA")
            if ca_atom is None:
                continue
            res_segid = _get_residue_segid(res, ca_atom)
            if res_segid:
                atom_segids.add(res_segid)
        chain_default_segid = next(iter(atom_segids)) if len(atom_segids) == 1 else ""

        for raw_res in chain_residues:
            res = _resolve_residue(raw_res)
            resname = res.get_resname().strip() if res is not None else ""
            ca_atom = (
                _pick_atom(res, "CA")
                if (res is not None and resname in _PRODY_AMINOACIDS_TO_ONE)
                else None
            )

            if res is None or resname not in _PRODY_AMINOACIDS_TO_ONE or ca_atom is None:
                if include_hetatm and all_atoms:
                    het_res = (
                        raw_res.selected_child
                        if isinstance(raw_res, DisorderedResidue)
                        else raw_res
                    )
                    het_resname = het_res.get_resname().strip()
                    if (
                        str(het_res.id[0]).startswith("H_")
                        and het_resname.upper() not in _WATER_RESNAMES
                    ):
                        for raw_atom in het_res:
                            atom_obj = _resolve_atom(raw_atom)
                            if atom_obj is None:
                                continue
                            feat_row, atomic_num = _featurize_pdb_atom(
                                atom_obj, het_resname
                            )
                            # remove_hs: drop hydrogens (atomic_num == 1 -> col 1 == 0)
                            if atomic_num == 1 or feat_row[1] == 0:
                                continue
                            coord = np.asarray(atom_obj.get_coord(), dtype=np.float32)
                            if not np.all(np.isfinite(coord)):
                                raise ValueError(
                                    f"Non-finite HETATM coordinates found in {path}"
                                )
                            hetatm_coords_list.append(coord)
                            hetatm_feats_list.append(feat_row)
                continue

            aa1 = _PRODY_AMINOACIDS_TO_ONE[resname]
            seq_chars.append(aa1)

            segid = _get_residue_segid(res, ca_atom)
            if not segid and chain_default_segid and str(res.id[0]).startswith("H_"):
                segid = chain_default_segid
            chain_key = f"{segid}{chain.id}"
            run_key = (str(chain.id), segid)
            if run_key != current_chain_run_key:
                current_chain_run_key = run_key
                chain_names.append(chain_key)
                esm_chars_by_chain.append([])

            c_idx = len(chain_names) - 1
            residue_chain_ids.append(c_idx)

            # Match upstream `datasets/parse_chi.py:get_onehot_sequence` -> unknown -> 'G' (7).
            esm_aa = AA_IDX_TO_SHORT[AA_SHORT_TO_IDX.get(aa1, 7)]
            esm_chars_by_chain[c_idx].append(esm_aa)

            # Match upstream `datasets/process_mols.py:194-196`.
            res_long = AA_SHORT_TO_LONG.get(aa1, "misc")
            residue_feat_rows.append(safe_index(POSSIBLE_AMINO_ACIDS, res_long))

            ca_coord = np.asarray(ca_atom.get_coord(), dtype=np.float32)
            ca_coords_list.append(ca_coord)

            if all_atoms:
                # 1. Canonical DiffDock-L ProDy ATOM_ORDER heavy atoms (100% blind-mode parity).
                order_key = AA_LONG_TO_SHORT.get(resname, "X")
                res_atom_names = ATOM_ORDER[order_key]
                present_mask: list[bool] = []
                res_atom_coords: list[np.ndarray] = []
                for atom_name in res_atom_names:
                    atom_obj = _pick_atom(res, atom_name)
                    if atom_obj is not None:
                        present_mask.append(True)
                        res_atom_coords.append(
                            np.asarray(atom_obj.get_coord(), dtype=np.float32)
                        )
                    else:
                        present_mask.append(False)

                if res_atom_coords:
                    coords_arr = np.stack(res_atom_coords, axis=0).astype(np.float32)
                    feats_arr = _extract_atom_features_for_residue(
                        aa1, resname, present_mask
                    )
                    assert coords_arr.shape[0] == feats_arr.shape[0]
                    atom_coords_chunks.append(coords_arr)
                    atom_feats_chunks.append(feats_arr)
                    atom_to_res_chunks.append(
                        np.full((coords_arr.shape[0],), res_counter, dtype=np.int64)
                    )

                # 2. Full PDB residue atoms (for DiffDock-Pocket PocketSelector & PDB atom order).
                res_all_coords: list[np.ndarray] = []
                res_pdb_heavy_coords: list[np.ndarray] = []
                res_pdb_heavy_feats: list[list[int]] = []
                for raw_atom in res:
                    atom_obj = _resolve_atom(raw_atom)
                    if atom_obj is None:
                        continue
                    coord = np.asarray(atom_obj.get_coord(), dtype=np.float32)
                    res_all_coords.append(coord)
                    feat_row, atomic_num = _featurize_pdb_atom(atom_obj, resname)
                    if atomic_num != 1 and feat_row[1] != 0:
                        res_pdb_heavy_coords.append(coord)
                        res_pdb_heavy_feats.append(feat_row)

                if res_all_coords:
                    all_arr = np.stack(res_all_coords, axis=0).astype(np.float32)
                    pocket_atom_coords_chunks.append(all_arr)
                    pocket_atom_to_res_chunks.append(
                        np.full((all_arr.shape[0],), res_counter, dtype=np.int64)
                    )
                if res_pdb_heavy_coords:
                    pdb_coords_arr = np.stack(res_pdb_heavy_coords, axis=0).astype(
                        np.float32
                    )
                    pdb_feats_arr = np.asarray(res_pdb_heavy_feats, dtype=np.int64)
                    pdb_atom_coords_chunks.append(pdb_coords_arr)
                    pdb_atom_feats_chunks.append(pdb_feats_arr)
                    pdb_atom_to_res_chunks.append(
                        np.full(
                            (pdb_coords_arr.shape[0],), res_counter, dtype=np.int64
                        )
                    )

            res_counter += 1

    if res_counter == 0:
        raise ValueError(f"No valid protein residues with CA atoms found in {path}")

    raw_ca_coords = np.stack(ca_coords_list, axis=0).astype(np.float32)
    if not np.all(np.isfinite(raw_ca_coords)):
        raise ValueError(f"Non-finite CA coordinates found in {path}")

    if center:
        original_center = np.mean(raw_ca_coords, axis=0, keepdims=True).astype(np.float32)
        ca_coords = (raw_ca_coords - original_center).astype(np.float32)
    else:
        original_center = np.zeros((1, 3), dtype=np.float32)
        ca_coords = raw_ca_coords

    residue_features = np.asarray(residue_feat_rows, dtype=np.int64).reshape(-1, 1)
    chain_ids = np.asarray(residue_chain_ids, dtype=np.int64)
    chain_sequences = ["".join(chars) for chars in esm_chars_by_chain]

    hetatm_coords: np.ndarray | None = None
    hetatm_features: np.ndarray | None = None
    pocket_atom_coords: np.ndarray | None = None
    pocket_atom_to_res_index: np.ndarray | None = None
    pdb_atom_coords: np.ndarray | None = None
    pdb_atom_features: np.ndarray | None = None
    pdb_atom_to_res_index: np.ndarray | None = None

    if all_atoms:
        if atom_coords_chunks:
            raw_atom_coords = np.concatenate(atom_coords_chunks, axis=0).astype(np.float32)
            atom_coords = (raw_atom_coords - original_center).astype(np.float32)
            if not np.all(np.isfinite(atom_coords)):
                raise ValueError(
                    f"Non-finite receptor atom coordinates found in {path}"
                )
            atom_features = np.concatenate(atom_feats_chunks, axis=0).astype(np.int64)
            atom_to_res_index = np.concatenate(atom_to_res_chunks, axis=0).astype(np.int64)
        else:
            atom_coords = np.zeros((0, 3), dtype=np.float32)
            atom_features = np.zeros((0, 4), dtype=np.int64)
            atom_to_res_index = np.zeros((0,), dtype=np.int64)

        if pocket_atom_coords_chunks:
            raw_pocket_atoms = np.concatenate(pocket_atom_coords_chunks, axis=0).astype(
                np.float32
            )
            pocket_atom_coords = (raw_pocket_atoms - original_center).astype(np.float32)
            if not np.all(np.isfinite(pocket_atom_coords)):
                raise ValueError(
                    f"Non-finite receptor atom coordinates found in {path}"
                )
            pocket_atom_to_res_index = np.concatenate(
                pocket_atom_to_res_chunks, axis=0
            ).astype(np.int64)
        else:
            pocket_atom_coords = np.zeros((0, 3), dtype=np.float32)
            pocket_atom_to_res_index = np.zeros((0,), dtype=np.int64)

        if pdb_atom_coords_chunks:
            raw_pdb_atoms = np.concatenate(pdb_atom_coords_chunks, axis=0).astype(
                np.float32
            )
            pdb_atom_coords = (raw_pdb_atoms - original_center).astype(np.float32)
            if not np.all(np.isfinite(pdb_atom_coords)):
                raise ValueError(
                    f"Non-finite receptor atom coordinates found in {path}"
                )
            pdb_atom_features = np.concatenate(pdb_atom_feats_chunks, axis=0).astype(
                np.int64
            )
            pdb_atom_to_res_index = np.concatenate(
                pdb_atom_to_res_chunks, axis=0
            ).astype(np.int64)
        else:
            pdb_atom_coords = np.zeros((0, 3), dtype=np.float32)
            pdb_atom_features = np.zeros((0, 4), dtype=np.int64)
            pdb_atom_to_res_index = np.zeros((0,), dtype=np.int64)

        if include_hetatm:
            if hetatm_coords_list:
                raw_hetatm_coords = np.stack(hetatm_coords_list, axis=0).astype(
                    np.float32
                )
                hetatm_coords = (raw_hetatm_coords - original_center).astype(np.float32)
                hetatm_features = np.asarray(hetatm_feats_list, dtype=np.int64)
            else:
                hetatm_coords = np.zeros((0, 3), dtype=np.float32)
                hetatm_features = np.zeros((0, 4), dtype=np.int64)
    else:
        atom_coords = None
        atom_features = None
        atom_to_res_index = None

    return ReceptorData(
        ca_coords=ca_coords,
        original_center=original_center,
        residue_features=residue_features,
        sequence="".join(seq_chars),
        chain_names=chain_names,
        chain_sequences=chain_sequences,
        chain_ids=chain_ids,
        atom_coords=atom_coords,
        atom_features=atom_features,
        atom_to_res_index=atom_to_res_index,
        hetatm_coords=hetatm_coords,
        hetatm_features=hetatm_features,
        pocket_atom_coords=pocket_atom_coords,
        pocket_atom_to_res_index=pocket_atom_to_res_index,
        pdb_atom_coords=pdb_atom_coords,
        pdb_atom_features=pdb_atom_features,
        pdb_atom_to_res_index=pdb_atom_to_res_index,
        is_pocket_cropped=False,
    )


def extract_ref_ligand_xyz(ref_ligand: Path | str) -> np.ndarray:
    """
    Load a 3D reference ligand file and return heavy-atom XYZ coordinates.

    Supports ``.sdf``, ``.mol2``, ``.pdb``, and ``.pdbqt`` via
    :func:`diffdock_mlx.featurization.ligand.read_molecule`. Validates that the
    molecule contains a non-empty, finite, genuinely 3D conformer (failing fast on
    missing, empty, or 2D conformers), strips hydrogens, and returns ``(N_heavy, 3)``
    ``float32`` coordinates in Ångströms.

    :param ref_ligand: Path to the reference ligand structure file.
    :return: Heavy-atom 3D coordinates of shape ``(N_heavy, 3)``, ``float32``.
    :raises FileNotFoundError: If ``ref_ligand`` does not exist.
    :raises ValueError: If RDKit fails to parse the file, if no conformer is present,
        if the conformer is 2D or degenerate/non-finite, or if no heavy atoms remain
        after stripping hydrogens.
    """
    try:
        mol = read_molecule(ref_ligand, sanitize=True, remove_hs=False)
    except FileNotFoundError:
        raise
    except ValueError:
        # Retry without strict RDKit sanitization for unusual crystal ligands
        # (only 3D heavy-atom XYZ coordinates are needed for pocket definition).
        mol = read_molecule(ref_ligand, sanitize=False, remove_hs=False)

    if mol.GetNumConformers() == 0:
        raise ValueError(
            f"Reference ligand has no conformer (expected 3D coordinates): {ref_ligand}"
        )

    conf = mol.GetConformer()
    if not conf.Is3D():
        raise ValueError(
            f"Reference ligand conformer is 2D rather than 3D: {ref_ligand}"
        )

    try:
        mol_no_h = Chem.RemoveAllHs(mol, sanitize=False)
    except (RuntimeError, ValueError):
        mol_no_h = mol

    if mol_no_h.GetNumConformers() == 0:
        raise ValueError(
            f"Reference ligand lost conformer after hydrogen removal: {ref_ligand}"
        )

    conf_no_h = mol_no_h.GetConformer()
    all_pos = np.asarray(conf_no_h.GetPositions(), dtype=np.float32)
    heavy_indices = [
        atom.GetIdx() for atom in mol_no_h.GetAtoms() if atom.GetAtomicNum() != 1
    ]
    if not heavy_indices:
        raise ValueError(
            f"Reference ligand contains 0 heavy atoms after stripping hydrogens: {ref_ligand}"
        )

    coords = all_pos[np.asarray(heavy_indices, dtype=np.int64)].astype(np.float32)
    if coords.ndim != 2 or coords.shape[1] != 3:
        raise ValueError(
            f"Unexpected reference ligand coordinate shape {coords.shape}: {ref_ligand}"
        )
    if not np.all(np.isfinite(coords)):
        raise ValueError(
            f"Reference ligand contains non-finite coordinates: {ref_ligand}"
        )
    if coords.shape[0] > 1:
        if np.all(np.abs(coords[:, 2]) < 1e-6):
            raise ValueError(
                f"Reference ligand has flat z=0 (2D) coordinates: {ref_ligand}"
            )
        if float(np.max(np.ptp(coords, axis=0))) < 1e-6:
            raise ValueError(
                f"Reference ligand coordinates are degenerate (all atoms coincident): {ref_ligand}"
            )

    return coords


def resolve_pocket_center(
    ref_ligand: Path | str | np.ndarray | None = None,
    pocket_center: Sequence[float] | np.ndarray | None = None,
    receptor: ReceptorData | np.ndarray | None = None,
    pocket_cutoff: float = 5.0,
    *,
    ligand_coords: np.ndarray | None = None,
    pocket_radius: float | None = None,
) -> tuple[np.ndarray, float]:
    """
    Resolve raw binding-pocket center ``(3,)`` and radius matching ``DiffDock-Pocket``.

    Supports both upstream pocket-definition modes:

    - **Mode A (primary, ``ref_ligand`` provided, ``pocket_center is None``):**
      Finds receptor C-alpha atoms within ``pocket_cutoff`` (default ``5.0 Å``) of any
      reference-ligand heavy atom (falling back to the single closest C-alpha if none
      lie within ``pocket_cutoff``), sets ``pocket_center_raw`` to their mean, and sets
      ``radius = max(||lig_xyz - pocket_center_raw||_2)`` (matching
      ``DiffDock-Pocket/datasets/pdbbind.py:_calculate_binding_pocket``).
    - **Mode B (secondary, explicit ``pocket_center=(x, y, z)`` provided):**
      Validates the finite 3-float coordinate center and determines ``radius`` from
      ``pocket_radius`` if passed explicitly, else from ``ligand_coords`` or
      ``ref_ligand`` via ``max(||lig_xyz - mean(lig_xyz)||_2)`` (matching
      ``DiffDock-Pocket/datasets/pdbbind.py:586-590``), else ``0.0``.

    :param ref_ligand: Path to a 3D reference ligand file (``.sdf``/``.mol2``/``.pdb``/
        ``.pdbqt``) or pre-extracted ``(N_heavy, 3)`` heavy-atom coordinates.
    :param pocket_center: Optional explicit 3D pocket center ``(x, y, z)`` in raw PDB
        Ångströms (Mode B).
    :param receptor: Full receptor (``ReceptorData``, centered or uncentered) or raw
        ``(N_res, 3)`` C-alpha coordinates. Required in Mode A.
    :param pocket_cutoff: Distance cutoff in Ångströms for Mode A pocket C-alpha
        selection (default ``5.0``).
    :param ligand_coords: Optional ``(N_lig, 3)`` ligand heavy-atom coordinates used in
        Mode B to compute the ligand circumradius around its own centroid when
        ``pocket_radius`` is not provided.
    :param pocket_radius: Optional explicit pocket radius in Ångströms (Mode B override).
    :return: Tuple ``(pocket_center_raw, pocket_radius)`` where ``pocket_center_raw``
        has shape ``(3,)`` (``float32``) in raw PDB coordinates and ``pocket_radius`` is
        a non-negative ``float`` in Ångströms.
    :raises FileNotFoundError: If ``ref_ligand`` is a path that does not exist.
    :raises ValueError: If inputs are missing, malformed, non-finite, or invalid.
    """
    if ref_ligand is None and pocket_center is None:
        raise ValueError(
            "Either ref_ligand or pocket_center must be provided to resolve pocket center."
        )

    cutoff_val = float(pocket_cutoff)
    if not np.isfinite(cutoff_val) or cutoff_val <= 0.0:
        raise ValueError(
            f"pocket_cutoff must be a positive finite float, got {pocket_cutoff!r}"
        )

    def _as_lig_xyz(src: Path | str | np.ndarray) -> np.ndarray:
        if isinstance(src, (str, Path)):
            return extract_ref_ligand_xyz(src)
        arr = np.asarray(src, dtype=np.float32)
        if arr.ndim != 2 or arr.shape[1] != 3 or arr.shape[0] == 0:
            raise ValueError(
                f"Expected ligand coordinates of shape (N, 3) with N > 0, got {arr.shape}"
            )
        if not np.all(np.isfinite(arr)):
            raise ValueError("Ligand coordinates contain non-finite values.")
        return arr

    # Mode B: explicit pocket_center=(x, y, z)
    if pocket_center is not None:
        center_raw = np.asarray(pocket_center, dtype=np.float32).reshape(-1)
        if center_raw.shape != (3,) or not np.all(np.isfinite(center_raw)):
            raise ValueError(
                f"pocket_center must be 3 finite floats (x, y, z), got {pocket_center!r}"
            )
        if pocket_radius is not None:
            r_val = float(pocket_radius)
            if not np.isfinite(r_val) or r_val < 0.0:
                raise ValueError(
                    f"pocket_radius must be a non-negative finite float, got {pocket_radius!r}"
                )
            return center_raw, r_val

        lig_src = ligand_coords if ligand_coords is not None else ref_ligand
        if lig_src is not None:
            lig_xyz = _as_lig_xyz(lig_src)
            mol_center = np.mean(lig_xyz, axis=0, keepdims=True).astype(np.float32)
            radius = float(
                np.max(
                    np.linalg.norm(lig_xyz - mol_center, axis=1).astype(np.float32)
                )
            )
            return center_raw, radius

        return center_raw, 0.0

    # Mode A: reference ligand + receptor CAs
    assert ref_ligand is not None
    if receptor is None:
        raise ValueError(
            "receptor is required when resolving pocket center from ref_ligand (Mode A)."
        )

    lig_xyz = _as_lig_xyz(ref_ligand)

    if isinstance(receptor, ReceptorData):
        orig_center = np.asarray(receptor.original_center, dtype=np.float32).reshape(1, 3)
        rec_ca_raw = (
            np.asarray(receptor.ca_coords, dtype=np.float32) + orig_center
        ).astype(np.float32)
    else:
        rec_ca_raw = np.asarray(receptor, dtype=np.float32)

    if rec_ca_raw.ndim != 2 or rec_ca_raw.shape[1] != 3 or rec_ca_raw.shape[0] == 0:
        raise ValueError(
            f"Expected receptor CA coordinates of shape (N_res, 3) with N_res > 0, "
            f"got {rec_ca_raw.shape}"
        )
    if not np.all(np.isfinite(rec_ca_raw)):
        raise ValueError("Receptor CA coordinates contain non-finite values.")

    dists = cdist(rec_ca_raw, lig_xyz).astype(np.float32)
    label = np.any(dists < np.float32(cutoff_val), axis=1)
    if np.any(label):
        center_raw = np.mean(rec_ca_raw[label], axis=0).astype(np.float32)
    else:
        closest_idx = int(np.argmin(np.min(dists, axis=1)))
        center_raw = rec_ca_raw[closest_idx].astype(np.float32)

    radius = float(
        np.max(
            np.linalg.norm(lig_xyz - center_raw[None, :], axis=1).astype(np.float32)
        )
    )
    return center_raw, radius


def crop_receptor_to_pocket(
    receptor: ReceptorData,
    esm_embeddings: np.ndarray,
    pocket_center_raw: np.ndarray | Sequence[float],
    pocket_radius: float,
    pocket_buffer: float = 10.0,
    hetatm_cutoff: float = 10.0,
) -> tuple[ReceptorData, np.ndarray]:
    """
    Crop a full receptor and its full-chain ESM-2 embeddings to a binding pocket.

    Matches upstream ``DiffDock-Pocket`` ``PocketSelector`` + ``extract_receptor_structure``
    + ``get_fullrec_graph`` + ``PDBBind.center_complex``:

    1. Retains every polymer residue having at least one atom within
       ``pocket_radius + pocket_buffer`` Å of ``pocket_center_raw`` (using full PDB
       residue atoms when parsed via :func:`parse_receptor_pdb` with ``all_atoms=True``,
       falling back to ``atom_coords`` or ``ca_coords`` for synthetic receptors).
    2. Slices ``esm_embeddings[keep_res]`` to match the kept residues 1-to-1.
    3. Slices and relabels ``atom_coords`` / ``atom_features`` / ``atom_to_res_index``
       (using PDB heavy-atom ordering when available from :func:`parse_receptor_pdb`).
    4. Appends any non-water ``HETATM`` / cofactor heavy atoms from
       ``receptor.hetatm_coords`` lying within ``< hetatm_cutoff`` Å (default ``10.0 Å``)
       of the kept C-alpha atoms directly onto the ``atom`` nodes, mapping each to its
       nearest kept C-alpha residue index.
    5. Centers all cropped receptor coordinates directly at ``pocket_center_raw``
       (setting ``original_center = pocket_center_raw.reshape(1, 3)``, **not**
       ``mean(kept_ca)``).

    :param receptor: Full-length ``ReceptorData`` (centered or uncentered).
    :param esm_embeddings: Full-length receptor ESM-2 embeddings aligned 1-to-1 with
        ``receptor`` residues, shape ``(N_res, D)``.
    :param pocket_center_raw: Raw (uncentered) 3D pocket center ``(x, y, z)`` in
        Ångströms.
    :param pocket_radius: Pocket radius in Ångströms (e.g. from
        :func:`resolve_pocket_center`).
    :param pocket_buffer: Spatial buffer added to ``pocket_radius`` in Ångströms
        (default ``10.0``).
    :param hetatm_cutoff: Maximum distance in Ångströms from kept C-alpha atoms for
        retaining ``HETATM`` / cofactor heavy atoms (default ``10.0``).
    :return: Tuple ``(cropped_receptor, cropped_esm_embeddings)`` where
        ``cropped_receptor`` is centered at ``pocket_center_raw`` with
        ``is_pocket_cropped=True``.
    :raises ValueError: If inputs are malformed, non-finite, misaligned with
        ``receptor.num_residues``, or if 0 residues fall inside the pocket sphere.
    """
    center_raw = np.asarray(pocket_center_raw, dtype=np.float32).reshape(-1)
    if center_raw.shape != (3,) or not np.all(np.isfinite(center_raw)):
        raise ValueError(
            f"pocket_center_raw must be 3 finite floats, got {pocket_center_raw!r}"
        )

    r_val = float(pocket_radius)
    buf_val = float(pocket_buffer)
    het_cut = float(hetatm_cutoff)
    if not np.isfinite(r_val) or r_val < 0.0:
        raise ValueError(f"pocket_radius must be finite and >= 0, got {pocket_radius!r}")
    if not np.isfinite(buf_val) or buf_val < 0.0:
        raise ValueError(f"pocket_buffer must be finite and >= 0, got {pocket_buffer!r}")
    if not np.isfinite(het_cut) or het_cut < 0.0:
        raise ValueError(f"hetatm_cutoff must be finite and >= 0, got {hetatm_cutoff!r}")

    esm_arr = np.asarray(esm_embeddings)
    if esm_arr.ndim != 2 or esm_arr.shape[0] != receptor.num_residues:
        raise ValueError(
            f"esm_embeddings shape {esm_arr.shape} does not match "
            f"receptor.num_residues={receptor.num_residues}"
        )

    cutoff = float(np.float32(r_val) + np.float32(buf_val))
    orig_center = np.asarray(receptor.original_center, dtype=np.float32).reshape(1, 3)
    raw_ca = (np.asarray(receptor.ca_coords, dtype=np.float32) + orig_center).astype(
        np.float32
    )

    if (
        receptor.pocket_atom_coords is not None
        and receptor.pocket_atom_to_res_index is not None
        and receptor.pocket_atom_coords.shape[0] > 0
    ):
        raw_sel = (receptor.pocket_atom_coords + orig_center).astype(np.float32)
        sel_to_res = receptor.pocket_atom_to_res_index
        dists = np.linalg.norm(raw_sel - center_raw[None, :], axis=1)
        keep_res = np.zeros((receptor.num_residues,), dtype=bool)
        atom_within = dists < cutoff
        if np.any(atom_within):
            keep_res[sel_to_res[atom_within]] = True
    elif (
        receptor.atom_coords is not None
        and receptor.atom_to_res_index is not None
        and receptor.atom_coords.shape[0] > 0
    ):
        raw_sel = (receptor.atom_coords + orig_center).astype(np.float32)
        sel_to_res = receptor.atom_to_res_index
        dists = np.linalg.norm(raw_sel - center_raw[None, :], axis=1)
        keep_res = np.zeros((receptor.num_residues,), dtype=bool)
        atom_within = dists < cutoff
        if np.any(atom_within):
            keep_res[sel_to_res[atom_within]] = True
    else:
        dists = np.linalg.norm(raw_ca - center_raw[None, :], axis=1)
        keep_res = dists < cutoff

    num_kept = int(np.sum(keep_res))
    if num_kept == 0:
        raise ValueError(
            f"Pocket crop retained 0 receptor residues within {cutoff:.2f} Å "
            f"of pocket center {center_raw.tolist()}"
        )

    new_center = center_raw.reshape(1, 3).astype(np.float32)
    kept_raw_ca = raw_ca[keep_res]
    cropped_ca = (kept_raw_ca - new_center).astype(np.float32)
    cropped_res_feats = receptor.residue_features[keep_res].copy()
    cropped_esm = esm_arr[keep_res].copy()

    kept_indices = np.nonzero(keep_res)[0]
    cropped_sequence = "".join(receptor.sequence[int(i)] for i in kept_indices)

    # Preserve strict PDB file chain order across kept residues.
    has_aligned_chain_seqs = (
        len(receptor.chain_sequences) == len(receptor.chain_names)
        and sum(len(s) for s in receptor.chain_sequences) == receptor.num_residues
    )
    if has_aligned_chain_seqs:
        chain_cursors = [0] * len(receptor.chain_names)
        orig_esm_chars: list[str] = []
        for old_cid in receptor.chain_ids.tolist():
            pos_in_chain = chain_cursors[old_cid]
            orig_esm_chars.append(receptor.chain_sequences[old_cid][pos_in_chain])
            chain_cursors[old_cid] = pos_in_chain + 1
    else:
        orig_esm_chars = list(receptor.sequence)

    kept_old_cids: list[int] = []
    old_to_new_cid: dict[int, int] = {}
    cropped_chain_chars: list[list[str]] = []
    cropped_chain_id_list: list[int] = []
    for r_idx in kept_indices.tolist():
        old_cid = int(receptor.chain_ids[r_idx])
        if old_cid not in old_to_new_cid:
            old_to_new_cid[old_cid] = len(kept_old_cids)
            kept_old_cids.append(old_cid)
            cropped_chain_chars.append([])
        new_cid = old_to_new_cid[old_cid]
        cropped_chain_id_list.append(new_cid)
        cropped_chain_chars[new_cid].append(orig_esm_chars[r_idx])

    cropped_chain_names = [receptor.chain_names[c] for c in kept_old_cids]
    cropped_chain_sequences = ["".join(chars) for chars in cropped_chain_chars]
    cropped_chain_ids = np.asarray(cropped_chain_id_list, dtype=np.int64)

    cropped_atom_coords: np.ndarray | None = None
    cropped_atom_features: np.ndarray | None = None
    cropped_atom_to_res: np.ndarray | None = None

    if receptor.all_atoms:
        if (
            receptor.pdb_atom_coords is not None
            and receptor.pdb_atom_features is not None
            and receptor.pdb_atom_to_res_index is not None
        ):
            src_atom_coords = receptor.pdb_atom_coords
            src_atom_features = receptor.pdb_atom_features
            src_atom_to_res = receptor.pdb_atom_to_res_index
        else:
            assert receptor.atom_coords is not None
            assert receptor.atom_features is not None
            assert receptor.atom_to_res_index is not None
            src_atom_coords = receptor.atom_coords
            src_atom_features = receptor.atom_features
            src_atom_to_res = receptor.atom_to_res_index

        raw_atoms = (src_atom_coords + orig_center).astype(np.float32)
        keep_atoms = keep_res[src_atom_to_res]
        res_remap = np.cumsum(keep_res.astype(np.int64)) - 1

        kept_raw_atoms = raw_atoms[keep_atoms]
        kept_atom_feats = src_atom_features[keep_atoms]
        kept_atom_to_res = res_remap[src_atom_to_res[keep_atoms]]

        # Append near-pocket HETATM / cofactor heavy atoms (< hetatm_cutoff to kept CAs).
        if (
            receptor.hetatm_coords is not None
            and receptor.hetatm_features is not None
            and receptor.hetatm_coords.shape[0] > 0
        ):
            raw_het = (receptor.hetatm_coords + orig_center).astype(np.float32)
            het_feats = receptor.hetatm_features
            # Defensively enforce remove_hs (atomic_num != 1 -> col 1 != 0)
            not_h = het_feats[:, 1] != 0
            raw_het = raw_het[not_h]
            het_feats = het_feats[not_h]

            if raw_het.shape[0] > 0:
                het_ca_dists = cdist(raw_het, kept_raw_ca)
                het_keep = np.min(het_ca_dists, axis=1) < het_cut
                if np.any(het_keep):
                    kept_raw_het = raw_het[het_keep]
                    kept_het_feats = het_feats[het_keep]
                    closest_ca = np.argmin(het_ca_dists[het_keep], axis=1).astype(
                        np.int64
                    )
                    kept_raw_atoms = np.concatenate(
                        [kept_raw_atoms, kept_raw_het], axis=0
                    ).astype(np.float32)
                    kept_atom_feats = np.concatenate(
                        [kept_atom_feats, kept_het_feats], axis=0
                    ).astype(np.int64)
                    kept_atom_to_res = np.concatenate(
                        [kept_atom_to_res, closest_ca], axis=0
                    ).astype(np.int64)

        cropped_atom_coords = (kept_raw_atoms - new_center).astype(np.float32)
        cropped_atom_features = kept_atom_feats.astype(np.int64, copy=True)
        cropped_atom_to_res = kept_atom_to_res.astype(np.int64, copy=True)

    cropped_receptor = ReceptorData(
        ca_coords=cropped_ca,
        original_center=new_center,
        residue_features=cropped_res_feats,
        sequence=cropped_sequence,
        chain_names=cropped_chain_names,
        chain_sequences=cropped_chain_sequences,
        chain_ids=cropped_chain_ids,
        atom_coords=cropped_atom_coords,
        atom_features=cropped_atom_features,
        atom_to_res_index=cropped_atom_to_res,
        hetatm_coords=None,
        hetatm_features=None,
        pocket_atom_coords=None,
        pocket_atom_to_res_index=None,
        pdb_atom_coords=None,
        pdb_atom_features=None,
        pdb_atom_to_res_index=None,
        is_pocket_cropped=True,
    )
    return cropped_receptor, cropped_esm


__all__ = [
    "AA_IDX_TO_SHORT",
    "AA_LONG_TO_SHORT",
    "AA_NAME_TO_IDX",
    "AA_SHORT_TO_IDX",
    "AA_SHORT_TO_LONG",
    "ATOM_ORDER",
    "POSSIBLE_AMINO_ACIDS",
    "POSSIBLE_ATOM_TYPE_2",
    "POSSIBLE_ATOM_TYPE_3",
    "REC_ATOM_FEATURE_DIMS",
    "REC_RESIDUE_FEATURE_DIMS",
    "THREE_TO_ONE",
    "ReceptorData",
    "crop_receptor_to_pocket",
    "extract_ref_ligand_xyz",
    "parse_receptor_pdb",
    "resolve_pocket_center",
]
