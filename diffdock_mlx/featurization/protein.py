"""Rigid single- and multi-chain protein PDB parsing and featurization.

Pure-BioPython / NumPy implementation (zero PyTorch, zero ProDy) matching upstream
``gcorso/DiffDock`` (``v1.1.3``) ``datasets/process_mols.py``, ``datasets/constants.py``,
and ``datasets/parse_chi.py`` verbatim on C-alpha coordinates, heavy-atom coordinates,
residue sequences, ``rec_residue_feature_dims``, and ``rec_atom_feature_dims``, while
enforcing the mandatory ``v1.1.3`` strict PDB file chain-order fix (never sorting
chain IDs alphabetically independently from coordinates).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from Bio.PDB import PDBParser
from Bio.PDB.Residue import DisorderedResidue
from rdkit.Chem import GetPeriodicTable

from diffdock_mlx.featurization.ligand import ALLOWABLE_FEATURES, safe_index

_PERIODIC_TABLE = GetPeriodicTable()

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

    @property
    def num_residues(self) -> int:
        return int(self.ca_coords.shape[0])

    @property
    def num_atoms(self) -> int:
        return 0 if self.atom_coords is None else int(self.atom_coords.shape[0])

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


def parse_receptor_pdb(
    pdb_path: str | Path,
    *,
    all_atoms: bool = False,
    center: bool = True,
) -> ReceptorData:
    """
    Parse a rigid single- or multi-chain PDB structure via BioPython.

    Extracts C-alpha coordinates, residue features, per-chain sequences in **strict PDB
    file reading order** (mandatory ``v1.1.3`` fix — never sorting chain IDs
    alphabetically), and optionally all heavy-atom coordinates/features for the
    all-atom confidence model.

    :param pdb_path: Path to the receptor ``.pdb`` file.
    :param all_atoms: If ``True``, also extract receptor heavy-atom coordinates,
        4-column ``rec_atom_feature_dims`` features, and ``atom_to_res_index``.
    :param center: If ``True`` (default), subtract ``original_center = mean(ca_coords)``
        from ``ca_coords`` (and ``atom_coords`` when ``all_atoms=True``), matching
        upstream ``utils/inference_utils.py:231-239``.
    :return: ``ReceptorData`` with origin-centered coordinates and file-ordered chains.
    :raises FileNotFoundError: If ``pdb_path`` does not exist.
    :raises ValueError: If no models or valid protein residues are found in the PDB.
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
    chain_key_to_idx: dict[str, int] = {}
    residue_chain_ids: list[int] = []
    residue_feat_rows: list[int] = []
    ca_coords_list: list[np.ndarray] = []

    atom_coords_chunks: list[np.ndarray] = []
    atom_feats_chunks: list[np.ndarray] = []
    atom_to_res_chunks: list[np.ndarray] = []

    res_counter = 0
    for chain in model.get_chains():
        for raw_res in chain.get_residues():
            res = _resolve_residue(raw_res)
            if res is None:
                continue

            resname = res.get_resname().strip()
            if resname not in _PRODY_AMINOACIDS_TO_ONE:
                continue

            ca_atom = _pick_atom(res, "CA")
            if ca_atom is None:
                continue

            aa1 = _PRODY_AMINOACIDS_TO_ONE[resname]
            seq_chars.append(aa1)

            segid = str(getattr(res, "segid", "")).strip()
            chain_key = f"{segid}{chain.id}"
            if chain_key not in chain_key_to_idx:
                chain_key_to_idx[chain_key] = len(chain_names)
                chain_names.append(chain_key)
                esm_chars_by_chain.append([])

            c_idx = chain_key_to_idx[chain_key]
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

    if all_atoms:
        if atom_coords_chunks:
            raw_atom_coords = np.concatenate(atom_coords_chunks, axis=0).astype(np.float32)
            atom_coords = (raw_atom_coords - original_center).astype(np.float32)
            atom_features = np.concatenate(atom_feats_chunks, axis=0).astype(np.int64)
            atom_to_res_index = np.concatenate(atom_to_res_chunks, axis=0).astype(np.int64)
        else:
            atom_coords = np.zeros((0, 3), dtype=np.float32)
            atom_features = np.zeros((0, 4), dtype=np.int64)
            atom_to_res_index = np.zeros((0,), dtype=np.int64)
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
    )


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
    "parse_receptor_pdb",
]
