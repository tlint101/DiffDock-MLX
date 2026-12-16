"""Ligand conformer preparation, atom/bond featurization, and rotatable bond masks.

Pure-RDKit / NumPy implementation matching upstream ``gcorso/DiffDock`` (``v1.1.3``)
``datasets/process_mols.py`` and ``utils/torsion.py`` verbatim, with zero PyTorch or
NetworkX dependencies and the mandatory ``v1.1.2`` hydrogen-stripping fix
(``Chem.RemoveAllHs`` before rotatable-bond mask construction).
"""

from __future__ import annotations

import logging
from collections import deque
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from rdkit import Chem, RDLogger
from rdkit.Chem import AllChem, GetPeriodicTable
from rdkit.Chem.rdchem import BondType as BT

from diffdock_mlx.config import SUPPORTED_LIGAND_SUFFIXES

# Suppress noisy RDKit C++ diagnostics during sanitization/embedding while still
# surfacing explicit Python exceptions on failures.
RDLogger.DisableLog("rdApp.*")
_logger = logging.getLogger(__name__)
_PERIODIC_TABLE = GetPeriodicTable()
_PDBQT_SKIP_RECORDS: frozenset[str] = frozenset(
    {"ROOT", "ENDROOT", "BRANCH", "ENDBRANCH", "TORSDOF", "REMARK"}
)
_AUTODOCK_ATOM_TYPE_TO_ELEMENT: dict[str, str] = {
    "A": "C",
    "CL": "Cl",
    "BR": "Br",
    "OA": "O",
    "NA": "N",
    "SA": "S",
    "HD": "H",
    "NS": "N",
    "OS": "O",
    "HS": "H",
}

# Verbatim categorical atom feature tables from upstream gcorso/DiffDock (datasets/process_mols.py).
ALLOWABLE_FEATURES: dict[str, list[Any]] = {
    "possible_atomic_num_list": list(range(1, 119)) + ["misc"],
    "possible_chirality_list": [
        "CHI_UNSPECIFIED",
        "CHI_TETRAHEDRAL_CW",
        "CHI_TETRAHEDRAL_CCW",
        "CHI_OTHER",
    ],
    "possible_degree_list": [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, "misc"],
    "possible_numring_list": [0, 1, 2, 3, 4, 5, 6, "misc"],
    "possible_implicit_valence_list": [0, 1, 2, 3, 4, 5, 6, "misc"],
    "possible_formal_charge_list": [-5, -4, -3, -2, -1, 0, 1, 2, 3, 4, 5, "misc"],
    "possible_numH_list": [0, 1, 2, 3, 4, 5, 6, 7, 8, "misc"],
    "possible_number_radical_e_list": [0, 1, 2, 3, 4, "misc"],
    "possible_hybridization_list": ["SP", "SP2", "SP3", "SP3D", "SP3D2", "misc"],
    "possible_is_aromatic_list": [False, True],
    "possible_is_in_ring3_list": [False, True],
    "possible_is_in_ring4_list": [False, True],
    "possible_is_in_ring5_list": [False, True],
    "possible_is_in_ring6_list": [False, True],
    "possible_is_in_ring7_list": [False, True],
    "possible_is_in_ring8_list": [False, True],
}

BOND_TYPE_TO_IDX: dict[BT, int] = {
    BT.SINGLE: 0,
    BT.DOUBLE: 1,
    BT.TRIPLE: 2,
    BT.AROMATIC: 3,
}

IN_LIG_EDGE_FEATURES: int = len(BOND_TYPE_TO_IDX)

LIG_FEATURE_DIMS: tuple[list[int], int] = (
    [
        len(ALLOWABLE_FEATURES["possible_atomic_num_list"]),
        len(ALLOWABLE_FEATURES["possible_chirality_list"]),
        len(ALLOWABLE_FEATURES["possible_degree_list"]),
        len(ALLOWABLE_FEATURES["possible_formal_charge_list"]),
        len(ALLOWABLE_FEATURES["possible_implicit_valence_list"]),
        len(ALLOWABLE_FEATURES["possible_numH_list"]),
        len(ALLOWABLE_FEATURES["possible_number_radical_e_list"]),
        len(ALLOWABLE_FEATURES["possible_hybridization_list"]),
        len(ALLOWABLE_FEATURES["possible_is_aromatic_list"]),
        len(ALLOWABLE_FEATURES["possible_numring_list"]),
        len(ALLOWABLE_FEATURES["possible_is_in_ring3_list"]),
        len(ALLOWABLE_FEATURES["possible_is_in_ring4_list"]),
        len(ALLOWABLE_FEATURES["possible_is_in_ring5_list"]),
        len(ALLOWABLE_FEATURES["possible_is_in_ring6_list"]),
        len(ALLOWABLE_FEATURES["possible_is_in_ring7_list"]),
        len(ALLOWABLE_FEATURES["possible_is_in_ring8_list"]),
    ],
    0,
)


@dataclass
class LigandData:
    """
    Featurized ligand representation ready for heterogeneous graph construction.

    :ivar rdkit_mol: Sanitized (and H-stripped when ``remove_hs=True``) RDKit molecule
        with a valid 3D conformer.
    :ivar atom_features: Categorical atom feature indices, shape ``(N_lig, 16)``, ``int64``.
    :ivar pos: 3D atom coordinates in Ångströms, shape ``(N_lig, 3)``, ``float32``
        (centered at ``(0, 0, 0)`` when ``center=True``).
    :ivar edge_index: Directed covalent bond indices ``[row, col]`` with consecutive
        bidirectional pairs ``(u, v), (v, u)``, shape ``(2, E_cov)``, ``int64``.
    :ivar edge_attr: One-hot covalent bond type features, shape ``(E_cov, 4)``, ``float32``.
    :ivar edge_mask: Boolean mask selecting rotatable directed edges in ``edge_index``,
        shape ``(E_cov,)``, ``bool``.
    :ivar mask_rotate: Boolean atom rotation masks for each rotatable bond, shape
        ``(num_rot_bonds, N_lig)``, ``bool``. Guarantees ``mask_rotate[k, u] == False``
        and ``mask_rotate[k, v] == True`` for the ``k``-th rotatable edge ``(u, v)``.
    :ivar num_rot_bonds: Number of rotatable bonds (``int(edge_mask.sum())``).
    :ivar original_center: Mean ligand position subtracted during centering, shape
        ``(1, 3)``, ``float32`` (zeros if ``center=False``).
    """

    rdkit_mol: Chem.Mol
    atom_features: np.ndarray
    pos: np.ndarray
    edge_index: np.ndarray
    edge_attr: np.ndarray
    edge_mask: np.ndarray
    mask_rotate: np.ndarray
    num_rot_bonds: int
    original_center: np.ndarray

    @property
    def num_atoms(self) -> int:
        """Return the number of atoms in the featurized ligand.

        :return: Heavy-atom count ``N_lig``.
        """
        return int(self.pos.shape[0])

    @property
    def num_bonds(self) -> int:
        """Return the number of undirected covalent bonds in the ligand.

        :return: Undirected covalent bond count ``E_cov // 2``.
        """
        return int(self.edge_index.shape[1] // 2)


def safe_index(allowable: Sequence[Any], value: Any) -> int:
    """
    Return index of ``value`` in ``allowable``, or the final ``'misc'`` index.

    :param allowable: Ordered sequence of allowable feature values ending in a fallback entry.
    :param value: Feature value to look up.
    :return: Matching 0-based index, or ``len(allowable) - 1`` if absent.
    """
    try:
        return allowable.index(value)
    except ValueError:
        return len(allowable) - 1


def _map_pdbqt_atom_type(raw_type: str) -> str | None:
    """
    Map an AutoDock/Vina PDBQT atom type to a 1- or 2-letter PDB element symbol.

    Preserves exact TitleCase 2-letter chemical elements (e.g. ``'Na'``, ``'Cl'``,
    ``'Br'``, ``'Fe'``), maps AutoDock4 atom types (``'A' -> 'C'``, ``'CL' -> 'Cl'``,
    ``'BR' -> 'Br'``, ``'OA' -> 'O'``, ``'NA' -> 'N'``, ``'SA' -> 'S'``,
    ``'HD' -> 'H'``, ``'NS' -> 'N'``, ``'OS' -> 'O'``, ``'HS' -> 'H'``), and falls
    back to case-normalized periodic-table validation for standard 1/2-letter elements.

    :param raw_type: Raw AutoDock atom-type token extracted from a PDBQT atom line.
    :return: Valid PDB element symbol (1–2 characters), or ``None`` if unrecognized.
    """
    tok = raw_type.strip()
    if not tok or len(tok) > 2 or not tok.isalpha():
        return None
    if len(tok) == 2 and tok[0].isupper() and tok[1].islower():
        try:
            if _PERIODIC_TABLE.GetAtomicNumber(tok) > 0:
                return tok
        except (RuntimeError, ValueError):
            pass
    upper = tok.upper()
    if upper in _AUTODOCK_ATOM_TYPE_TO_ELEMENT:
        return _AUTODOCK_ATOM_TYPE_TO_ELEMENT[upper]
    cand = tok.lower().capitalize()
    try:
        if _PERIODIC_TABLE.GetAtomicNumber(cand) > 0:
            return cand
    except (RuntimeError, ValueError):
        pass
    return None


def _pdbqt_lines_to_pdb_block(lines: Iterable[str]) -> str:
    """
    Convert PDBQT text lines into a clean RDKit-readable PDB block.

    Strips trailing line endings before slicing columns 1–66 (preventing doubled
    newlines after short records such as ``ROOT``), drops PDBQT-only records
    (``ROOT``, ``ENDROOT``, ``BRANCH``, ``ENDBRANCH``, ``TORSDOF``, ``REMARK``),
    and pads ``ATOM  ``/``HETATM`` lines to column 76 before appending mapped
    2-character element symbols in columns 77–78.

    :param lines: Iterable of raw text lines read from a ``.pdbqt`` file.
    :return: PDB-formatted string suitable for ``Chem.MolFromPDBBlock``.
    """
    pdb_lines: list[str] = []
    for line in lines:
        raw = line.rstrip("\r\n")
        stripped = raw.strip()
        if not stripped:
            continue
        record = stripped.split(None, 1)[0].upper()
        if record in _PDBQT_SKIP_RECORDS:
            continue
        base = raw[:66]
        if raw.startswith(("ATOM  ", "HETATM")):
            tail_tokens = raw[76:].split()
            if tail_tokens:
                raw_type = tail_tokens[-1]
            else:
                charge_tokens = raw[66:].split()
                raw_type = charge_tokens[-1] if charge_tokens else ""
            elem = _map_pdbqt_atom_type(raw_type)
            if elem is not None:
                pdb_lines.append(f"{base.ljust(76)}{elem:>2}\n")
            else:
                pdb_lines.append(f"{base}\n")
        else:
            pdb_lines.append(f"{base}\n")
    return "".join(pdb_lines)


def read_molecule(
    molecule_file: str | Path,
    *,
    sanitize: bool = True,
    remove_hs: bool = False,
) -> Chem.Mol:
    """
    Load an RDKit molecule from ``.mol2``, ``.sdf``, ``.pdbqt``, or ``.pdb``.

    :param molecule_file: Path to the input ligand structure file (supports ``~`` expansion).
    :param sanitize: Run ``Chem.SanitizeMol`` after reading (default ``True``).
    :param remove_hs: Strip hydrogens via ``Chem.RemoveAllHs`` after reading (default ``False``).
    :return: Parsed RDKit ``Chem.Mol`` instance.
    :raises FileNotFoundError: If ``molecule_file`` does not exist on disk.
    :raises ValueError: If the file extension is unsupported or RDKit fails to parse the file.
    """
    path = Path(molecule_file).expanduser()
    if not path.is_file():
        raise FileNotFoundError(f"Ligand file does not exist: {path}")

    path_str = str(path)
    lower = path_str.lower()
    if lower.endswith(".mol2"):
        mol = Chem.MolFromMol2File(path_str, sanitize=False, removeHs=False)
    elif lower.endswith(".sdf"):
        supplier = Chem.SDMolSupplier(path_str, sanitize=False, removeHs=False)
        mol = supplier[0] if len(supplier) > 0 else None
    elif lower.endswith(".pdbqt"):
        with open(path, encoding="utf-8") as fh:
            pdb_block = _pdbqt_lines_to_pdb_block(fh)
        mol = Chem.MolFromPDBBlock(pdb_block, sanitize=False, removeHs=False)
    elif lower.endswith(".pdb"):
        mol = Chem.MolFromPDBFile(path_str, sanitize=False, removeHs=False)
    else:
        raise ValueError(
            "Expected ligand file extension in (.mol2, .sdf, .pdbqt, .pdb), "
            f"got {path_str!r}"
        )

    if mol is None:
        raise ValueError(f"RDKit failed to read molecule from {path_str!r}")

    if sanitize:
        Chem.SanitizeMol(mol)

    if remove_hs:
        mol = Chem.RemoveAllHs(mol, sanitize=sanitize)

    return mol


def _optimize_conformer_geometry(mol: Chem.Mol, conf_id: int = 0) -> None:
    """Run MMFF94 optimization with UFF and no-op fallbacks on unusual chemistries."""
    try:
        if AllChem.MMFFHasAllMoleculeParams(mol):
            status = AllChem.MMFFOptimizeMolecule(mol, confId=conf_id)
            if status != -1:
                return
    except (RuntimeError, ValueError) as exc:
        _logger.debug("MMFF optimization skipped: %s", exc)

    try:
        if AllChem.UFFHasAllMoleculeParams(mol):
            AllChem.UFFOptimizeMolecule(mol, confId=conf_id)
    except (RuntimeError, ValueError) as exc:
        _logger.debug("UFF optimization skipped: %s", exc)


def generate_conformer(
    mol: Chem.Mol,
    *,
    seed: int | None = None,
    use_etkdgv3: bool = True,
    optimize: bool = True,
) -> bool:
    """
    Embed a 3D conformer into ``mol`` in-place using ETKDGv3/v2 + MMFF fallbacks.

    Follows upstream ``datasets/process_mols.py:generate_conformer`` retry & random-coord
    fallback rules:
    1. Attempt up to 3 distance-geometry embeddings (ETKDGv3 by default, or ETKDGv2).
    2. If all 3 attempts fail (``conf_id == -1``), retry with ``useRandomCoords = True``
       and run MMFF optimization (falling back to UFF, then raw embedded coords).
    3. On normal embedding success, optionally run MMFF (with UFF/no-op fallback) when
       ``optimize=True``.

    :param mol: RDKit molecule mutated in-place to hold an embedded 3D conformer.
    :param seed: Optional deterministic RDKit ETKDG random seed.
    :param use_etkdgv3: Use ``ETKDGv3`` (default ``True``); set ``False`` for ``ETKDGv2``.
    :param optimize: Run MMFF/UFF optimization after normal ETKDG embedding (default ``True``).
    :return: ``True`` if the ``useRandomCoords=True`` fallback was triggered, else ``False``.
    :raises ValueError: If RDKit fails to embed a 3D conformer even with
        ``useRandomCoords=True``.
    """
    ps = AllChem.ETKDGv3() if use_etkdgv3 else AllChem.ETKDGv2()
    if seed is not None:
        ps.randomSeed = int(seed)

    failures = 0
    conf_id = -1
    while failures < 3 and conf_id == -1:
        if seed is not None and failures > 0:
            ps.randomSeed = int(seed) + failures
        conf_id = AllChem.EmbedMolecule(mol, ps)
        failures += 1

    if conf_id == -1:
        ps.useRandomCoords = True
        if seed is not None:
            ps.randomSeed = int(seed) + 100
        conf_id = AllChem.EmbedMolecule(mol, ps)
        if conf_id == -1:
            raise ValueError(
                "RDKit failed to embed a 3D conformer even with useRandomCoords=True"
            )
        _optimize_conformer_geometry(mol, conf_id=conf_id)
        return True

    if optimize:
        _optimize_conformer_geometry(mol, conf_id=conf_id)
    return False


def featurize_ligand_atoms(mol: Chem.Mol) -> np.ndarray:
    """
    Compute exact 16-column categorical ligand atom features (``LIG_FEATURE_DIMS``).

    Matches upstream ``gcorso/DiffDock`` ``datasets/process_mols.py:lig_atom_featurizer`` verbatim.

    :param mol: Sanitized RDKit ligand molecule.
    :return: Categorical atom feature index array of shape ``(N_lig, 16)`` in ``int64``.
    """
    ringinfo = mol.GetRingInfo()
    num_atoms = mol.GetNumAtoms()
    if num_atoms == 0:
        return np.zeros((0, 16), dtype=np.int64)

    atomic_list = ALLOWABLE_FEATURES["possible_atomic_num_list"]
    chiral_list = ALLOWABLE_FEATURES["possible_chirality_list"]
    degree_list = ALLOWABLE_FEATURES["possible_degree_list"]
    charge_list = ALLOWABLE_FEATURES["possible_formal_charge_list"]
    valence_list = ALLOWABLE_FEATURES["possible_implicit_valence_list"]
    num_h_list = ALLOWABLE_FEATURES["possible_numH_list"]
    radical_list = ALLOWABLE_FEATURES["possible_number_radical_e_list"]
    hybrid_list = ALLOWABLE_FEATURES["possible_hybridization_list"]
    aromatic_list = ALLOWABLE_FEATURES["possible_is_aromatic_list"]
    numring_list = ALLOWABLE_FEATURES["possible_numring_list"]
    ring_lists = [
        ALLOWABLE_FEATURES[f"possible_is_in_ring{size}_list"] for size in range(3, 9)
    ]

    features = np.empty((num_atoms, 16), dtype=np.int64)
    for idx, atom in enumerate(mol.GetAtoms()):
        features[idx, 0] = safe_index(atomic_list, atom.GetAtomicNum())
        features[idx, 1] = safe_index(chiral_list, str(atom.GetChiralTag()))
        features[idx, 2] = safe_index(degree_list, atom.GetTotalDegree())
        features[idx, 3] = safe_index(charge_list, atom.GetFormalCharge())
        implicit_valence = (
            atom.GetValence(Chem.ValenceType.IMPLICIT)
            if hasattr(Chem, "ValenceType")
            else atom.GetImplicitValence()
        )
        features[idx, 4] = safe_index(valence_list, implicit_valence)
        features[idx, 5] = safe_index(num_h_list, atom.GetTotalNumHs())
        features[idx, 6] = safe_index(radical_list, atom.GetNumRadicalElectrons())
        features[idx, 7] = safe_index(hybrid_list, str(atom.GetHybridization()))
        features[idx, 8] = aromatic_list.index(atom.GetIsAromatic())
        features[idx, 9] = safe_index(numring_list, ringinfo.NumAtomRings(idx))
        for offset, size in enumerate(range(3, 9)):
            features[idx, 10 + offset] = ring_lists[offset].index(
                ringinfo.IsAtomInRingOfSize(idx, size)
            )
    return features


def build_ligand_covalent_graph(mol: Chem.Mol) -> tuple[np.ndarray, np.ndarray]:
    """
    Build directed intra-ligand covalent edges and 4-dim one-hot bond features.

    Matches upstream ``gcorso/DiffDock`` ``datasets/process_mols.py:get_lig_graph`` verbatim:
    each RDKit bond emits consecutive directed pairs ``(u, v), (v, u)``;
    ``BT.UNSPECIFIED`` maps to bond class ``0``.

    :param mol: Sanitized RDKit ligand molecule.
    :return: Tuple ``(edge_index, edge_attr)`` where ``edge_index`` has shape ``(2, 2 * B)``
        (``int64``) and ``edge_attr`` has shape ``(2 * B, 4)`` (``float32``).
    """
    num_bonds = mol.GetNumBonds()
    if num_bonds == 0:
        return (
            np.zeros((2, 0), dtype=np.int64),
            np.zeros((0, IN_LIG_EDGE_FEATURES), dtype=np.float32),
        )

    row: list[int] = []
    col: list[int] = []
    edge_types: list[int] = []
    for bond in mol.GetBonds():
        start = bond.GetBeginAtomIdx()
        end = bond.GetEndAtomIdx()
        row.extend((start, end))
        col.extend((end, start))
        bt = bond.GetBondType()
        b_idx = BOND_TYPE_TO_IDX.get(bt, 0)
        edge_types.extend((b_idx, b_idx))

    edge_index = np.asarray([row, col], dtype=np.int64)
    edge_attr = np.zeros((len(edge_types), IN_LIG_EDGE_FEATURES), dtype=np.float32)
    edge_attr[np.arange(len(edge_types)), np.asarray(edge_types, dtype=np.int64)] = 1.0
    return edge_index, edge_attr


def _connected_components_without_edge(
    num_nodes: int,
    adjacency: list[list[int]],
    skip_u: int,
    skip_v: int,
) -> list[list[int]]:
    """Return connected components of undirected graph minus ``{skip_u, skip_v}``.

    Iterates seed nodes in ``0 .. num_nodes - 1`` order so components are yielded in
    exact NetworkX ``nx.connected_components`` order (by smallest node index),
    guaranteeing deterministic tie-breaking under Python's stable ``sorted(..., key=len)``.
    """
    visited = [False] * num_nodes
    components: list[list[int]] = []
    for start in range(num_nodes):
        if visited[start]:
            continue
        comp: list[int] = []
        queue: deque[int] = deque([start])
        visited[start] = True
        while queue:
            cur = queue.popleft()
            comp.append(cur)
            for nxt in adjacency[cur]:
                if (cur == skip_u and nxt == skip_v) or (
                    cur == skip_v and nxt == skip_u
                ):
                    continue
                if not visited[nxt]:
                    visited[nxt] = True
                    queue.append(nxt)
        components.append(comp)
    return components


def get_transformation_mask(
    num_atoms: int,
    edge_index: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Identify rotatable covalent bonds and atom rotation masks (pure NumPy/Python).

    Matches upstream ``gcorso/DiffDock`` ``utils/torsion.py:get_transformation_mask`` verbatim,
    while cleanly handling rigid ligands (``num_rot_bonds == 0`` -> ``mask_rotate`` of shape
    ``(0, num_atoms)``) and disconnected fragments without requiring NetworkX or PyG.

    For every rotatable bond ``k`` corresponding to directed edge ``(u, v)`` where
    ``edge_mask[e_idx] == True``:
    - ``mask_rotate[k, u] == False`` (anchor side)
    - ``mask_rotate[k, v] == True`` (smaller side rotated around bond axis ``u - v``)

    :param num_atoms: Number of atoms ``N_lig`` in the ligand.
    :param edge_index: Bidirectional covalent edge indices of shape ``(2, E_cov)`` with
        consecutive reverse pairs ``(u, v), (v, u)``.
    :return: Tuple ``(edge_mask, mask_rotate)`` where ``edge_mask`` has shape ``(E_cov,)``
        (``bool``) and ``mask_rotate`` has shape ``(num_rot_bonds, num_atoms)`` (``bool``).
    :raises ValueError: If ``edge_index`` has an odd number of edges or non-consecutive
        reverse pairs.
    """
    num_edges = int(edge_index.shape[1])
    if num_atoms == 0 or num_edges == 0:
        return (
            np.zeros((num_edges,), dtype=bool),
            np.zeros((0, num_atoms), dtype=bool),
        )

    if num_edges % 2 != 0:
        raise ValueError(
            f"Expected even number of bidirectional covalent edges, got {num_edges}"
        )

    edges = edge_index.T  # shape (E_cov, 2)
    adjacency: list[list[int]] = [[] for _ in range(num_atoms)]
    for i in range(0, num_edges, 2):
        u, v = int(edges[i, 0]), int(edges[i, 1])
        if u != int(edges[i + 1, 1]) or v != int(edges[i + 1, 0]):
            raise ValueError(
                f"Covalent edge_index must contain consecutive reverse pairs; "
                f"mismatch at index {i}: ({u}, {v}) vs ({edges[i + 1, 0]}, {edges[i + 1, 1]})"
            )
        adjacency[u].append(v)
        adjacency[v].append(u)

    to_rotate: list[list[int]] = []
    for i in range(0, num_edges, 2):
        u, v = int(edges[i, 0]), int(edges[i, 1])
        components = _connected_components_without_edge(num_atoms, adjacency, u, v)

        # Find the components containing u and v; bond {u, v} is a bridge iff they differ.
        comp_u: list[int] | None = None
        comp_v: list[int] | None = None
        for comp in components:
            if u in comp:
                comp_u = comp
            if v in comp:
                comp_v = comp

        if comp_u is not None and comp_v is not None and comp_u is not comp_v:
            # Select the smaller of {comp_u, comp_v} in deterministic `components` order
            # (ascending smallest node index, matching `sorted(nx.connected_components(G2),
            # key=len)[0]` for connected graphs and breaking multi-fragment ties consistently
            # regardless of covalent edge orientation).
            smaller = min(
                (c for c in components if c is comp_u or c is comp_v),
                key=len,
            )

            if len(smaller) > 1:
                if u in smaller:
                    to_rotate.append([])
                    to_rotate.append(smaller)
                else:
                    to_rotate.append(smaller)
                    to_rotate.append([])
                continue

        to_rotate.append([])
        to_rotate.append([])

    edge_mask = np.asarray([len(atoms) > 0 for atoms in to_rotate], dtype=bool)
    num_rot = int(edge_mask.sum())
    mask_rotate = np.zeros((num_rot, num_atoms), dtype=bool)

    rot_idx = 0
    for edge_idx, rot_atoms in enumerate(to_rotate):
        if edge_mask[edge_idx]:
            mask_rotate[rot_idx, np.asarray(rot_atoms, dtype=np.int64)] = True
            u = int(edges[edge_idx, 0])
            v = int(edges[edge_idx, 1])
            assert not mask_rotate[rot_idx, u], f"Anchor atom {u} unexpectedly in mask_rotate"
            assert mask_rotate[rot_idx, v], f"Rotated atom {v} missing from mask_rotate"
            rot_idx += 1

    return edge_mask, mask_rotate


def _load_input_mol(ligand_description: str | Path) -> Chem.Mol:
    """
    Parse a SMILES string or structure file into a fresh RDKit ``Chem.Mol``.

    :param ligand_description: SMILES string or path to a supported ligand structure
        file (``.mol2``, ``.sdf``, ``.pdbqt``, or ``.pdb``).
    :return: Sanitized RDKit ``Chem.Mol`` (preserving explicit hydrogens).
    :raises FileNotFoundError: If a ``Path`` or supported-suffix file path does not exist.
    :raises ValueError: If ``ligand_description`` is empty or cannot be parsed as a
        SMILES string or supported structure file.
    """
    if isinstance(ligand_description, Path):
        return read_molecule(ligand_description, sanitize=True, remove_hs=False)

    desc = ligand_description.strip()
    if not desc:
        raise ValueError("ligand_description must be a non-empty SMILES string or file path")

    # Prefer reading as file when path already exists on disk (guarding >255-char SMILES).
    candidate = Path(desc)
    try:
        candidate = candidate.expanduser()
        is_existing_file = candidate.is_file()
    except OSError:
        is_existing_file = False
    if is_existing_file:
        return read_molecule(candidate, sanitize=True, remove_hs=False)

    # Try SMILES (matching upstream `utils/inference_utils.py:192`).
    mol = Chem.MolFromSmiles(desc)
    if mol is not None:
        return mol

    # Otherwise attempt file reading only for supported suffixes so invalid stereo
    # SMILES containing '/' or '\' raise a clean ValueError instead of FileNotFoundError.
    if desc.lower().endswith(SUPPORTED_LIGAND_SUFFIXES):
        return read_molecule(candidate, sanitize=True, remove_hs=False)

    raise ValueError(f"RDKit could not parse ligand as SMILES or file path: {desc!r}")


def prepare_ligand_conformer(
    ligand_description: str | Path,
    *,
    remove_hs: bool = True,
    regenerate_conformer: bool = True,
    seed: int | None = None,
    use_etkdgv3: bool = True,
    optimize: bool = True,
    center: bool = True,
) -> LigandData:
    """
    Prepare a 3D ligand conformer, features, covalent edges, and rotatable-bond masks.

    Accepts either a SMILES string or a path to an ``.sdf`` / ``.mol2`` / ``.pdbqt`` /
    ``.pdb`` file. Applies the mandatory ``v1.1.2`` stability fix by stripping all
    hydrogens (``Chem.RemoveAllHs``) *before* rotatable bond detection and
    ``get_transformation_mask``.

    :param ligand_description: SMILES string or path to an RDKit-readable ligand file.
    :param remove_hs: Strip all hydrogens via ``Chem.RemoveAllHs`` before featurization
        and rotatable bond detection (default ``True``, matching DiffDock-L v1.1.3).
    :param regenerate_conformer: Strip any input conformers, add hydrogens, and embed a
        fresh 3D conformer via ETKDG (default ``True``, matching upstream
        ``utils/inference_utils.py:194-203``). Set ``False`` to preserve an existing
        3D conformer from an input ``.sdf``/``.mol2`` file.
    :param seed: Optional deterministic RDKit ETKDG seed.
    :param use_etkdgv3: Use ``ETKDGv3`` (default ``True``); set ``False`` for ``ETKDGv2``.
    :param optimize: Run MMFF (with UFF/no-op fallback) on normal ETKDG embeddings as well
        as random-coord fallbacks (default ``True``).
    :param center: Subtract mean ligand position so ``pos`` is centered at ``(0, 0, 0)``
        (default ``True``, matching ``utils/inference_utils.py:236-237``).
    :return: ``LigandData`` containing RDKit mol, features, coordinates, edges, and masks.
    :raises FileNotFoundError: If a structure file path does not exist on disk.
    :raises ValueError: If the ligand cannot be parsed, fails 3D conformer embedding,
        has zero remaining atoms, or produces non-finite coordinates.
    """
    mol = _load_input_mol(ligand_description)

    if regenerate_conformer or mol.GetNumConformers() == 0:
        mol.RemoveAllConformers()
        mol = Chem.AddHs(mol)
        generate_conformer(mol, seed=seed, use_etkdgv3=use_etkdgv3, optimize=optimize)

    # Mandatory v1.1.2 stability fix (Issue #271): remove ALL hydrogens BEFORE
    # featurization, covalent edge extraction, and rotatable-bond mask construction.
    if remove_hs:
        mol = Chem.RemoveAllHs(mol)

    if mol.GetNumAtoms() == 0:
        raise ValueError(f"Ligand has 0 atoms after preprocessing: {ligand_description!r}")
    if mol.GetNumConformers() == 0:
        raise ValueError(f"Ligand has no 3D conformer: {ligand_description!r}")

    atom_features = featurize_ligand_atoms(mol)
    edge_index, edge_attr = build_ligand_covalent_graph(mol)
    raw_pos = np.asarray(mol.GetConformer().GetPositions(), dtype=np.float32)
    if not np.all(np.isfinite(raw_pos)):
        raise ValueError(f"Non-finite coordinates produced for ligand: {ligand_description!r}")

    if center:
        original_center = np.mean(raw_pos, axis=0, keepdims=True).astype(np.float32)
        pos = (raw_pos - original_center).astype(np.float32)
    else:
        original_center = np.zeros((1, 3), dtype=np.float32)
        pos = raw_pos

    edge_mask, mask_rotate = get_transformation_mask(mol.GetNumAtoms(), edge_index)
    num_rot_bonds = int(edge_mask.sum())

    return LigandData(
        rdkit_mol=mol,
        atom_features=atom_features,
        pos=pos,
        edge_index=edge_index,
        edge_attr=edge_attr,
        edge_mask=edge_mask,
        mask_rotate=mask_rotate,
        num_rot_bonds=num_rot_bonds,
        original_center=original_center,
    )


__all__ = [
    "ALLOWABLE_FEATURES",
    "BOND_TYPE_TO_IDX",
    "IN_LIG_EDGE_FEATURES",
    "LIG_FEATURE_DIMS",
    "LigandData",
    "build_ligand_covalent_graph",
    "featurize_ligand_atoms",
    "generate_conformer",
    "get_transformation_mask",
    "prepare_ligand_conformer",
    "read_molecule",
    "safe_index",
]
