"""Self-contained pure-MLX tests for ligand/protein featurization, native ESM-2, and graphs.

All tests run purely in ``.venv`` with ZERO PyTorch, ZERO ``fair-esm``, ZERO ProDy,
and ZERO external ``.ref/`` fixtures, using ``tutorial/data/6moa_*`` and local ``models/esm2/``.
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from typing import Any

import mlx.core as mx
import numpy as np
import pytest
from e3nn_mlx import o3

import diffdock_mlx.esm2.cache as esm2_cache_mod
import diffdock_mlx.esm2.model as esm2_model_mod
from diffdock_mlx.esm2 import (
    DEFAULT_ESM2_MODEL_ID,
    DEFAULT_ESM2_VOCAB,
    ESM2Model,
    compute_or_load_esm2_chain_embeddings,
    compute_or_load_esm2_embeddings,
    esm2_cache_path,
)
from diffdock_mlx.featurization import (
    EDGE_BUCKETS,
    LIG_FEATURE_DIMS,
    REC_ATOM_FEATURE_DIMS,
    REC_RESIDUE_FEATURE_DIMS,
    build_all_atom_score_graph,
    build_confidence_graph,
    build_receptor_graph,
    build_score_graph,
    crop_beyond,
    get_transformation_mask,
    pad_diffdock_edges,
    pad_edges_to_bucket,
    parse_receptor_pdb,
    prepare_ligand_conformer,
    read_molecule,
    select_edge_bucket,
)
from diffdock_mlx.nn.equivariant import scatter_mean, scatter_sum
from diffdock_mlx.nn.weights import DOWNLOAD_DIR_ENV_VAR

REPO_ROOT = Path(__file__).resolve().parent.parent
PDB_6MOA = REPO_ROOT / "tutorial" / "data" / "6moa_protein_processed.pdb"
LIG_6MOA = REPO_ROOT / "tutorial" / "data" / "6moa_ligand.sdf"
LOCAL_ESM2_DIR = REPO_ROOT / "models" / "esm2"

RIGID_CAFFEINE_SMILES = "CN1C=NC2=C1C(=O)N(C(=O)N2C)C"
SYNTHETIC_LONG_CHAIN_1200 = ("MKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQAPILSRV" * 30)[:1200]


@pytest.fixture(scope="module")
def esm2_live_cache(
    tmp_path_factory: pytest.TempPathFactory,
) -> tuple[Path, str, dict[str, np.ndarray]]:
    """Run native MLX ESM-2 once across 6moa and synthetic L=1200 chains into a temp cache."""
    rec = parse_receptor_pdb(PDB_6MOA, all_atoms=False)
    seq_6moa = rec.chain_sequences[0]
    assert len(seq_6moa) == 109
    assert len(SYNTHETIC_LONG_CHAIN_1200) == 1200

    cache_dir = tmp_path_factory.mktemp("esm2_live_cache")
    model_dir = LOCAL_ESM2_DIR if (LOCAL_ESM2_DIR / "model.safetensors").is_file() else None
    embs = compute_or_load_esm2_chain_embeddings(
        [seq_6moa, SYNTHETIC_LONG_CHAIN_1200],
        cache_dir=cache_dir,
        model_dir=model_dir,
    )
    return cache_dir, seq_6moa, {"6moa": embs[0], "long_1200": embs[1]}


# ---------------------------------------------------------------------------
# 1. Zero-PyTorch / Zero-ProDy / Zero-fair-esm Runtime Isolation
# ---------------------------------------------------------------------------


def test_zero_torch_prody_esm_imported():
    """Runtime featurization & ESM-2 modules must never import torch, prody, or fair-esm."""
    for forbidden in (
        "torch",
        "torch_geometric",
        "torch_scatter",
        "torch_cluster",
        "prody",
        "esm",
    ):
        assert forbidden not in sys.modules, f"Forbidden runtime module loaded: {forbidden}"

    code = (
        "import sys, diffdock_mlx.featurization, diffdock_mlx.esm2; "
        "bad = [m for m in ('torch','torch_geometric','torch_scatter','torch_cluster','prody','esm') "
        "if m in sys.modules]; "
        "assert not bad, f'Unexpected imports: {bad}'"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr


# ---------------------------------------------------------------------------
# 2. Ligand / Receptor Featurization, Graphs & Dynamic Cropping (6moa + Rigid)
# ---------------------------------------------------------------------------


def test_ligand_v112_h_stripping_before_rotatable_bonds():
    """Mandatory v1.1.2 fix: RemoveAllHs strips explicit/isotopic/chiral Hs before torsion mask."""
    smiles_cases = [
        "[2H]c1ccccc1[C@@H](O)C(=O)OCC",
        "[C@@H](F)(Cl)C(=O)N(C)C",
        "c1ccccc1",  # rigid benzene
    ]
    for smi in smiles_cases:
        lig = prepare_ligand_conformer(smi, remove_hs=True, seed=13)
        # Zero hydrogens (atomic_num == 1 -> feature index 0) may remain after RemoveAllHs
        assert all(atom.GetAtomicNum() != 1 for atom in lig.rdkit_mol.GetAtoms())
        assert np.all(lig.atom_features[:, 0] != 0)


def test_ligand_receptor_and_graphs_6moa_and_rigid():
    """Verify ligand/receptor featurization, score/confidence graphs, rigid SMILES, and cropping."""
    assert LIG_FEATURE_DIMS == ([119, 4, 12, 12, 8, 10, 6, 6, 2, 8, 2, 2, 2, 2, 2, 2], 0)
    assert REC_RESIDUE_FEATURE_DIMS == ([38], 0)
    assert REC_ATOM_FEATURE_DIMS == ([38, 119, 23, 38], 0)

    # 1. Flexible 6moa ligand from tutorial/data/6moa_ligand.sdf
    lig = prepare_ligand_conformer(LIG_6MOA, seed=42)
    assert lig.num_atoms == 30
    assert lig.num_rot_bonds == 3
    assert lig.atom_features.shape == (30, 16)
    assert lig.pos.shape == (30, 3) and lig.pos.dtype == np.float32
    assert np.all(np.isfinite(lig.pos))
    np.testing.assert_allclose(lig.pos.mean(axis=0), 0.0, atol=1e-5)
    assert lig.mask_rotate.shape == (3, 30)

    # 2. Rigid caffeine SMILES (0 rotatable bonds)
    lig_rigid = prepare_ligand_conformer(RIGID_CAFFEINE_SMILES, seed=42)
    assert lig_rigid.num_atoms == 14
    assert lig_rigid.num_rot_bonds == 0
    assert lig_rigid.mask_rotate.shape == (0, 14)
    assert not np.any(lig_rigid.edge_mask)
    assert np.all(np.isfinite(lig_rigid.pos))

    # 3. 6moa receptor (all-atom, centered CA mean ~0, finite atom coords)
    rec = parse_receptor_pdb(PDB_6MOA, all_atoms=True, center=True)
    assert rec.num_residues == 109
    assert rec.chain_names == ["A"]
    assert rec.ca_coords.shape == (109, 3)
    assert np.all(np.isfinite(rec.ca_coords))
    np.testing.assert_allclose(rec.ca_coords.mean(axis=0), 0.0, atol=1e-4)
    assert rec.atom_coords is not None and rec.atom_coords.shape[0] > 109
    assert np.all(np.isfinite(rec.atom_coords))

    # 4. Receptor, score, and confidence graphs
    rg_knn = build_receptor_graph(rec, knn_only_graph=True)
    rg_rad = build_receptor_graph(rec, knn_only_graph=False)
    assert rg_knn.rec_edge_index.shape == (2, 109 * 24)
    assert rg_knn.atom_edge_index is not None and rg_knn.atom_edge_index.shape[1] > 0
    assert rg_rad.rec_edge_index.shape[1] > 0

    sg = build_score_graph(
        lig,
        rec,
        rg_knn,
        lig.pos,
        tr_sigma=1.5,
        lig_max_radius=5.0,
        dynamic_max_cross=True,
        cross_max_distance=80.0,
        crop_beyond_cutoff=20.0,
    )
    assert sg.all_residues_kept is True
    assert sg.residues_to_keep.shape == (109,)
    assert sg.lig_edge_index.shape[1] > 0
    assert sg.lr_edge_index.shape[1] > 0
    assert sg.tor_bonds.shape == (2, 3)
    assert sg.tor_bond_pos.shape == (3, 3)
    assert sg.tor_edge_index.shape[1] > 0

    sg_rigid = build_score_graph(lig_rigid, rec, rg_knn, lig_rigid.pos, tr_sigma=1.0)
    assert sg_rigid.tor_bonds.shape == (2, 0)
    assert sg_rigid.tor_bond_pos.shape == (0, 3)
    assert sg_rigid.tor_edge_index.shape == (2, 0)

    cg = build_confidence_graph(
        lig,
        rec,
        rg_knn,
        lig.pos,
        lig_max_radius=5.0,
        dynamic_max_cross=True,
        cross_max_distance=80.0,
        tr_sigma=0.0,
        crop_beyond_cutoff=None,
    )
    assert cg.cross_cutoff == 20.0
    assert cg.all_residues_kept is True
    assert cg.lr_edge_index.shape[1] > 0
    assert cg.atom_edge_index is not None and cg.ar_edge_index is not None

    # 5. Dynamic cropping: shifting ligand 25 A away at tight cutoff triggers partial crop
    shifted_pos = lig.pos + np.array([[25.0, 0.0, 0.0]], dtype=np.float32)
    cropped = crop_beyond(shifted_pos, rec, rg_knn, cutoff=20.3, all_atoms=True)
    assert cropped.all_residues_kept is False
    assert 0 < int(cropped.residues_to_keep.sum()) < 109
    assert cropped.atom_coords is not None
    assert cropped.atom_rec_edge_index is not None
    assert int(cropped.atom_rec_edge_index[1].max()) < cropped.ca_coords.shape[0]
    assert int(cropped.rec_edge_index.max()) < cropped.ca_coords.shape[0]


def test_parse_receptor_pdb_hetatm_mse_inherits_chain_segid(tmp_path: Path):
    """HETATM MSE with blank segid inherits chain's unique ATOM segid so ESM-2 stays unbroken."""
    pdb_path = tmp_path / "mse_segid.pdb"
    pdb_path.write_text(
        (
            "ATOM      1  CA  ALA A   1       1.000   0.000   0.000  1.00 20.00      PROA C  \n"
            "HETATM    2  CA  MSE A   2       4.000   0.000   0.000  1.00 20.00           C  \n"
            "ATOM      3  CA  VAL A   3       7.000   0.000   0.000  1.00 20.00      PROA C  \n"
            "ATOM      4  CA  LEU A   4      10.000   0.000   0.000  1.00 20.00      PROA C  \n"
            "END\n"
        ),
        encoding="utf-8",
    )

    rec = parse_receptor_pdb(pdb_path, all_atoms=False, center=False)
    assert rec.sequence == "AMVL"
    assert rec.chain_names == ["PROAA"]
    assert rec.chain_sequences == ["AMVL"]
    assert "".join(rec.chain_sequences) == rec.sequence
    np.testing.assert_array_equal(rec.chain_ids, np.array([0, 0, 0, 0], dtype=np.int64))
    assert np.all(np.diff(rec.chain_ids) >= 0)
    np.testing.assert_allclose(rec.ca_coords[:, 0], [1.0, 4.0, 7.0, 10.0], atol=1e-5)


def test_parse_receptor_pdb_interleaved_segids_stay_monotonic(tmp_path: Path):
    """Interleaved distinct segids open contiguous runs so chain_ids stay monotonic vs ca_coords."""
    pdb_path = tmp_path / "interleaved_segid.pdb"
    pdb_path.write_text(
        (
            "ATOM      1  CA  ALA A   1       1.000   0.000   0.000  1.00 20.00      SEG1 C  \n"
            "ATOM      2  CA  VAL A   2       5.000   0.000   0.000  1.00 20.00      SEG2 C  \n"
            "ATOM      3  CA  LEU A   3       9.000   0.000   0.000  1.00 20.00      SEG1 C  \n"
            "END\n"
        ),
        encoding="utf-8",
    )

    rec = parse_receptor_pdb(pdb_path, all_atoms=False, center=False)
    assert rec.sequence == "AVL"
    assert rec.chain_names == ["SEG1A", "SEG2A", "SEG1A"]
    assert rec.chain_sequences == ["A", "V", "L"]
    assert "".join(rec.chain_sequences) == rec.sequence
    np.testing.assert_array_equal(rec.chain_ids, np.array([0, 1, 2], dtype=np.int64))
    assert np.all(np.diff(rec.chain_ids) >= 0)
    np.testing.assert_allclose(rec.ca_coords[:, 0], [1.0, 5.0, 9.0], atol=1e-5)


def test_parse_receptor_pdb_include_hetatm_excludes_atom_records(tmp_path: Path):
    """include_hetatm keeps true non-water HETATM records and skips CA-less ATOM and DNA ATOMs."""
    pdb_path = tmp_path / "mixed_hetatm_dna.pdb"
    pdb_path.write_text(
        (
            "ATOM      1  N   ALA A   1       0.000   0.000   0.000  1.00 20.00           N  \n"
            "ATOM      2  CA  ALA A   1       1.450   0.000   0.000  1.00 20.00           C  \n"
            "ATOM      3  C   ALA A   1       2.000   1.400   0.000  1.00 20.00           C  \n"
            "ATOM      4  O   ALA A   1       1.300   2.400   0.000  1.00 20.00           O  \n"
            "ATOM      5  CB  ALA A   1       2.000  -0.750   1.200  1.00 20.00           C  \n"
            # CA-less standard polymer ATOM residue (must NOT be misclassified as HETATM)
            "ATOM      6  N   GLY A   2       3.300   1.500   0.000  1.00 20.00           N  \n"
            "ATOM      7  C   GLY A   2       5.000   2.000   0.000  1.00 20.00           C  \n"
            "ATOM      8  O   GLY A   2       5.500   3.100   0.000  1.00 20.00           O  \n"
            # Standard DNA ATOM residue (must NOT be misclassified as HETATM)
            "ATOM      9  P    DA B   1       8.000   0.000   0.000  1.00 20.00           P  \n"
            "ATOM     10  O5'  DA B   1       9.200   0.800   0.000  1.00 20.00           O  \n"
            # Water HETATM (filtered by both hetflag 'W' and _WATER_RESNAMES)
            "HETATM   11  O   HOH A 201      15.000   0.000   0.000  1.00 20.00           O  \n"
            # Real metal HETATM (must be the ONLY atom collected in hetatm_coords)
            "HETATM   12 ZN    ZN A 101      12.000   3.000   4.000  1.00 20.00          ZN  \n"
            "END\n"
        ),
        encoding="utf-8",
    )

    rec = parse_receptor_pdb(pdb_path, all_atoms=True, center=False, include_hetatm=True)
    assert rec.num_residues == 1
    assert rec.sequence == "A"
    assert rec.hetatm_coords is not None
    assert rec.hetatm_coords.shape == (1, 3)
    np.testing.assert_allclose(rec.hetatm_coords[0], [12.0, 3.0, 4.0], atol=1e-5)
    assert rec.hetatm_features is not None
    assert rec.hetatm_features.shape == (1, 4)
    # Zinc (atomic number 30) -> 0-based index 29 in possible_atomic_num_list (1..118)
    assert int(rec.hetatm_features[0, 1]) == 29


def test_parse_receptor_pdb_nonfinite_sidechain_atom_raises(tmp_path: Path):
    """Non-finite non-CA polymer atom coordinates raise ValueError under all_atoms=True."""
    # 1. NaN on canonical sidechain heavy atom (CB) -> fails atom_coords validation
    pdb_cb_nan = tmp_path / "nan_cb.pdb"
    pdb_cb_nan.write_text(
        (
            "ATOM      1  N   ALA A   1       0.000   0.000   0.000  1.00 20.00           N  \n"
            "ATOM      2  CA  ALA A   1       1.450   0.000   0.000  1.00 20.00           C  \n"
            "ATOM      3  C   ALA A   1       2.000   1.400   0.000  1.00 20.00           C  \n"
            "ATOM      4  O   ALA A   1       1.300   2.400   0.000  1.00 20.00           O  \n"
            "ATOM      5  CB  ALA A   1         nan  -0.750   1.200  1.00 20.00           C  \n"
            "END\n"
        ),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="Non-finite receptor atom coordinates"):
        parse_receptor_pdb(pdb_cb_nan, all_atoms=True)

    # 2. Inf on terminal OXT (not in ATOM_ORDER) -> fails pdb_atom_coords/pocket_atom_coords
    pdb_oxt_inf = tmp_path / "inf_oxt.pdb"
    pdb_oxt_inf.write_text(
        (
            "ATOM      1  N   ALA A   1       0.000   0.000   0.000  1.00 20.00           N  \n"
            "ATOM      2  CA  ALA A   1       1.450   0.000   0.000  1.00 20.00           C  \n"
            "ATOM      3  C   ALA A   1       2.000   1.400   0.000  1.00 20.00           C  \n"
            "ATOM      4  O   ALA A   1       1.300   2.400   0.000  1.00 20.00           O  \n"
            "ATOM      5  CB  ALA A   1       2.000  -0.750   1.200  1.00 20.00           C  \n"
            "ATOM      6  OXT ALA A   1         inf   1.500   0.000  1.00 20.00           O  \n"
            "END\n"
        ),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="Non-finite receptor atom coordinates"):
        parse_receptor_pdb(pdb_oxt_inf, all_atoms=True)

    # 3. NaN on hydrogen HA (only in pocket_atom_coords) -> fails pocket_atom_coords validation
    pdb_h_nan = tmp_path / "nan_ha.pdb"
    pdb_h_nan.write_text(
        (
            "ATOM      1  N   ALA A   1       0.000   0.000   0.000  1.00 20.00           N  \n"
            "ATOM      2  CA  ALA A   1       1.450   0.000   0.000  1.00 20.00           C  \n"
            "ATOM      3  C   ALA A   1       2.000   1.400   0.000  1.00 20.00           C  \n"
            "ATOM      4  O   ALA A   1       1.300   2.400   0.000  1.00 20.00           O  \n"
            "ATOM      5  CB  ALA A   1       2.000  -0.750   1.200  1.00 20.00           C  \n"
            "ATOM      6  HA  ALA A   1         nan   0.500   0.000  1.00 20.00           H  \n"
            "END\n"
        ),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="Non-finite receptor atom coordinates"):
        parse_receptor_pdb(pdb_h_nan, all_atoms=True)


# ---------------------------------------------------------------------------
# 3. Native MLX ESM-2 Embeddings, Caching, Offline local_dir & L=1200 RoPE
# ---------------------------------------------------------------------------


@pytest.mark.slow
def test_esm2_6moa_cache_hit_and_homodimer_dedup(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    esm2_live_cache: tuple[Path, str, dict[str, np.ndarray]],
):
    """Real 6moa ESM-2 embeddings cache atomically, skip model load on hit, and dedup homodimers."""
    shared_cache_dir, seq_6moa, embs = esm2_live_cache
    emb_6moa = embs["6moa"]
    assert emb_6moa.shape == (109, 1280)
    assert emb_6moa.dtype == np.float32
    assert np.all(np.isfinite(emb_6moa))
    assert float(np.std(emb_6moa)) > 0.05
    assert esm2_cache_path(seq_6moa, cache_dir=shared_cache_dir).is_file()

    # 1. Populated cache hit NEVER invokes `_load_esm2_model` or `from_pretrained`
    def _forbid_load(*_args, **_kwargs):
        raise AssertionError("ESM-2 model loader must not be invoked on disk cache hit")

    monkeypatch.setattr(esm2_cache_mod, "_load_esm2_model", _forbid_load)
    monkeypatch.setattr(esm2_model_mod.ESM2Model, "from_pretrained", classmethod(_forbid_load))

    cached = compute_or_load_esm2_embeddings([seq_6moa], cache_dir=shared_cache_dir)
    np.testing.assert_array_equal(cached, emb_6moa)

    # 2. Cold miss -> atomic save -> warm hit + homodimer deduplication with stub model
    load_calls: list[str] = []
    embed_calls: list[list[str]] = []

    class _StubESM2:
        def embed_chains(self, sequences, *, max_tokens_per_batch=4096):
            del max_tokens_per_batch
            embed_calls.append(list(sequences))
            return [
                np.full((len(seq), 1280), float(i + 1), dtype=np.float32)
                for i, seq in enumerate(sequences)
            ]

    def _stub_load(model_id: str):
        load_calls.append(model_id)
        return _StubESM2()

    monkeypatch.setattr(esm2_cache_mod, "_load_esm2_model", _stub_load)

    isolated_cache = tmp_path / "esm2_isolated"
    homodimer = ["ACDEFGHIK", "ACDEFGHIK"]
    first = compute_or_load_esm2_embeddings(homodimer, cache_dir=isolated_cache)
    assert first.shape == (18, 1280)
    assert len(load_calls) == 1
    assert embed_calls == [["ACDEFGHIK"]]  # deduplicated within batch
    assert esm2_cache_path("ACDEFGHIK", cache_dir=isolated_cache).is_file()

    second = compute_or_load_esm2_embeddings(homodimer, cache_dir=isolated_cache)
    assert len(load_calls) == 1  # zero additional model loads
    np.testing.assert_array_equal(first, second)


@pytest.mark.slow
def test_esm2_long_chain_1200_rope_no_truncation(
    esm2_live_cache: tuple[Path, str, dict[str, np.ndarray]],
):
    """Synthetic L=1200 (>1022) chain executes cleanly via RoPE with zero NaNs/Infs."""
    _, _, embs = esm2_live_cache
    emb_long = embs["long_1200"]
    assert emb_long.shape == (1200, 1280)
    assert emb_long.dtype == np.float32
    assert np.all(np.isfinite(emb_long))
    assert float(np.std(emb_long[1022:])) > 0.05


def _write_tiny_hf_esm2_dir(target_dir: Path, *, hidden: int = 8) -> Path:
    """Create a valid 1-layer synthetic HF-format ESM-2 directory for offline unit testing."""
    target_dir.mkdir(parents=True, exist_ok=True)
    inter, heads = hidden * 2, 2
    head_dim = hidden // heads
    (target_dir / "config.json").write_text(
        json.dumps(
            {
                "vocab_size": len(DEFAULT_ESM2_VOCAB),
                "hidden_size": hidden,
                "num_hidden_layers": 1,
                "num_attention_heads": heads,
                "intermediate_size": inter,
                "layer_norm_eps": 1e-5,
                "pad_token_id": 1,
                "mask_token_id": 32,
                "token_dropout": True,
                "position_embedding_type": "rotary",
                "hidden_act": "gelu",
            }
        ),
        encoding="utf-8",
    )
    (target_dir / "vocab.txt").write_text("\n".join(DEFAULT_ESM2_VOCAB) + "\n", encoding="utf-8")

    inv_freq = 1.0 / (10000.0 ** (np.arange(0, head_dim, 2, dtype=np.float32) / head_dim))
    p = "esm.encoder.layer.0"
    tensors: dict[str, mx.array] = {
        "esm.embeddings.word_embeddings.weight": mx.zeros(
            (len(DEFAULT_ESM2_VOCAB), hidden), dtype=mx.float32
        ),
        "esm.encoder.emb_layer_norm_after.weight": mx.ones((hidden,), dtype=mx.float32),
        "esm.encoder.emb_layer_norm_after.bias": mx.zeros((hidden,), dtype=mx.float32),
        f"{p}.attention.self.rotary_embeddings.inv_freq": mx.array(inv_freq, dtype=mx.float32),
        f"{p}.attention.LayerNorm.weight": mx.ones((hidden,), dtype=mx.float32),
        f"{p}.attention.LayerNorm.bias": mx.zeros((hidden,), dtype=mx.float32),
        f"{p}.LayerNorm.weight": mx.ones((hidden,), dtype=mx.float32),
        f"{p}.LayerNorm.bias": mx.zeros((hidden,), dtype=mx.float32),
        f"{p}.intermediate.dense.weight": mx.zeros((inter, hidden), dtype=mx.float32),
        f"{p}.intermediate.dense.bias": mx.zeros((inter,), dtype=mx.float32),
        f"{p}.output.dense.weight": mx.zeros((hidden, inter), dtype=mx.float32),
        f"{p}.output.dense.bias": mx.zeros((hidden,), dtype=mx.float32),
    }
    for sub in ("self.query", "self.key", "self.value", "output.dense"):
        tensors[f"{p}.attention.{sub}.weight"] = mx.zeros((hidden, hidden), dtype=mx.float32)
        tensors[f"{p}.attention.{sub}.bias"] = mx.zeros((hidden,), dtype=mx.float32)
    mx.save_safetensors(str(target_dir / "model.safetensors"), tensors)
    return target_dir


def test_esm2_from_pretrained_local_dir_and_offline_download(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
):
    """ESM2Model.from_pretrained reuses local_dir offline and forwards local_dir + HF_HUB_OFFLINE."""
    local_esm = _write_tiny_hf_esm2_dir(tmp_path / "prepopulated_esm2")

    # (a) Local directory with all 3 files loads directly with ZERO hf_hub_download calls
    def _forbid_hf_download(**kwargs: Any) -> str:
        raise AssertionError(f"hf_hub_download must not be called, got {kwargs}")

    monkeypatch.setattr(esm2_model_mod, "hf_hub_download", _forbid_hf_download)
    loaded = ESM2Model.from_pretrained(local_dir=local_esm)
    emb = loaded.embed_sequence("MKTAY")
    mx.eval(emb)
    assert emb.shape == (5, 8)
    assert np.all(np.isfinite(np.asarray(emb)))

    # compute_or_load_esm2_embeddings(..., model_dir=...) also loads locally without HF download
    cached_out = compute_or_load_esm2_embeddings(
        ["MKTAY"], cache_dir=tmp_path / "emb_cache", model_dir=local_esm
    )
    assert cached_out.shape == (5, 8)

    # (b) Missing directory forwards default ./models/esm2 and DIFFDOCK_MLX_DOWNLOAD_DIR/esm2 + offline
    calls: list[dict[str, Any]] = []

    def _fake_hf_download(**kwargs: Any) -> str:
        calls.append(dict(kwargs))
        return str(local_esm / str(kwargs["filename"]))

    monkeypatch.setattr(esm2_model_mod, "hf_hub_download", _fake_hf_download)
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv(DOWNLOAD_DIR_ENV_VAR, raising=False)
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")

    ESM2Model.from_pretrained()
    assert len(calls) == 3
    assert [c["filename"] for c in calls] == ["config.json", "vocab.txt", "model.safetensors"]
    assert all(c["local_dir"] == "models/esm2" for c in calls)
    assert all(c["local_files_only"] is True for c in calls)

    calls.clear()
    custom_dl = tmp_path / "custom_models"
    monkeypatch.setenv(DOWNLOAD_DIR_ENV_VAR, str(custom_dl))
    ESM2Model.from_pretrained()
    assert len(calls) == 3
    assert all(c["local_dir"] == str(custom_dl / "esm2") for c in calls)
    assert all(c["local_files_only"] is True for c in calls)


def test_esm2_from_pretrained_isolates_custom_model_id_and_revision(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
):
    """Custom model_id and revision isolate under models/esm2 without clobbering default weights."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv(DOWNLOAD_DIR_ENV_VAR, raising=False)
    monkeypatch.delenv("HF_HUB_OFFLINE", raising=False)

    # Pre-populate default models/esm2 with hidden=8, and prepare a distinct hidden=16 source.
    _write_tiny_hf_esm2_dir(tmp_path / "models" / "esm2", hidden=8)
    custom_src = _write_tiny_hf_esm2_dir(tmp_path / "custom_esm2_src", hidden=16)

    def _forbid_hf_download(**kwargs: Any) -> str:
        raise AssertionError(f"hf_hub_download must not be called, got {kwargs}")

    # Default model_id still reuses models/esm2 offline with 0 HF calls.
    monkeypatch.setattr(esm2_model_mod, "hf_hub_download", _forbid_hf_download)
    default_model = ESM2Model.from_pretrained()
    assert default_model.config.hidden_size == 8

    # Non-default model_id must NOT silently load models/esm2; it downloads into an isolated slug dir.
    calls: list[dict[str, Any]] = []

    def _fake_hf_download(**kwargs: Any) -> str:
        calls.append(dict(kwargs))
        dest_dir = Path(str(kwargs["local_dir"]))
        dest_dir.mkdir(parents=True, exist_ok=True)
        filename = str(kwargs["filename"])
        dest_file = dest_dir / filename
        dest_file.write_bytes((custom_src / filename).read_bytes())
        return str(dest_file)

    monkeypatch.setattr(esm2_model_mod, "hf_hub_download", _fake_hf_download)
    custom_id = "facebook/esm2_t30_150M_UR50D"
    custom_model = ESM2Model.from_pretrained(custom_id)
    assert custom_model.config.hidden_size == 16
    assert len(calls) == 3
    assert [c["filename"] for c in calls] == ["config.json", "vocab.txt", "model.safetensors"]
    assert all(c["repo_id"] == custom_id for c in calls)
    assert all(c["revision"] is None for c in calls)
    assert all(c["local_dir"] == "models/esm2/facebook__esm2_t30_150M_UR50D" for c in calls)

    # Once populated in the isolated directory, subsequent calls reuse it offline with 0 HF calls.
    monkeypatch.setattr(esm2_model_mod, "hf_hub_download", _forbid_hf_download)
    reused_custom = ESM2Model.from_pretrained(custom_id)
    assert reused_custom.config.hidden_size == 16
    reused_padded = ESM2Model.from_pretrained(f"  {custom_id}  ")
    assert reused_padded.config.hidden_size == 16

    # Explicit revision with local_dir=None isolates under rev__<slug> without clobbering models/esm2.
    calls.clear()
    monkeypatch.setattr(esm2_model_mod, "hf_hub_download", _fake_hf_download)
    rev_model = ESM2Model.from_pretrained(revision="v1.0")
    assert rev_model.config.hidden_size == 16
    assert len(calls) == 3
    assert all(c["repo_id"] == DEFAULT_ESM2_MODEL_ID for c in calls)
    assert all(c["revision"] == "v1.0" for c in calls)
    assert all(c["local_dir"] == "models/esm2/rev__v1.0" for c in calls)

    # Custom model_id + revision nests rev__<slug> inside the model's isolated subdirectory.
    calls.clear()
    ESM2Model.from_pretrained(custom_id, revision="v1.0")
    assert len(calls) == 3
    assert all(c["repo_id"] == custom_id for c in calls)
    assert all(c["revision"] == "v1.0" for c in calls)
    assert all(
        c["local_dir"] == "models/esm2/facebook__esm2_t30_150M_UR50D/rev__v1.0"
        for c in calls
    )

    # Default models/esm2 was never overwritten by custom model_id or revision downloads.
    monkeypatch.setattr(esm2_model_mod, "hf_hub_download", _forbid_hf_download)
    still_default = ESM2Model.from_pretrained()
    assert still_default.config.hidden_size == 8

    # Empty/whitespace model_id (or revision) raises ValueError.
    with pytest.raises(ValueError):
        ESM2Model.from_pretrained("")
    with pytest.raises(ValueError):
        ESM2Model.from_pretrained("   ")
    with pytest.raises(ValueError):
        ESM2Model.from_pretrained(revision="   ")


# ---------------------------------------------------------------------------
# 4. Bucketed Edge Padding Invariants & Scatter Parity
# ---------------------------------------------------------------------------


def test_bucketed_edge_padding_invariants_and_scatter_parity():
    """Verify all 5 bucket-padding invariants, >8192 fallback, guards, and < 1e-6 parity."""
    assert EDGE_BUCKETS == (64, 128, 256, 512, 1024, 2048, 4096, 8192)
    for num_edges, expected_bucket in [
        (0, 64),
        (1, 64),
        (64, 64),
        (65, 128),
        (513, 1024),
        (8192, 8192),
        (8193, 9216),
        (10240, 10240),
        (10241, 11264),
    ]:
        assert select_edge_bucket(num_edges) == expected_bucket

    # Guard N_src == 0 returns empty 0-bucket without emitting out-of-bounds index 0
    pe_zero = pad_edges_to_bucket(
        np.zeros((0,), dtype=np.int32),
        np.zeros((0,), dtype=np.int32),
        n_src=0,
        n_dst=10,
        as_mlx=True,
    )
    assert pe_zero.bucket_size == 0
    assert pe_zero.num_real_edges == 0

    # Empty edges (E == 0) with N_src > 0 pads cleanly to bucket 64 with all-zero mask
    pe_empty = pad_edges_to_bucket(
        np.zeros((0,), dtype=np.int32),
        np.zeros((0,), dtype=np.int32),
        n_src=12,
        n_dst=8,
        edge_vec=np.zeros((0, 3), dtype=np.float32),
        as_mlx=True,
    )
    mx.eval(pe_empty.edge_src, pe_empty.edge_dst, pe_empty.edge_vec, pe_empty.edge_mask)
    assert pe_empty.bucket_size == 64
    assert np.all(np.asarray(pe_empty.edge_mask) == 0.0)
    assert np.all(np.asarray(pe_empty.edge_src) == 0)
    assert np.all(np.asarray(pe_empty.edge_dst) == 8)

    # Non-empty graph + pad_diffdock_edges (upstream [receiver, sender] convention)
    rng = np.random.default_rng(2025)
    n_rec = 40
    n_lig = 24  # Leave nodes 22, 23 intentionally isolated
    num_real = 95

    pos_rec = rng.normal(scale=5.0, size=(n_rec, 3)).astype(np.float32)
    pos_lig = rng.normal(scale=3.0, size=(n_lig, 3)).astype(np.float32)
    receiver_idx = rng.integers(0, n_lig - 2, size=(num_real,), dtype=np.int64)
    sender_idx = rng.integers(0, n_rec, size=(num_real,), dtype=np.int64)
    edge_index = np.stack([receiver_idx, sender_idx], axis=0)
    edge_attr = rng.normal(size=(num_real, 4)).astype(np.float32)

    pe = pad_diffdock_edges(
        edge_index,
        pos_receiver=pos_lig,
        pos_sender=pos_rec,
        edge_attr=edge_attr,
        as_mlx=True,
    )
    mx.eval(
        pe.edge_src,
        pe.edge_dst,
        pe.edge_dst_gather,
        pe.edge_vec,
        pe.edge_dist,
        pe.edge_mask,
        pe.edge_attr,
    )

    assert pe.bucket_size == 128
    assert pe.num_real_edges == num_real
    assert pe.n_src == n_rec
    assert pe.n_dst == n_lig

    # Check all 5 mandatory invariants on padded slice
    assert np.all(np.asarray(pe.edge_src)[num_real:] == 0)
    assert np.all(np.asarray(pe.edge_dst)[num_real:] == n_lig)
    assert np.all(np.asarray(pe.edge_dst_gather)[num_real:] == 0)
    np.testing.assert_array_equal(
        np.asarray(pe.edge_vec)[num_real:],
        np.tile(np.array([[1.0, 0.0, 0.0]], dtype=np.float32), (128 - num_real, 1)),
    )
    np.testing.assert_array_equal(np.asarray(pe.edge_dist)[num_real:], 1.0)
    np.testing.assert_array_equal(np.asarray(pe.edge_mask)[:num_real], 1.0)
    np.testing.assert_array_equal(np.asarray(pe.edge_mask)[num_real:], 0.0)
    np.testing.assert_array_equal(np.asarray(pe.edge_attr)[num_real:], 0.0)

    # Verify spherical harmonics + scatter_sum / scatter_mean parity (< 1e-6) vs unpadded
    sh_irreps = o3.Irreps.spherical_harmonics(2)
    node_feat = mx.array(rng.normal(size=(n_rec, 9)).astype(np.float32))

    sh_pad = o3.spherical_harmonics(
        sh_irreps, pe.edge_vec, normalize=True, normalization="component"
    )
    msg_pad = node_feat[pe.edge_src] * sh_pad
    sum_pad = scatter_sum(msg_pad, pe.edge_dst, dim_size=n_lig, edge_mask=pe.edge_mask)
    mean_pad = scatter_mean(msg_pad, pe.edge_dst, dim_size=n_lig, edge_mask=pe.edge_mask)

    real_vec = mx.array((pos_rec[sender_idx] - pos_lig[receiver_idx]).astype(np.float32))
    sh_unpad = o3.spherical_harmonics(
        sh_irreps, real_vec, normalize=True, normalization="component"
    )
    msg_unpad = node_feat[mx.array(sender_idx.astype(np.int32))] * sh_unpad
    sum_unpad = scatter_sum(msg_unpad, mx.array(receiver_idx.astype(np.int32)), dim_size=n_lig)
    mean_unpad = scatter_mean(msg_unpad, mx.array(receiver_idx.astype(np.int32)), dim_size=n_lig)
    mx.eval(sum_pad, mean_pad, sum_unpad, mean_unpad)

    assert not bool(mx.any(mx.isnan(sum_pad)).item())
    assert not bool(mx.any(mx.isnan(mean_pad)).item())
    np.testing.assert_allclose(
        np.asarray(sum_pad), np.asarray(sum_unpad), rtol=1e-6, atol=1e-6
    )
    np.testing.assert_allclose(
        np.asarray(mean_pad), np.asarray(mean_unpad), rtol=1e-6, atol=1e-6
    )
    # Isolated nodes remain strictly zero
    np.testing.assert_array_equal(np.asarray(sum_pad)[n_lig - 2 :], 0.0)
    np.testing.assert_array_equal(np.asarray(mean_pad)[n_lig - 2 :], 0.0)

    # Also test >8192 fallback bucket (9000 -> 9216) scatter_mean parity < 1e-6
    big_real = 9000
    big_src = rng.integers(0, n_rec, size=(big_real,), dtype=np.int32)
    big_dst = rng.integers(0, n_lig, size=(big_real,), dtype=np.int32)
    big_vec = rng.normal(size=(big_real, 3)).astype(np.float32)
    pe_big = pad_edges_to_bucket(
        big_src, big_dst, n_src=n_rec, n_dst=n_lig, edge_vec=big_vec, as_mlx=True
    )
    assert pe_big.bucket_size == 9216
    sh_big_pad = o3.spherical_harmonics(
        sh_irreps, pe_big.edge_vec, normalize=True, normalization="component"
    )
    mean_big_pad = scatter_mean(
        node_feat[pe_big.edge_src] * sh_big_pad,
        pe_big.edge_dst,
        dim_size=n_lig,
        edge_mask=pe_big.edge_mask,
    )
    sh_big_unpad = o3.spherical_harmonics(
        sh_irreps, mx.array(big_vec), normalize=True, normalization="component"
    )
    mean_big_unpad = scatter_mean(
        node_feat[mx.array(big_src)] * sh_big_unpad,
        mx.array(big_dst),
        dim_size=n_lig,
    )
    mx.eval(mean_big_pad, mean_big_unpad)
    assert not bool(mx.any(mx.isnan(mean_big_pad)).item())
    np.testing.assert_allclose(
        np.asarray(mean_big_pad), np.asarray(mean_big_unpad), rtol=1e-6, atol=1e-6
    )


def test_parse_receptor_pdb_atom_mode_parity_and_validation():
    """atom_mode gates redundant atom extraction while staying bit-for-bit identical to 'all'."""
    from diffdock_mlx.featurization import crop_receptor_to_pocket, resolve_pocket_center

    # 1. Blind mode (centered): bit-for-bit parity on canonical atom_*, pocket/pdb_* are None
    rec_all_c = parse_receptor_pdb(PDB_6MOA, all_atoms=True, center=True, atom_mode="all")
    rec_blind = parse_receptor_pdb(PDB_6MOA, all_atoms=True, center=True, atom_mode="blind")

    assert rec_blind.all_atoms is True
    assert rec_all_c.atom_coords is not None and rec_blind.atom_coords is not None
    assert rec_all_c.atom_features is not None and rec_blind.atom_features is not None
    assert rec_all_c.atom_to_res_index is not None and rec_blind.atom_to_res_index is not None
    assert rec_blind.num_atoms == rec_all_c.atom_coords.shape[0]
    np.testing.assert_array_equal(rec_blind.ca_coords, rec_all_c.ca_coords)
    np.testing.assert_array_equal(rec_blind.original_center, rec_all_c.original_center)
    np.testing.assert_array_equal(rec_blind.residue_features, rec_all_c.residue_features)
    np.testing.assert_array_equal(rec_blind.atom_coords, rec_all_c.atom_coords)
    np.testing.assert_array_equal(rec_blind.atom_features, rec_all_c.atom_features)
    np.testing.assert_array_equal(rec_blind.atom_to_res_index, rec_all_c.atom_to_res_index)
    assert rec_blind.pocket_atom_coords is None
    assert rec_blind.pocket_atom_to_res_index is None
    assert rec_blind.pdb_atom_coords is None
    assert rec_blind.pdb_atom_features is None
    assert rec_blind.pdb_atom_to_res_index is None

    # 2. Pocket mode (uncentered + include_hetatm): bit-for-bit parity on pocket/pdb_* & cropping
    rec_all_u = parse_receptor_pdb(
        PDB_6MOA, all_atoms=True, center=False, include_hetatm=True, atom_mode="all"
    )
    rec_pocket = parse_receptor_pdb(
        PDB_6MOA, all_atoms=True, center=False, include_hetatm=True, atom_mode="pocket"
    )

    assert rec_pocket.all_atoms is True
    assert rec_pocket.atom_coords is None
    assert rec_pocket.atom_features is None
    assert rec_pocket.atom_to_res_index is None
    assert rec_all_u.pocket_atom_coords is not None and rec_pocket.pocket_atom_coords is not None
    assert (
        rec_all_u.pocket_atom_to_res_index is not None
        and rec_pocket.pocket_atom_to_res_index is not None
    )
    assert rec_all_u.pdb_atom_coords is not None and rec_pocket.pdb_atom_coords is not None
    assert rec_all_u.pdb_atom_features is not None and rec_pocket.pdb_atom_features is not None
    assert (
        rec_all_u.pdb_atom_to_res_index is not None
        and rec_pocket.pdb_atom_to_res_index is not None
    )
    assert rec_pocket.num_atoms == rec_all_u.pdb_atom_coords.shape[0]
    np.testing.assert_array_equal(rec_pocket.pocket_atom_coords, rec_all_u.pocket_atom_coords)
    np.testing.assert_array_equal(
        rec_pocket.pocket_atom_to_res_index, rec_all_u.pocket_atom_to_res_index
    )
    np.testing.assert_array_equal(rec_pocket.pdb_atom_coords, rec_all_u.pdb_atom_coords)
    np.testing.assert_array_equal(rec_pocket.pdb_atom_features, rec_all_u.pdb_atom_features)
    np.testing.assert_array_equal(
        rec_pocket.pdb_atom_to_res_index, rec_all_u.pdb_atom_to_res_index
    )
    assert rec_all_u.hetatm_coords is not None and rec_pocket.hetatm_coords is not None
    assert rec_all_u.hetatm_features is not None and rec_pocket.hetatm_features is not None
    np.testing.assert_array_equal(rec_pocket.hetatm_coords, rec_all_u.hetatm_coords)
    np.testing.assert_array_equal(rec_pocket.hetatm_features, rec_all_u.hetatm_features)

    # Bit-for-bit identical crop_receptor_to_pocket output
    center_all, radius_all = resolve_pocket_center(ref_ligand=LIG_6MOA, receptor=rec_all_u)
    center_pkt, radius_pkt = resolve_pocket_center(ref_ligand=LIG_6MOA, receptor=rec_pocket)
    np.testing.assert_array_equal(center_pkt, center_all)
    assert radius_pkt == radius_all

    fake_esm = np.arange(rec_all_u.num_residues * 8, dtype=np.float32).reshape(
        rec_all_u.num_residues, 8
    )
    crop_all, esm_all = crop_receptor_to_pocket(rec_all_u, fake_esm, center_all, radius_all)
    crop_pkt, esm_pkt = crop_receptor_to_pocket(rec_pocket, fake_esm, center_pkt, radius_pkt)

    assert crop_pkt.all_atoms is True
    assert crop_pkt.is_pocket_cropped is True
    assert crop_pkt.sequence == crop_all.sequence
    assert crop_pkt.chain_names == crop_all.chain_names
    assert crop_pkt.chain_sequences == crop_all.chain_sequences
    np.testing.assert_array_equal(crop_pkt.chain_ids, crop_all.chain_ids)
    np.testing.assert_array_equal(crop_pkt.ca_coords, crop_all.ca_coords)
    np.testing.assert_array_equal(crop_pkt.original_center, crop_all.original_center)
    np.testing.assert_array_equal(crop_pkt.residue_features, crop_all.residue_features)
    assert crop_all.atom_coords is not None and crop_pkt.atom_coords is not None
    assert crop_all.atom_features is not None and crop_pkt.atom_features is not None
    assert crop_all.atom_to_res_index is not None and crop_pkt.atom_to_res_index is not None
    np.testing.assert_array_equal(crop_pkt.atom_coords, crop_all.atom_coords)
    np.testing.assert_array_equal(crop_pkt.atom_features, crop_all.atom_features)
    np.testing.assert_array_equal(crop_pkt.atom_to_res_index, crop_all.atom_to_res_index)
    np.testing.assert_array_equal(esm_pkt, esm_all)

    # 3. Invalid atom_mode raises ValueError
    with pytest.raises(ValueError, match="Invalid atom_mode"):
        parse_receptor_pdb(PDB_6MOA, all_atoms=True, atom_mode="foo")


def test_radius_rec_edges_cdist_ckdtree_parity_and_zero_max_neighbors(
    monkeypatch: pytest.MonkeyPatch,
):
    """Verify cdist/cKDTree parity (ties + isolated nodes) and zero-neighbor handling."""
    import diffdock_mlx.featurization.graph as graph_mod
    from diffdock_mlx.featurization.graph import _build_radius_rec_edges

    # 1. Synthetic receptor with:
    #    - 3x3x3 cubic lattice (spacing 3.0 A, shuffled) producing exact equidistant ties
    #    - boundary point at exact distance 5.0 A from (0, 0, 0) (excluded by strict < cutoff)
    #    - isolated pair beyond cutoff (unique nearest neighbor)
    #    - isolated center with 4 equidistant nearest neighbors beyond cutoff (tie-break test)
    rng = np.random.default_rng(7)
    grid = np.array(
        [(x, y, z) for x in (-3.0, 0.0, 3.0) for y in (-3.0, 0.0, 3.0) for z in (-3.0, 0.0, 3.0)],
        dtype=np.float32,
    )
    grid = grid[rng.permutation(len(grid))]
    extras = np.array(
        [
            [5.0, 0.0, 0.0],  # exact cutoff boundary from (0, 0, 0)
            [50.0, 0.0, 0.0],  # isolated pair A
            [57.0, 0.0, 0.0],  # isolated pair B (dist 7.0 > 5.0)
            [100.0, 8.0, 0.0],  # isolated equidistant neighbor 0 (lowest index)
            [100.0, 0.0, 8.0],  # isolated equidistant neighbor 1
            [100.0, -8.0, 0.0],  # isolated equidistant neighbor 2
            [100.0, 0.0, -8.0],  # isolated equidistant neighbor 3
            [100.0, 0.0, 0.0],  # isolated center equidistant (8.0 A) to the 4 above
        ],
        dtype=np.float32,
    )
    coords = np.concatenate([grid, extras], axis=0)
    n_pts = coords.shape[0]
    iso_center = n_pts - 1
    iso_lowest_nbr = n_pts - 5

    # Exact bit-for-bit parity between cdist and cKDTree paths across caps & cutoff=0
    for cap in (2, 4, None):
        edges_cdist = _build_radius_rec_edges(
            coords,
            receptor_radius=5.0,
            c_alpha_max_neighbors=cap,
            _cdist_threshold=n_pts + 1,
        )
        edges_tree = _build_radius_rec_edges(
            coords,
            receptor_radius=5.0,
            c_alpha_max_neighbors=cap,
            _cdist_threshold=0,
        )
        assert edges_cdist.dtype == np.int64 and edges_tree.dtype == np.int64
        np.testing.assert_array_equal(edges_tree, edges_cdist)
        # Isolated center with 4 equidistant neighbors always selects the lowest-index one.
        iso_dst = edges_tree[1, edges_tree[0] == iso_center]
        np.testing.assert_array_equal(iso_dst, np.array([iso_lowest_nbr], dtype=np.int64))

    # Zero-cutoff parity (all nodes isolated -> lowest-index nearest neighbor, no cKDTree error)
    edges_r0_cdist = _build_radius_rec_edges(
        coords, receptor_radius=0.0, c_alpha_max_neighbors=2, _cdist_threshold=n_pts + 1
    )
    edges_r0_tree = _build_radius_rec_edges(
        coords, receptor_radius=0.0, c_alpha_max_neighbors=2, _cdist_threshold=0
    )
    np.testing.assert_array_equal(edges_r0_tree, edges_r0_cdist)

    # Parity holds even when cKDTree.query_ball_point returns reversed (unsorted) neighbor lists
    real_ckdtree = graph_mod.cKDTree

    class _ReversedBallKDTree(real_ckdtree):
        def query_ball_point(self, x, r, *args, **kwargs):
            res = super().query_ball_point(x, r, *args, **kwargs)
            if isinstance(res, list) and res and isinstance(res[0], int):
                return list(reversed(res))
            return [list(reversed(row)) for row in res]

    monkeypatch.setattr(graph_mod, "cKDTree", _ReversedBallKDTree)
    for cap in (2, None):
        edges_cdist = _build_radius_rec_edges(
            coords, receptor_radius=5.0, c_alpha_max_neighbors=cap, _cdist_threshold=n_pts + 1
        )
        edges_tree = _build_radius_rec_edges(
            coords, receptor_radius=5.0, c_alpha_max_neighbors=cap, _cdist_threshold=0
        )
        np.testing.assert_array_equal(edges_tree, edges_cdist)
    monkeypatch.undo()

    # 2. c_alpha_max_neighbors <= 0 returns exact (2, 0) on both cdist and cKDTree paths
    for cap in (0, -1):
        for thresh in (n_pts + 1, 0):
            empty = _build_radius_rec_edges(
                coords,
                receptor_radius=5.0,
                c_alpha_max_neighbors=cap,
                _cdist_threshold=thresh,
            )
            assert empty.shape == (2, 0)
            assert empty.dtype == np.int64

    # 3. build_receptor_graph respects explicit 0 (no falsy fallback to 32/1000) and keeps None defaults
    rec = parse_receptor_pdb(PDB_6MOA, all_atoms=True, center=True)
    for kwargs in (
        {"knn_only_graph": True},
        {"knn_only_graph": False},
        {"pocket_rec_graph": True},
    ):
        rg_zero = build_receptor_graph(
            rec, c_alpha_max_neighbors=0, atom_max_neighbors=0, **kwargs
        )
        assert rg_zero.rec_edge_index.shape == (2, 0)
        assert rg_zero.rec_edge_index.dtype == np.int64
        assert rg_zero.atom_edge_index is not None
        assert rg_zero.atom_edge_index.shape == (2, 0)
        assert rg_zero.atom_edge_index.dtype == np.int64

    rg_blind_none = build_receptor_graph(
        rec, knn_only_graph=True, c_alpha_max_neighbors=None, atom_max_neighbors=None
    )
    assert rg_blind_none.rec_edge_index.shape == (2, rec.num_residues * 32)
    assert rg_blind_none.atom_edge_index is not None
    assert rg_blind_none.atom_edge_index.shape == (
        2,
        rec.num_atoms * min(1000, rec.num_atoms - 1),
    )

    rg_pocket_none = build_receptor_graph(
        rec, pocket_rec_graph=True, c_alpha_max_neighbors=None, atom_max_neighbors=None
    )
    assert rg_pocket_none.rec_edge_index.shape[1] > 0
    assert rg_pocket_none.atom_edge_index is not None
    assert rg_pocket_none.atom_edge_index.shape == (2, rec.num_atoms * 32)


# ---------------------------------------------------------------------------
# 5. Step 1 Hardening: Ligand Readers, PDBQT, Tie-Break, D/DOD, Pocket Graphs & ESM-2
# ---------------------------------------------------------------------------


def test_load_input_mol_long_smiles_stereo_and_expanduser(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
):
    """_load_input_mol handles >255-char SMILES, stereo SMILES, and ~ expansion cleanly."""
    from diffdock_mlx.featurization.ligand import _load_input_mol

    # 1. >255-char valid SMILES must NOT raise OSError(ENAMETOOLONG)
    long_alkane = "C" * 300
    mol_long = _load_input_mol(long_alkane)
    assert mol_long.GetNumAtoms() == 300

    # >255-char invalid SMILES raises ValueError (not OSError)
    with pytest.raises(ValueError, match="could not parse ligand"):
        _load_input_mol("X" * 300)

    # 2. Valid stereo SMILES containing '/' and '\\' parse cleanly
    mol_trans = _load_input_mol("C/C=C/C")
    mol_cis = _load_input_mol("C/C=C\\C")
    assert mol_trans.GetNumAtoms() == 4
    assert mol_cis.GetNumAtoms() == 4

    # Invalid stereo SMILES containing '/' or '\\' raise ValueError (NOT FileNotFoundError)
    for bad_stereo in ("C/C=C\\(invalid", "C/invalid\\smiles"):
        with pytest.raises(ValueError, match="could not parse ligand"):
            _load_input_mol(bad_stereo)

    # 3. Non-existent paths with supported ligand suffixes still raise FileNotFoundError
    with pytest.raises(FileNotFoundError):
        _load_input_mol(str(tmp_path / "does_not_exist.sdf"))

    # 4. '~' expansion works in read_molecule, _load_input_mol, and prepare_ligand_conformer
    monkeypatch.setenv("HOME", str(tmp_path))
    tilde_sdf = tmp_path / "home_lig.sdf"
    tilde_sdf.write_bytes(LIG_6MOA.read_bytes())

    mol_from_str = read_molecule("~/home_lig.sdf")
    mol_from_path = read_molecule(Path("~/home_lig.sdf"))
    mol_from_loader = _load_input_mol("~/home_lig.sdf")
    lig_data = prepare_ligand_conformer("~/home_lig.sdf", seed=42)
    assert mol_from_str.GetNumAtoms() == mol_from_path.GetNumAtoms() == mol_from_loader.GetNumAtoms()
    assert lig_data.num_atoms == 30

    with pytest.raises(FileNotFoundError):
        _load_input_mol("~/missing_home_lig.mol2")


def test_read_molecule_pdbqt_records_elements_and_no_dropped_atoms(tmp_path: Path):
    """PDBQT reader drops zero atoms after ROOT/BRANCH and maps AutoDock & element types."""
    # 1. Multi-atom .pdbqt covering ROOT, ENDROOT, BRANCH, ENDBRANCH, TORSDOF, REMARK,
    #    CRLF endings, HETATM, short lines, AutoDock types (A, Cl/CL, Br/BR, OA, NA, SA,
    #    HD, NS, OS, HS), and standard elements (Na, Fe/FE, Zn, P, F, I).
    pdbqt_records = (
        "REMARK  Name = halogen_aromatic_test\r\n"
        "ROOT\r\n"
        "ATOM      1  C1  LIG A   1       0.000   0.000   0.000  1.00  0.00     0.010 A \r\n"
        "ATOM      2  CL1 LIG A   1       1.750   0.000   0.000  1.00  0.00    -0.050 Cl\r\n"
        "ATOM      3  CL2 LIG A   1       0.000   1.750   0.000  1.00  0.00    -0.050 CL\r\n"
        "ATOM      4  BR1 LIG A   1      -1.900   0.000   0.000  1.00  0.00    -0.040 Br\r\n"
        "ATOM      5  BR2 LIG A   1       0.000  -1.900   0.000  1.00  0.00    -0.040 BR\r\n"
        "ENDROOT\r\n"
        "BRANCH   1   6\r\n"
        "ATOM      6  O1  LIG A   1       0.000   0.000   1.450  1.00  0.00    -0.300 OA\r\n"
        "ATOM      7  H1  LIG A   1       0.800   0.000   1.900  1.00  0.00     0.200 HD\r\n"
        "ATOM      8  N1  LIG A   1       2.000   2.000   2.000  1.00  0.00    -0.250 NA\r\n"
        "ATOM      9  S1  LIG A   1       3.500   2.000   2.000  1.00  0.00    -0.100 SA\r\n"
        "ATOM     10  N2  LIG A   1       5.000   2.000   2.000  1.00  0.00    -0.150 NS\r\n"
        "ATOM     11  O2  LIG A   1       6.500   2.000   2.000  1.00  0.00    -0.200 OS\r\n"
        "ATOM     12  H2  LIG A   1       7.300   2.000   2.000  1.00  0.00     0.150 HS\r\n"
        "HETATM   13  NA1 LIG A   1       9.000   2.000   2.000  1.00  0.00     1.000 Na\r\n"
        "HETATM   14  FE1 LIG A   1      11.000   2.000   2.000  1.00  0.00     2.000 FE\r\n"
        "HETATM   15  P1  LIG A   1      13.000   2.000   2.000  1.00  0.00     0.100 P \r\n"
        "HETATM   16  CL3 LIG A   1      15.000   2.000   2.000  1.00  0.00 -0.10 Cl\r\n"
        "ENDBRANCH   1   6\r\n"
        "TORSDOF 1\r\n"
    )
    pdbqt_path = tmp_path / "ad_types.pdbqt"
    pdbqt_path.write_text(pdbqt_records, encoding="utf-8")

    mol_raw = read_molecule(pdbqt_path, sanitize=False, remove_hs=False)
    expected_z = [6, 17, 17, 35, 35, 8, 1, 7, 16, 7, 8, 1, 11, 26, 15, 17]
    assert mol_raw.GetNumAtoms() == len(expected_z)
    assert [atom.GetAtomicNum() for atom in mol_raw.GetAtoms()] == expected_z

    # Verify padded PDB block places element symbols strictly in columns 77-78 (indices 76:78)
    from diffdock_mlx.featurization.ligand import _pdbqt_lines_to_pdb_block

    pdb_block = _pdbqt_lines_to_pdb_block(pdbqt_records.splitlines(keepends=True))
    emitted_lines = pdb_block.splitlines()
    assert len(emitted_lines) == len(expected_z)
    assert all(len(ln) == 78 for ln in emitted_lines)
    assert emitted_lines[0][76:78] == " C"
    assert emitted_lines[1][76:78] == "Cl"
    assert emitted_lines[4][76:78] == "Br"
    assert emitted_lines[12][76:78] == "Na"
    assert emitted_lines[15][76:78] == "Cl"

    # 2. Chemically valid multi-atom aromatic .pdbqt with ROOT, BRANCH, A, Cl, BR, OA, HD
    #    sanitizes cleanly and strips HD when remove_hs=True.
    valid_pdbqt = (
        "REMARK  valid chlorobromophenol\n"
        "ROOT\n"
        "ATOM      1  C1  UNL     1       1.390   0.000   0.000  1.00  0.00    +0.050 A \n"
        "ATOM      2  C2  UNL     1       0.695   1.204   0.000  1.00  0.00    +0.020 A \n"
        "ATOM      3  C3  UNL     1      -0.695   1.204   0.000  1.00  0.00    +0.030 A \n"
        "ATOM      4  C4  UNL     1      -1.390   0.000   0.000  1.00  0.00    +0.040 A \n"
        "ATOM      5  C5  UNL     1      -0.695  -1.204   0.000  1.00  0.00    +0.020 A \n"
        "ATOM      6  C6  UNL     1       0.695  -1.204   0.000  1.00  0.00    +0.020 A \n"
        "ATOM      7  CL1 UNL     1       1.570   2.720   0.000  1.00  0.00    -0.080 CL\n"
        "ATOM      8  BR1 UNL     1      -1.640   2.840   0.000  1.00  0.00    -0.050 BR\n"
        "ENDROOT\n"
        "BRANCH   1   9\n"
        "ATOM      9  O1  UNL     1       2.750   0.000   0.000  1.00  0.00    -0.350 OA\n"
        "ATOM     10  H1  UNL     1       3.100   0.890   0.000  1.00  0.00    +0.250 HD\n"
        "ENDBRANCH   1   9\n"
        "TORSDOF 1\n"
    )
    valid_path = tmp_path / "chlorobromophenol.pdbqt"
    valid_path.write_text(valid_pdbqt, encoding="utf-8")

    mol_with_h = read_molecule(valid_path, sanitize=True, remove_hs=False)
    assert mol_with_h.GetNumAtoms() == 10
    assert [a.GetAtomicNum() for a in mol_with_h.GetAtoms()] == [6, 6, 6, 6, 6, 6, 17, 35, 8, 1]

    mol_no_h = read_molecule(valid_path, sanitize=True, remove_hs=True)
    assert mol_no_h.GetNumAtoms() == 9
    assert [a.GetAtomicNum() for a in mol_no_h.GetAtoms()] == [6, 6, 6, 6, 6, 6, 17, 35, 8]


def test_get_transformation_mask_multifragment_deterministic_tiebreak():
    """Multi-fragment (>2 component) tied rotatable bridges pick the lowest-index component."""
    # Atom 0 is a disconnected counterion; atoms 1-2-3-4 form a symmetric 4-atom chain.
    # Removing bridge {2, 3} yields 3 components: [0], [1, 2], [3, 4] (tied size 2).
    edge_index_uv = np.array(
        [
            [1, 2, 2, 3, 3, 4],
            [2, 1, 3, 2, 4, 3],
        ],
        dtype=np.int64,
    )
    # Reverse orientation of the bridge pair: (3, 2), (2, 3) instead of (2, 3), (3, 2).
    edge_index_vu = np.array(
        [
            [1, 2, 3, 2, 3, 4],
            [2, 1, 2, 3, 4, 3],
        ],
        dtype=np.int64,
    )

    edge_mask_uv, mask_rotate_uv = get_transformation_mask(5, edge_index_uv)
    edge_mask_vu, mask_rotate_vu = get_transformation_mask(5, edge_index_vu)

    assert int(edge_mask_uv.sum()) == 1
    assert int(edge_mask_vu.sum()) == 1
    expected_rot = np.array([[False, True, True, False, False]], dtype=bool)
    np.testing.assert_array_equal(mask_rotate_uv, expected_rot)
    np.testing.assert_array_equal(mask_rotate_vu, expected_rot)


def test_parse_receptor_pdb_deuterium_tritium_heavy_water_and_expanduser(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
):
    """Deuterium/tritium filter as H, DOD filters as water, and parse_receptor_pdb expands ~."""
    from types import SimpleNamespace

    from diffdock_mlx.featurization.protein import _featurize_pdb_atom

    # 1. Direct _featurize_pdb_atom check for D, T, CD
    for name, elem, expected_z in [
        ("DA", "D", 1),
        ("D1", "d", 1),
        ("TA", "T", 1),
        ("T1", "t", 1),
        ("D2", "", 1),
        ("T2", "", 1),
        ("CD", "CD", 6),
    ]:
        stub = SimpleNamespace(get_name=lambda n=name: n, element=elem)
        feat_row, atomic_num = _featurize_pdb_atom(stub, "ALA")
        assert atomic_num == expected_z
        assert feat_row[1] == expected_z - 1  # 1-based atomic_num -> 0-based index

    # 2. Full PDB parsing with deuterium on polymer & cofactor plus HOH/WAT/DOD waters
    pdb_path = tmp_path / "deuterated_dod.pdb"
    pdb_path.write_text(
        (
            "ATOM      1  N   ALA A   1       0.000   0.000   0.000  1.00 20.00           N  \n"
            "ATOM      2  CA  ALA A   1       1.450   0.000   0.000  1.00 20.00           C  \n"
            "ATOM      3  C   ALA A   1       2.000   1.400   0.000  1.00 20.00           C  \n"
            "ATOM      4  O   ALA A   1       1.300   2.400   0.000  1.00 20.00           O  \n"
            "ATOM      5  CB  ALA A   1       2.000  -0.750   1.200  1.00 20.00           C  \n"
            "ATOM      6  HA  ALA A   1       1.800  -0.500  -0.800  1.00 20.00           H  \n"
            "ATOM      7  DA  ALA A   1       0.800  -0.600  -0.700  1.00 20.00           D  \n"
            "HETATM    8  O   HOH A 101      10.000   0.000   0.000  1.00 20.00           O  \n"
            "HETATM    9  O   WAT A 102      11.000   0.000   0.000  1.00 20.00           O  \n"
            "HETATM   10  O   DOD A 103      12.000   0.000   0.000  1.00 20.00           O  \n"
            "HETATM   11  D1  DOD A 103      12.800   0.000   0.000  1.00 20.00           D  \n"
            "HETATM   12  C1  COF A 201       5.000   0.000   0.000  1.00 20.00           C  \n"
            "HETATM   13  H1  COF A 201       5.800   0.000   0.000  1.00 20.00           H  \n"
            "HETATM   14  D1  COF A 201       4.200   0.000   0.000  1.00 20.00           D  \n"
            "END\n"
        ),
        encoding="utf-8",
    )

    monkeypatch.setenv("HOME", str(tmp_path))
    rec = parse_receptor_pdb(
        "~/deuterated_dod.pdb", all_atoms=True, center=False, include_hetatm=True
    )
    # Polymer heavy atoms: N, CA, C, O, CB (5) — HA and DA excluded from pdb_atom_coords
    assert rec.pdb_atom_coords is not None
    assert rec.pdb_atom_coords.shape == (5, 3)
    assert rec.pocket_atom_coords is not None
    assert rec.pocket_atom_coords.shape == (7, 3)  # PocketSelector keeps all 7 incl. HA/DA
    # Cofactor HETATM: ONLY C1 (1) — HOH, WAT, DOD, H1, and D1 all excluded
    assert rec.hetatm_coords is not None
    assert rec.hetatm_coords.shape == (1, 3)
    np.testing.assert_allclose(rec.hetatm_coords[0], [5.0, 0.0, 0.0], atol=1e-5)
    assert rec.hetatm_features is not None
    assert int(rec.hetatm_features[0, 1]) == 5  # Carbon (Z=6 -> index 5)

    # Path("~/...") also expands properly
    rec_path = parse_receptor_pdb(Path("~/deuterated_dod.pdb"), all_atoms=False, center=False)
    assert rec_path.num_residues == 1


def test_atom_mode_pocket_receptor_works_in_graph_builders():
    """Uncropped atom_mode='pocket' ReceptorData works in all 4 graph.py entry points."""
    lig = prepare_ligand_conformer(LIG_6MOA, seed=42)
    rec_pocket = parse_receptor_pdb(PDB_6MOA, all_atoms=True, center=True, atom_mode="pocket")
    rec_all = parse_receptor_pdb(PDB_6MOA, all_atoms=True, center=True, atom_mode="all")
    rec_blind = parse_receptor_pdb(PDB_6MOA, all_atoms=True, center=True, atom_mode="blind")

    assert rec_pocket.all_atoms is True
    assert rec_pocket.atom_coords is None
    assert rec_pocket.pdb_atom_coords is not None
    assert rec_pocket.pdb_atom_features is not None
    assert rec_pocket.pdb_atom_to_res_index is not None
    n_pdb_atoms = rec_pocket.pdb_atom_coords.shape[0]

    # 1. build_receptor_graph (both k-NN and pocket radius modes, preserving atom_radius kwarg)
    rg_pkt_knn = build_receptor_graph(rec_pocket, atom_radius=5.0, knn_only_graph=True)
    rg_pkt_rad = build_receptor_graph(rec_pocket, atom_radius=5.0, pocket_rec_graph=True)
    for rg in (rg_pkt_knn, rg_pkt_rad):
        assert rg.atom_edge_index is not None and rg.atom_edge_index.shape == (2, n_pdb_atoms * 8)
        assert rg.atom_rec_edge_index is not None and rg.atom_rec_edge_index.shape == (2, n_pdb_atoms)
        np.testing.assert_array_equal(rg.atom_rec_edge_index[1], rec_pocket.pdb_atom_to_res_index)

    # 2. crop_beyond (both all_residues_kept=True and partial crop)
    cropped_all = crop_beyond(lig.pos, rec_pocket, rg_pkt_knn, cutoff=500.0, all_atoms=True)
    assert cropped_all.all_residues_kept is True
    assert cropped_all.atom_coords is not None
    np.testing.assert_array_equal(cropped_all.atom_coords, rec_pocket.pdb_atom_coords)
    assert cropped_all.atom_features is not None
    np.testing.assert_array_equal(cropped_all.atom_features, rec_pocket.pdb_atom_features)
    assert cropped_all.atom_to_res_index is not None
    np.testing.assert_array_equal(cropped_all.atom_to_res_index, rec_pocket.pdb_atom_to_res_index)

    shifted_pos = lig.pos + np.array([[25.0, 0.0, 0.0]], dtype=np.float32)
    cropped_part = crop_beyond(shifted_pos, rec_pocket, rg_pkt_knn, cutoff=20.3, all_atoms=True)
    assert cropped_part.all_residues_kept is False
    assert cropped_part.atom_coords is not None and 0 < cropped_part.atom_coords.shape[0] < n_pdb_atoms
    assert cropped_part.atom_features is not None
    assert cropped_part.atom_features.shape[0] == cropped_part.atom_coords.shape[0]
    assert cropped_part.atom_rec_edge_index is not None
    assert int(cropped_part.atom_rec_edge_index[1].max()) < cropped_part.ca_coords.shape[0]

    # 3. build_confidence_graph (uncropped and cropped)
    cg_uncropped = build_confidence_graph(
        lig, rec_pocket, rg_pkt_knn, lig.pos, crop_beyond_cutoff=None
    )
    np.testing.assert_array_equal(cg_uncropped.atom_pos, rec_pocket.pdb_atom_coords)
    np.testing.assert_array_equal(cg_uncropped.atom_features, rec_pocket.pdb_atom_features)
    assert cg_uncropped.ar_edge_index.shape == (2, n_pdb_atoms)

    cg_cropped = build_confidence_graph(
        lig, rec_pocket, rg_pkt_knn, shifted_pos, crop_beyond_cutoff=20.3
    )
    assert cg_cropped.all_residues_kept is False
    assert cg_cropped.atom_pos.shape[0] == cropped_part.atom_coords.shape[0]

    # 4. build_all_atom_score_graph (uncropped and cropped)
    aa_uncropped = build_all_atom_score_graph(
        lig, rec_pocket, rg_pkt_rad, lig.pos, tr_sigma=1.5, crop_beyond_cutoff=None
    )
    np.testing.assert_array_equal(aa_uncropped.atom_pos, rec_pocket.pdb_atom_coords)
    np.testing.assert_array_equal(aa_uncropped.atom_features, rec_pocket.pdb_atom_features)
    assert aa_uncropped.ar_edge_index.shape == (2, n_pdb_atoms)

    aa_cropped = build_all_atom_score_graph(
        lig, rec_pocket, rg_pkt_rad, shifted_pos, tr_sigma=0.0, crop_beyond_cutoff=20.3
    )
    assert aa_cropped.all_residues_kept is False
    assert aa_cropped.atom_pos.shape[0] == cropped_part.atom_coords.shape[0]

    # 5. Bit-exact preservation for atom_mode='all' vs atom_mode='blind'
    rg_all = build_receptor_graph(rec_all, knn_only_graph=True)
    rg_blind = build_receptor_graph(rec_blind, knn_only_graph=True)
    assert rg_all.atom_edge_index is not None and rg_blind.atom_edge_index is not None
    assert rg_all.atom_rec_edge_index is not None and rg_blind.atom_rec_edge_index is not None
    np.testing.assert_array_equal(rg_all.atom_edge_index, rg_blind.atom_edge_index)
    np.testing.assert_array_equal(rg_all.atom_rec_edge_index, rg_blind.atom_rec_edge_index)

    cg_all = build_confidence_graph(lig, rec_all, rg_all, lig.pos, crop_beyond_cutoff=None)
    cg_blind = build_confidence_graph(lig, rec_blind, rg_blind, lig.pos, crop_beyond_cutoff=None)
    np.testing.assert_array_equal(cg_all.atom_pos, cg_blind.atom_pos)
    np.testing.assert_array_equal(cg_all.atom_features, cg_blind.atom_features)
    np.testing.assert_array_equal(cg_all.la_edge_index, cg_blind.la_edge_index)

    aa_all = build_all_atom_score_graph(
        lig, rec_all, rg_all, lig.pos, tr_sigma=1.0, crop_beyond_cutoff=None
    )
    aa_blind = build_all_atom_score_graph(
        lig, rec_blind, rg_blind, lig.pos, tr_sigma=1.0, crop_beyond_cutoff=None
    )
    np.testing.assert_array_equal(aa_all.atom_pos, aa_blind.atom_pos)
    np.testing.assert_array_equal(aa_all.atom_features, aa_blind.atom_features)
    np.testing.assert_array_equal(aa_all.la_edge_index, aa_blind.la_edge_index)


def test_esm2_edge_cases_mask_pad_literal_pad_and_bfloat16():
    """ESM-2 handles 100% <mask>, 100% <pad>, literal <pad> sequences, and bfloat16 weights."""
    from diffdock_mlx.esm2.model import ESM2Config, map_hf_esm2_weights

    cfg = ESM2Config(
        vocab_size=len(DEFAULT_ESM2_VOCAB),
        hidden_size=8,
        num_hidden_layers=1,
        num_attention_heads=2,
        intermediate_size=16,
        token_dropout=True,
    )
    model = ESM2Model(config=cfg)

    # Populate deterministic non-zero weights so attention & pad masking have real numerical effect.
    rng = np.random.default_rng(123)
    head_dim = cfg.head_dim
    inv_freq = 1.0 / (10000.0 ** (np.arange(0, head_dim, 2, dtype=np.float32) / head_dim))
    p = "esm.encoder.layer.0"
    raw_bf16: dict[str, mx.array] = {
        "esm.embeddings.word_embeddings.weight": mx.array(
            rng.normal(scale=0.5, size=(cfg.vocab_size, cfg.hidden_size)).astype(np.float32),
            dtype=mx.bfloat16,
        ),
        "esm.encoder.emb_layer_norm_after.weight": mx.ones((cfg.hidden_size,), dtype=mx.bfloat16),
        "esm.encoder.emb_layer_norm_after.bias": mx.zeros((cfg.hidden_size,), dtype=mx.bfloat16),
        f"{p}.attention.self.rotary_embeddings.inv_freq": mx.array(inv_freq, dtype=mx.bfloat16),
        f"{p}.attention.LayerNorm.weight": mx.ones((cfg.hidden_size,), dtype=mx.bfloat16),
        f"{p}.attention.LayerNorm.bias": mx.zeros((cfg.hidden_size,), dtype=mx.bfloat16),
        f"{p}.LayerNorm.weight": mx.ones((cfg.hidden_size,), dtype=mx.bfloat16),
        f"{p}.LayerNorm.bias": mx.zeros((cfg.hidden_size,), dtype=mx.bfloat16),
        f"{p}.intermediate.dense.weight": mx.array(
            rng.normal(scale=0.3, size=(cfg.intermediate_size, cfg.hidden_size)).astype(np.float32),
            dtype=mx.bfloat16,
        ),
        f"{p}.intermediate.dense.bias": mx.zeros((cfg.intermediate_size,), dtype=mx.bfloat16),
        f"{p}.output.dense.weight": mx.array(
            rng.normal(scale=0.3, size=(cfg.hidden_size, cfg.intermediate_size)).astype(np.float32),
            dtype=mx.bfloat16,
        ),
        f"{p}.output.dense.bias": mx.zeros((cfg.hidden_size,), dtype=mx.bfloat16),
    }
    for sub in ("self.query", "self.key", "self.value", "output.dense"):
        raw_bf16[f"{p}.attention.{sub}.weight"] = mx.array(
            rng.normal(scale=0.3, size=(cfg.hidden_size, cfg.hidden_size)).astype(np.float32),
            dtype=mx.bfloat16,
        )
        raw_bf16[f"{p}.attention.{sub}.bias"] = mx.array(
            rng.normal(scale=0.1, size=(cfg.hidden_size,)).astype(np.float32),
            dtype=mx.bfloat16,
        )

    # 1. bfloat16 weights (including rotary_embeddings.inv_freq) map cleanly to float32
    mapped = map_hf_esm2_weights(raw_bf16, num_layers=1)
    assert all(arr.dtype == mx.float32 for _, arr in mapped)
    rope_dict = dict(mapped)
    rope_freqs = np.asarray(rope_dict["layers.0.self_attn.rope_freqs"])
    assert np.all(np.isfinite(rope_freqs)) and np.all(rope_freqs > 0.0)
    model.load_weights(mapped, strict=True)
    model.eval()
    mx.eval(model.parameters())

    # 2. 100% <mask> (with and without trailing <pad>) produces finite outputs (no 0/0 NaN)
    all_mask = mx.full((1, 4), cfg.mask_token_id, dtype=mx.int32)
    mask_plus_pad = mx.array(
        [[cfg.mask_token_id, cfg.mask_token_id, cfg.pad_token_id, cfg.pad_token_id]],
        dtype=mx.int32,
    )
    out_all_mask = model(all_mask)
    out_mask_pad = model(mask_plus_pad)
    mx.eval(out_all_mask, out_mask_pad)
    assert np.all(np.isfinite(np.asarray(out_all_mask)))
    assert np.all(np.isfinite(np.asarray(out_mask_pad)))

    # 3. 100% <pad> produces finite outputs (no all-(-inf) SDPA softmax NaN)
    all_pad = mx.full((1, 4), cfg.pad_token_id, dtype=mx.int32)
    out_all_pad = model(all_pad)
    mx.eval(out_all_pad)
    assert np.all(np.isfinite(np.asarray(out_all_pad)))

    # Mixed batch [normal, 100% <mask>, 100% <pad>]: normal row stays identical to solo run
    normal_row = mx.array([[0, 4, 5, 2]], dtype=mx.int32)
    out_normal_solo = model(normal_row)
    mixed_batch = mx.concatenate([normal_row, all_mask, all_pad], axis=0)
    out_mixed = model(mixed_batch)
    mx.eval(out_normal_solo, out_mixed)
    assert np.all(np.isfinite(np.asarray(out_mixed)))
    np.testing.assert_allclose(
        np.asarray(out_mixed[0]), np.asarray(out_normal_solo[0]), rtol=1e-5, atol=1e-5
    )

    # 4. Literal <pad> in embed_sequence and equal-length embed_chains applies pad masking
    seq_literal_pad = "MK<pad>AY"
    tok_ids = model.tokenizer.encode(seq_literal_pad, add_special_tokens=True)
    tok_arr = mx.array([tok_ids], dtype=mx.int32)
    ref_masked = model(tok_arr, has_padding=True)[0, 1:-1]
    ref_unmasked = model(tok_arr, has_padding=False)[0, 1:-1]
    emb_seq = model.embed_sequence(seq_literal_pad)
    emb_chains_solo = model.embed_chains([seq_literal_pad])[0]
    emb_chains_equal_len = model.embed_chains([seq_literal_pad, "ACDEF"])[0]
    mx.eval(ref_masked, ref_unmasked, emb_seq)

    ref_masked_np = np.asarray(ref_masked, dtype=np.float32)
    ref_unmasked_np = np.asarray(ref_unmasked, dtype=np.float32)
    assert not np.allclose(ref_masked_np, ref_unmasked_np, atol=1e-4)
    np.testing.assert_allclose(np.asarray(emb_seq), ref_masked_np, rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(emb_chains_solo, ref_masked_np, rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(emb_chains_equal_len, ref_masked_np, rtol=1e-5, atol=1e-5)


# ---------------------------------------------------------------------------
# 6. Step 2.2 Featurization Deduplication & Coupled 3C Fix Tests
# ---------------------------------------------------------------------------


def _make_synthetic_receptor(
    ca_coords: np.ndarray,
    *,
    atom_coords: np.ndarray | None = None,
    atom_to_res: np.ndarray | None = None,
    pocket_atom_coords: np.ndarray | None = None,
    pocket_atom_to_res: np.ndarray | None = None,
) -> Any:
    """Build a minimal synthetic ``ReceptorData`` for deterministic unit tests."""
    from diffdock_mlx.featurization import ReceptorData

    n_res = int(ca_coords.shape[0])
    atom_feats = (
        np.zeros((atom_coords.shape[0], 4), dtype=np.int64)
        if atom_coords is not None
        else None
    )
    return ReceptorData(
        ca_coords=np.asarray(ca_coords, dtype=np.float32),
        original_center=np.zeros((1, 3), dtype=np.float32),
        residue_features=np.zeros((n_res, 1), dtype=np.int64),
        sequence="A" * n_res,
        chain_names=["A"],
        chain_sequences=["A" * n_res],
        chain_ids=np.zeros((n_res,), dtype=np.int64),
        atom_coords=(
            np.asarray(atom_coords, dtype=np.float32) if atom_coords is not None else None
        ),
        atom_features=atom_feats,
        atom_to_res_index=(
            np.asarray(atom_to_res, dtype=np.int64) if atom_to_res is not None else None
        ),
        pocket_atom_coords=(
            np.asarray(pocket_atom_coords, dtype=np.float32)
            if pocket_atom_coords is not None
            else None
        ),
        pocket_atom_to_res_index=(
            np.asarray(pocket_atom_to_res, dtype=np.int64)
            if pocket_atom_to_res is not None
            else None
        ),
    )


def test_build_confidence_graph_tr_sigma_crop_beyond_fix():
    """build_confidence_graph includes tr_sigma * cross_cutoff_weight in crop_beyond_cutoff."""
    lig = prepare_ligand_conformer("CC", seed=42)
    lig_pos = np.array([[0.0, 0.0, 0.0], [1.5, 0.0, 0.0]], dtype=np.float32)

    # Three residues at x=10 (within 20), x=25 (in (20, 35)), and x=45 (beyond 35).
    ca_coords = np.array(
        [[10.0, 0.0, 0.0], [25.0, 0.0, 0.0], [45.0, 0.0, 0.0]], dtype=np.float32
    )
    atom_coords = np.array(
        [
            [10.0, 0.0, 0.0],
            [10.5, 1.0, 0.0],
            [25.0, 0.0, 0.0],
            [25.5, 1.0, 0.0],
            [45.0, 0.0, 0.0],
            [45.5, 1.0, 0.0],
        ],
        dtype=np.float32,
    )
    atom_to_res = np.array([0, 0, 1, 1, 2, 2], dtype=np.int64)
    rec = _make_synthetic_receptor(ca_coords, atom_coords=atom_coords, atom_to_res=atom_to_res)
    rg = build_receptor_graph(rec, c_alpha_max_neighbors=2, atom_max_neighbors=2)

    # At tr_sigma=0.0, crop cutoff = 20.0 -> only residue 0 is kept.
    cg_t0 = build_confidence_graph(
        lig, rec, rg, lig_pos, tr_sigma=0.0, crop_beyond_cutoff=20.0, cross_cutoff_weight=3.0
    )
    np.testing.assert_array_equal(cg_t0.residues_to_keep, np.array([True, False, False]))
    assert cg_t0.all_residues_kept is False
    assert cg_t0.rec_pos.shape == (1, 3)

    # At tr_sigma=5.0, crop cutoff = 5.0 * 3.0 + 20.0 = 35.0 -> residues 0 AND 1 are kept
    # (residue 1 at x=25 was previously cropped out by the bug).
    cg_t5 = build_confidence_graph(
        lig, rec, rg, lig_pos, tr_sigma=5.0, crop_beyond_cutoff=20.0, cross_cutoff_weight=3.0
    )
    aa_t5 = build_all_atom_score_graph(
        lig, rec, rg, lig_pos, tr_sigma=5.0, crop_beyond_cutoff=20.0, cross_cutoff_weight=3.0
    )
    sg_t5 = build_score_graph(
        lig, rec, rg, lig_pos, tr_sigma=5.0, crop_beyond_cutoff=20.0, cross_cutoff_weight=3.0
    )
    np.testing.assert_array_equal(cg_t5.residues_to_keep, np.array([True, True, False]))
    assert cg_t5.all_residues_kept is False
    assert cg_t5.rec_pos.shape == (2, 3)
    assert cg_t5.atom_pos.shape == (4, 3)
    assert 1 in set(cg_t5.lr_edge_index[1].tolist())

    # Exact parity across all shared fields with build_all_atom_score_graph & build_score_graph.
    for field in (
        "lig_pos",
        "rec_pos",
        "rec_residue_features",
        "residues_to_keep",
        "lig_edge_index",
        "lig_edge_attr",
        "rec_edge_index",
        "lr_edge_index",
    ):
        np.testing.assert_array_equal(getattr(cg_t5, field), getattr(aa_t5, field))
        np.testing.assert_array_equal(getattr(cg_t5, field), getattr(sg_t5, field))
    for field in ("atom_pos", "atom_features", "atom_edge_index", "la_edge_index", "ar_edge_index"):
        np.testing.assert_array_equal(getattr(cg_t5, field), getattr(aa_t5, field))
    assert cg_t5.cross_cutoff == aa_t5.cross_cutoff == sg_t5.cross_cutoff == 35.0

    # All-atom validation errors preserve public caller names.
    rec_ca_only = _make_synthetic_receptor(ca_coords)
    rg_ca_only = build_receptor_graph(rec_ca_only, c_alpha_max_neighbors=2)
    with pytest.raises(ValueError, match="build_confidence_graph requires ReceptorData"):
        build_confidence_graph(lig, rec_ca_only, rg_ca_only, lig_pos)
    with pytest.raises(ValueError, match="build_all_atom_score_graph requires ReceptorData"):
        build_all_atom_score_graph(lig, rec_ca_only, rg_ca_only, lig_pos, tr_sigma=1.0)
    with pytest.raises(ValueError, match="build_confidence_graph requires ReceptorGraph"):
        build_confidence_graph(lig, rec, rg_ca_only, lig_pos)


def test_radius_graph_and_radius_parity():
    """Verify radius_graph, radius, and knn_graph edge direction, caps, ties, and empty guards."""
    from diffdock_mlx.featurization import knn_graph, radius, radius_graph

    # 1. radius_graph: equidistant ties, exact boundary (dist == 2.0 excluded), isolated node
    pts = np.array(
        [
            [0.0, 0.0, 0.0],  # 0: origin
            [1.0, 0.0, 0.0],  # 1: dist 1.0 from 0
            [0.0, 1.0, 0.0],  # 2: dist 1.0 from 0 (tie with 1, 3)
            [-1.0, 0.0, 0.0],  # 3: dist 1.0 from 0
            [2.0, 0.0, 0.0],  # 4: exact boundary dist == 2.0 from 0 (strictly excluded)
            [20.0, 0.0, 0.0],  # 5: isolated
        ],
        dtype=np.float32,
    )

    def _ref_radius(
        x: np.ndarray,
        y: np.ndarray,
        r: float,
        *,
        exclude_self: bool,
        max_nbrs: int,
        flow: str,
    ) -> np.ndarray:
        rows_r: list[np.ndarray] = []
        cols_r: list[np.ndarray] = []
        r32 = np.float32(r)
        for i in range(y.shape[0]):
            d = np.linalg.norm(x - y[i], axis=-1).astype(np.float32)
            cand = np.nonzero(d < r32)[0].astype(np.int64)
            if exclude_self:
                cand = cand[cand != i]
            if cand.size == 0:
                continue
            order = np.lexsort((cand, d[cand]))[:max_nbrs]
            nbrs = cand[order]
            rows_r.append(np.full((nbrs.size,), i, dtype=np.int64))
            cols_r.append(nbrs)
        if not rows_r:
            return np.zeros((2, 0), dtype=np.int64)
        row, col = np.concatenate(rows_r), np.concatenate(cols_r)
        return np.stack([col, row] if flow == "source_to_target" else [row, col], axis=0)

    for loop in (False, True):
        for max_nbrs in (2, 10):
            s2t = radius_graph(
                pts, 2.0, loop=loop, max_num_neighbors=max_nbrs, flow="source_to_target"
            )
            t2s = radius_graph(
                pts, 2.0, loop=loop, max_num_neighbors=max_nbrs, flow="target_to_source"
            )
            expected_s2t = _ref_radius(
                pts, pts, 2.0, exclude_self=not loop, max_nbrs=max_nbrs, flow="source_to_target"
            )
            expected_t2s = _ref_radius(
                pts, pts, 2.0, exclude_self=not loop, max_nbrs=max_nbrs, flow="target_to_source"
            )
            assert s2t.dtype == np.int64 and t2s.dtype == np.int64
            np.testing.assert_array_equal(s2t, expected_s2t)
            np.testing.assert_array_equal(t2s, expected_t2s)
            np.testing.assert_array_equal(s2t[[1, 0]], t2s)

    # Specifically check tie-break & self-loop ordering at node 0 with cap=2
    no_loop_cap2 = radius_graph(pts, 2.0, loop=False, max_num_neighbors=2, flow="target_to_source")
    np.testing.assert_array_equal(no_loop_cap2[1, no_loop_cap2[0] == 0], np.array([1, 2]))
    with_loop_cap2 = radius_graph(pts, 2.0, loop=True, max_num_neighbors=2, flow="target_to_source")
    np.testing.assert_array_equal(with_loop_cap2[1, with_loop_cap2[0] == 0], np.array([0, 1]))

    # Invalid flow raises ValueError (including on empty inputs) for radius_graph & knn_graph
    empty_pts = np.zeros((0, 3), dtype=np.float32)
    for bad_pts in (pts, empty_pts):
        with pytest.raises(ValueError, match="flow must be"):
            radius_graph(bad_pts, 2.0, flow="invalid")
        with pytest.raises(ValueError, match="flow must be"):
            knn_graph(bad_pts, 2, flow="invalid")

    # Empty / degenerate radius_graph cases
    for res in (
        radius_graph(empty_pts, 2.0),
        radius_graph(pts, 0.0),
        radius_graph(pts, -1.0),
        radius_graph(pts, 2.0, max_num_neighbors=0),
        radius_graph(pts, 0.5, loop=False),
    ):
        assert res.shape == (2, 0) and res.dtype == np.int64

    # 2. Bipartite radius: flow=[y_idx, x_idx], self-coincidence kept, caps, empty inputs
    y_pts = np.array(
        [
            [0.0, 0.0, 0.0],  # 0: coincident with pts[0], dist 1.0 to pts[1,2,3], dist 2.0 to 4
            [1.0, 0.5, 0.0],  # 1: close to pts[1], pts[0], pts[2], pts[4]
            [99.0, 0.0, 0.0],  # 2: no neighbors
        ],
        dtype=np.float32,
    )
    for max_nbrs in (2, 10):
        bi = radius(pts, y_pts, 2.0, max_num_neighbors=max_nbrs)
        expected_bi = _ref_radius(
            pts, y_pts, 2.0, exclude_self=False, max_nbrs=max_nbrs, flow="target_to_source"
        )
        assert bi.dtype == np.int64
        np.testing.assert_array_equal(bi, expected_bi)

    # Check row 0 = y_idx, row 1 = x_idx and coincident point (0, 0) is retained
    bi_cap2 = radius(pts, y_pts, 2.0, max_num_neighbors=2)
    np.testing.assert_array_equal(bi_cap2[1, bi_cap2[0] == 0], np.array([0, 1]))
    assert 2 not in set(bi_cap2[0].tolist())

    # Aliasing x is y in radius matches radius_graph(..., loop=True, flow='target_to_source')
    np.testing.assert_array_equal(
        radius(pts, pts, 2.0, max_num_neighbors=3),
        radius_graph(pts, 2.0, loop=True, max_num_neighbors=3, flow="target_to_source"),
    )

    # Empty / degenerate bipartite radius cases
    for res in (
        radius(empty_pts, y_pts, 2.0),
        radius(pts, empty_pts, 2.0),
        radius(pts, y_pts, 0.0),
        radius(pts, y_pts, 2.0, max_num_neighbors=0),
        radius(pts, np.array([[50.0, 50.0, 50.0]], dtype=np.float32), 2.0),
    ):
        assert res.shape == (2, 0) and res.dtype == np.int64

    # knn_graph both flow directions stay exact row-swaps
    knn_s2t = knn_graph(pts, k=2, loop=False, flow="source_to_target")
    knn_t2s = knn_graph(pts, k=2, loop=False, flow="target_to_source")
    np.testing.assert_array_equal(knn_s2t[[1, 0]], knn_t2s)


def test_pad_edges_to_bucket_mlx_numpy_parity_and_lazy_import():
    """pad_edges_to_bucket matches exactly between as_mlx=False/True and keeps mlx.core lazy."""
    rng = np.random.default_rng(99)
    edge_src = rng.integers(0, 10, size=(20,), dtype=np.int32)
    edge_dst = rng.integers(0, 8, size=(20,), dtype=np.int32)
    edge_vec = rng.normal(size=(20, 3)).astype(np.float32)
    edge_attr = rng.normal(size=(20, 4)).astype(np.float32)

    for vec_arg, attr_arg in ((edge_vec, edge_attr), (None, None)):
        pe_np = pad_edges_to_bucket(
            edge_src, edge_dst, n_src=10, n_dst=8,
            edge_vec=vec_arg, edge_attr=attr_arg, as_mlx=False,
        )
        pe_mx = pad_edges_to_bucket(
            edge_src, edge_dst, n_src=10, n_dst=8,
            edge_vec=vec_arg, edge_attr=attr_arg, as_mlx=True,
        )
        assert pe_np.num_real_edges == pe_mx.num_real_edges == 20
        assert pe_np.bucket_size == pe_mx.bucket_size == 64
        assert pe_np.n_src == pe_mx.n_src == 10
        assert pe_np.n_dst == pe_mx.n_dst == 8

        for field, np_dtype, mx_dtype in (
            ("edge_src", np.int32, mx.int32),
            ("edge_dst", np.int32, mx.int32),
            ("edge_dst_gather", np.int32, mx.int32),
            ("edge_vec", np.float32, mx.float32),
            ("edge_dist", np.float32, mx.float32),
            ("edge_mask", np.float32, mx.float32),
        ):
            a_np = getattr(pe_np, field)
            a_mx = getattr(pe_mx, field)
            assert isinstance(a_np, np.ndarray) and a_np.dtype == np_dtype
            assert isinstance(a_mx, mx.array) and a_mx.dtype == mx_dtype
            mx.eval(a_mx)
            np.testing.assert_array_equal(np.asarray(a_mx), a_np)

        if attr_arg is None:
            assert pe_np.edge_attr is None and pe_mx.edge_attr is None
        else:
            assert isinstance(pe_np.edge_attr, np.ndarray) and pe_np.edge_attr.dtype == np.float32
            assert isinstance(pe_mx.edge_attr, mx.array) and pe_mx.edge_attr.dtype == mx.float32
            mx.eval(pe_mx.edge_attr)
            np.testing.assert_array_equal(np.asarray(pe_mx.edge_attr), pe_np.edge_attr)

    # Subprocess check: importing graph.py + pad_edges_to_bucket(as_mlx=False) does NOT load mlx
    code = (
        "import sys, numpy as np; "
        "import diffdock_mlx.featurization.graph as g; "
        "pe = g.pad_edges_to_bucket(np.array([0], np.int32), np.array([0], np.int32), "
        "2, 2, as_mlx=False); "
        "assert isinstance(pe.edge_src, np.ndarray); "
        "loaded = [m for m in sys.modules if m == 'mlx' or m.startswith('mlx.')]; "
        "assert not loaded, f'Unexpected mlx imports: {loaded}'"
    )
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)
    assert proc.returncode == 0, proc.stderr


def test_crop_beyond_modes_and_uncropped_step_builders():
    """Verify crop_beyond (blind, all-atom, atom_mode='pocket') and crop_beyond_cutoff=None."""
    lig = prepare_ligand_conformer(LIG_6MOA, seed=42)
    shifted = lig.pos + np.array([[25.0, 0.0, 0.0]], dtype=np.float32)

    rec_blind = parse_receptor_pdb(PDB_6MOA, all_atoms=False, center=True)
    rg_blind = build_receptor_graph(rec_blind, knn_only_graph=True)

    # 1. Blind mode (all_atoms=False): all_kept=True and partial crop
    cb_blind_all = crop_beyond(lig.pos, rec_blind, rg_blind, cutoff=500.0, all_atoms=False)
    assert cb_blind_all.all_residues_kept is True
    assert cb_blind_all.ca_coords.shape == rec_blind.ca_coords.shape
    assert cb_blind_all.atom_coords is None and cb_blind_all.atom_edge_index is None

    cb_blind_part = crop_beyond(shifted, rec_blind, rg_blind, cutoff=20.3, all_atoms=False)
    assert cb_blind_part.all_residues_kept is False
    assert 0 < cb_blind_part.ca_coords.shape[0] < rec_blind.num_residues
    assert cb_blind_part.atom_coords is None and cb_blind_part.atom_rec_edge_index is None

    # 2. All-atom & atom_mode="pocket" (all_kept=True & partial crop)
    for mode in ("all", "pocket"):
        rec_aa = parse_receptor_pdb(PDB_6MOA, all_atoms=True, center=True, atom_mode=mode)
        rg_aa = build_receptor_graph(rec_aa, knn_only_graph=True)
        expected_atoms = rec_aa.atom_coords if mode == "all" else rec_aa.pdb_atom_coords
        assert expected_atoms is not None

        cb_full = crop_beyond(lig.pos, rec_aa, rg_aa, cutoff=500.0, all_atoms=True)
        assert cb_full.all_residues_kept is True
        assert cb_full.atom_coords is not None and cb_full.atom_rec_edge_index is not None
        np.testing.assert_array_equal(cb_full.atom_coords, expected_atoms)

        cb_part = crop_beyond(shifted, rec_aa, rg_aa, cutoff=20.3, all_atoms=True)
        assert cb_part.all_residues_kept is False
        assert cb_part.atom_coords is not None and cb_part.atom_rec_edge_index is not None
        assert 0 < cb_part.atom_coords.shape[0] < expected_atoms.shape[0]
        assert int(cb_part.atom_rec_edge_index[1].max()) < cb_part.ca_coords.shape[0]

        # Missing atom edges on ReceptorGraph raises ValueError on both all_kept and partial paths
        for cutoff_val in (500.0, 20.3):
            with pytest.raises(ValueError, match="crop_beyond\\(all_atoms=True\\)"):
                crop_beyond(shifted, rec_aa, rg_blind, cutoff=cutoff_val, all_atoms=True)

    # 3. crop_beyond_cutoff=None retains all residues across all 3 step graph builders
    rec_all = parse_receptor_pdb(PDB_6MOA, all_atoms=True, center=True)
    rg_all = build_receptor_graph(rec_all, knn_only_graph=True)
    sg_none = build_score_graph(
        lig, rec_all, rg_all, shifted, tr_sigma=0.5, crop_beyond_cutoff=None
    )
    cg_none = build_confidence_graph(lig, rec_all, rg_all, shifted, crop_beyond_cutoff=None)
    aa_none = build_all_atom_score_graph(
        lig, rec_all, rg_all, shifted, tr_sigma=0.5, crop_beyond_cutoff=None
    )
    for g in (sg_none, cg_none, aa_none):
        assert g.all_residues_kept is True
        assert bool(np.all(g.residues_to_keep))
        assert g.rec_pos.shape == rec_all.ca_coords.shape


def test_pick_atom_altloc_parity_and_crop_receptor_to_pocket_fallbacks():
    """Verify _pick_atom altloc parity and crop_receptor_to_pocket coordinate fallbacks."""
    from types import SimpleNamespace

    from diffdock_mlx.featurization import crop_receptor_to_pocket
    from diffdock_mlx.featurization.protein import _pick_atom, _resolve_atom

    def _ordered(altloc: str) -> Any:
        return SimpleNamespace(is_disordered=lambda: False, get_altloc=lambda: altloc)

    def _disordered(children: dict[str, Any], selected: Any) -> Any:
        return SimpleNamespace(
            is_disordered=lambda: True, child_dict=children, selected_child=selected
        )

    a_blank, a_a, a_b, a_c = _ordered(" "), _ordered("A"), _ordered("B"), _ordered("C")
    residue = {
        "CA_BLANK": a_blank,
        "CA_A": a_a,
        "CA_B": a_b,
        "DIS_BLANK_A": _disordered({" ": a_blank, "A": a_a, "B": a_b}, a_b),
        "DIS_A_B": _disordered({"A": a_a, "B": a_b}, a_b),
        "DIS_BC": _disordered({"B": a_b, "C": a_c}, a_c),
    }

    assert _pick_atom(residue, "MISSING") is None
    expected_picks = {
        "CA_BLANK": a_blank,
        "CA_A": a_a,
        "CA_B": None,
        "DIS_BLANK_A": a_blank,
        "DIS_A_B": a_a,
        "DIS_BC": a_c,
    }
    for name, expected in expected_picks.items():
        picked = _pick_atom(residue, name)
        assert picked is expected
        assert picked is _resolve_atom(residue[name])

    # crop_receptor_to_pocket selection hierarchy:
    #   pocket_atom_coords (res 0,1,2) -> atom_coords (res 1,2) -> ca_coords (res 2)
    ca_coords = np.array(
        [[10.0, 0.0, 0.0], [10.0, 0.0, 0.0], [2.0, 0.0, 0.0]], dtype=np.float32
    )
    atom_coords = np.array(
        [[10.0, 0.0, 0.0], [4.0, 0.0, 0.0], [2.0, 0.0, 0.0]], dtype=np.float32
    )
    pocket_atom_coords = np.array(
        [[4.0, 0.0, 0.0], [10.0, 0.0, 0.0], [4.0, 0.0, 0.0], [2.0, 0.0, 0.0]],
        dtype=np.float32,
    )
    esm = np.arange(3 * 4, dtype=np.float32).reshape(3, 4)
    center = np.zeros((3,), dtype=np.float32)

    rec_with_pocket = _make_synthetic_receptor(
        ca_coords,
        atom_coords=atom_coords,
        atom_to_res=np.array([0, 1, 2], dtype=np.int64),
        pocket_atom_coords=pocket_atom_coords,
        pocket_atom_to_res=np.array([0, 0, 1, 2], dtype=np.int64),
    )
    crop_pkt, esm_pkt = crop_receptor_to_pocket(
        rec_with_pocket, esm, center, pocket_radius=0.0, pocket_buffer=5.0
    )
    assert crop_pkt.num_residues == 3
    np.testing.assert_array_equal(esm_pkt, esm)

    rec_no_pocket = _make_synthetic_receptor(
        ca_coords,
        atom_coords=atom_coords,
        atom_to_res=np.array([0, 1, 2], dtype=np.int64),
    )
    crop_atom, esm_atom = crop_receptor_to_pocket(
        rec_no_pocket, esm, center, pocket_radius=0.0, pocket_buffer=5.0
    )
    assert crop_atom.num_residues == 2
    np.testing.assert_array_equal(esm_atom, esm[1:])

    rec_ca_only = _make_synthetic_receptor(ca_coords)
    crop_ca, esm_ca = crop_receptor_to_pocket(
        rec_ca_only, esm, center, pocket_radius=0.0, pocket_buffer=5.0
    )
    assert crop_ca.num_residues == 1
    np.testing.assert_array_equal(esm_ca, esm[2:])
    assert crop_pkt.is_pocket_cropped and crop_atom.is_pocket_cropped and crop_ca.is_pocket_cropped


def test_esm2_lazy_imports_and_disk_cache_hit_without_mlx(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Verify PEP 562 lazy esm2/__init__.py and zero-MLX esm2/cache.py disk-cache hits."""
    import diffdock_mlx.esm2 as esm2_pkg

    def _run_py(snippet: str) -> None:
        proc = subprocess.run(
            [sys.executable, "-c", snippet],
            check=False,
            capture_output=True,
            text=True,
        )
        assert proc.returncode == 0, (
            f"Subprocess check failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
        )

    # 1. `import diffdock_mlx.esm2` loads zero mlx, safetensors, huggingface_hub, torch, submodules
    _run_py(
        "import sys; "
        "import diffdock_mlx.esm2 as esm2_pkg; "
        "prefixes = ('mlx', 'safetensors', 'huggingface_hub', 'torch'); "
        "bad = [m for m in sys.modules "
        "if any(m == p or m.startswith(p + '.') for p in prefixes)]; "
        "bad_sub = [m for m in ('diffdock_mlx.esm2.cache', 'diffdock_mlx.esm2.model') "
        "if m in sys.modules]; "
        "assert not bad and not bad_sub, f'Unexpected eager imports: {bad + bad_sub}'; "
        "assert set(esm2_pkg.__all__).issubset(set(dir(esm2_pkg)))"
    )

    # 2. Pre-populate a disk cache with two chains, then verify 100% disk-cache hit in a fresh
    #    subprocess loads ZERO mlx / mlx.core / huggingface_hub / torch / esm2.model
    cache_dir = tmp_path / "esm2_lazy_cache"
    seq_a = "MKTAYIAKQR"
    seq_b = "ACDEFGH"
    rng = np.random.default_rng(12345)
    emb_a = rng.normal(size=(len(seq_a), 1280)).astype(np.float32)
    emb_b = rng.normal(size=(len(seq_b), 1280)).astype(np.float32)

    esm2_cache_mod._save_cached_embedding_atomic(
        esm2_cache_path(seq_a, cache_dir=cache_dir), emb_a
    )
    esm2_cache_mod._save_cached_embedding_atomic(
        esm2_cache_path(seq_b, cache_dir=cache_dir), emb_b
    )
    expected_concat = np.ascontiguousarray(
        np.concatenate([emb_a, emb_b, emb_a], axis=0), dtype=np.float32
    )
    expected_path = tmp_path / "expected_concat.npy"
    np.save(expected_path, expected_concat)

    _run_py(
        "import sys, numpy as np; "
        "import diffdock_mlx.esm2.cache as cache_mod; "
        "from diffdock_mlx.esm2 import DEFAULT_ESM2_MODEL_ID, esm2_cache_key, esm2_cache_path; "
        "prefixes_pre = ('mlx', 'safetensors', 'huggingface_hub', 'torch'); "
        "bad_pre = [m for m in sys.modules "
        "if any(m == p or m.startswith(p + '.') for p in prefixes_pre)]; "
        "assert not bad_pre, f'Unexpected pre-hit imports: {bad_pre}'; "
        "assert 'diffdock_mlx.esm2.model' not in sys.modules; "
        f"key_a = esm2_cache_key({seq_a!r}); "
        f"path_a = esm2_cache_path({seq_a!r}, cache_dir={str(cache_dir)!r}); "
        "assert len(key_a) == 64 and path_a.is_file(); "
        "assert DEFAULT_ESM2_MODEL_ID == cache_mod.DEFAULT_ESM2_MODEL_ID; "
        "chains = cache_mod.compute_or_load_esm2_chain_embeddings("
        f"[{seq_a!r}, {seq_b!r}, {seq_a!r}], cache_dir={str(cache_dir)!r}); "
        f"assert len(chains) == 3 and chains[0].shape == ({len(seq_a)}, 1280); "
        f"assert chains[1].shape == ({len(seq_b)}, 1280); "
        "concat = cache_mod.compute_or_load_esm2_embeddings("
        f"[{seq_a!r}, {seq_b!r}, {seq_a!r}], cache_dir={str(cache_dir)!r}); "
        f"expected = np.load({str(expected_path)!r}); "
        "assert concat.dtype == np.float32 and concat.flags.c_contiguous; "
        "np.testing.assert_array_equal(concat, expected); "
        "empty_out = cache_mod.compute_or_load_esm2_embeddings([], cache_dir=None); "
        "assert empty_out.shape == (0, 1280) and empty_out.dtype == np.float32; "
        "prefixes_hit = ('mlx', 'huggingface_hub', 'torch'); "
        "bad_hit = [m for m in sys.modules "
        "if any(m == p or m.startswith(p + '.') for p in prefixes_hit)]; "
        "assert not bad_hit, f'Unexpected imports on cache hit: {bad_hit}'; "
        "assert 'diffdock_mlx.esm2.model' not in sys.modules"
    )

    # 3. Cache miss with pure-NumPy stub loader (no MLX imported) must not eagerly import mlx
    stub_cache_dir = tmp_path / "esm2_stub_miss_cache"
    _run_py(
        "import sys, numpy as np\n"
        "import diffdock_mlx.esm2.cache as cache_mod\n"
        "class _Stub:\n"
        "    def embed_chains(self, seqs, *, max_tokens_per_batch=4096):\n"
        "        del max_tokens_per_batch\n"
        "        return [np.ones((len(s), 1280), dtype=np.float32) for s in seqs]\n"
        "cache_mod._load_esm2_model = lambda model_id, **kw: _Stub()\n"
        "out = cache_mod.compute_or_load_esm2_embeddings(\n"
        f"    ['ACDE'], cache_dir={str(stub_cache_dir)!r})\n"
        "assert out.shape == (4, 1280) and np.all(out == 1.0)\n"
        "prefixes = ('mlx', 'huggingface_hub', 'torch')\n"
        "bad = [m for m in sys.modules "
        "if any(m == p or m.startswith(p + '.') for p in prefixes)]\n"
        "assert not bad, f'Unexpected imports on stub miss: {bad}'\n"
        "assert 'diffdock_mlx.esm2.model' not in sys.modules\n"
    )

    # 4. Every __all__ symbol resolves cleanly via PEP 562 __getattr__, stays synced with
    #    _LAZY_EXPORTS & __dir__, and unknown attributes raise AttributeError
    assert set(esm2_pkg.__all__) == set(esm2_pkg._LAZY_EXPORTS)
    assert set(esm2_pkg.__all__).issubset(set(dir(esm2_pkg)))
    assert esm2_cache_mod.DEFAULT_ESM2_MODEL_ID == esm2_model_mod.DEFAULT_ESM2_MODEL_ID
    for sym in esm2_pkg.__all__:
        assert getattr(esm2_pkg, sym) is not None
    with pytest.raises(AttributeError):
        _ = esm2_pkg.__nonexistent_lazy_symbol__

    _run_py(
        "import diffdock_mlx.esm2 as esm2_pkg\n"
        "assert set(esm2_pkg.__all__) == set(esm2_pkg._LAZY_EXPORTS)\n"
        "assert set(esm2_pkg.__all__).issubset(set(dir(esm2_pkg)))\n"
        "assert all(getattr(esm2_pkg, sym) is not None for sym in esm2_pkg.__all__)\n"
    )

    # 5. Verify mx.clear_cache() is NOT called on disk-cache hit, and IS called on cache miss
    #    once mlx.core is loaded (ensuring Metal buffers are released after computation)
    clear_calls = 0
    orig_clear_cache = mx.clear_cache

    def _spy_clear_cache() -> None:
        nonlocal clear_calls
        clear_calls += 1
        orig_clear_cache()

    class _MissStub:
        def embed_chains(self, seqs: list[str], *, max_tokens_per_batch: int = 4096):
            del max_tokens_per_batch
            return [np.zeros((len(s), 1280), dtype=np.float32) for s in seqs]

    def _stub_loader(_model_id: str, **_kwargs: Any) -> Any:
        return _MissStub()

    monkeypatch.setattr(mx, "clear_cache", _spy_clear_cache)
    compute_or_load_esm2_embeddings([seq_a], cache_dir=cache_dir)
    assert clear_calls == 0

    monkeypatch.setattr(esm2_cache_mod, "_load_esm2_model", _stub_loader)
    compute_or_load_esm2_embeddings(["VVVVV"], cache_dir=tmp_path / "esm2_spy_miss")
    assert clear_calls == 1
