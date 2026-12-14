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
    build_confidence_graph,
    build_receptor_graph,
    build_score_graph,
    crop_beyond,
    pad_diffdock_edges,
    pad_edges_to_bucket,
    parse_receptor_pdb,
    prepare_ligand_conformer,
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
    def _forbid_load(*args, **kwargs):
        raise AssertionError("ESM-2 model loader must not be invoked on disk cache hit")

    monkeypatch.setattr(esm2_cache_mod, "_load_esm2_model", _forbid_load)
    monkeypatch.setattr(esm2_cache_mod.ESM2Model, "from_pretrained", classmethod(_forbid_load))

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
