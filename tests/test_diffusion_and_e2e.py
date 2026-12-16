"""Pure-MLX config, diffusion math, SDF/VinaMetal I/O, and end-to-end CLI tests.

All tests run purely in ``.venv`` with ZERO PyTorch, verifying:
- ``diffdock_mlx.config`` (30 bundled defaults, 3-tier YAML/CLI precedence, ``ModelConfig``)
- ``diffdock_mlx.diffusion`` (schedules, IGSO(3)/torus tables, Rodrigues + Kabsch,
  deterministic RNG, ODE mode, ``v1.1.3`` NaN/Inf clamping, rigid ligands)
- ``diffdock_mlx.io`` (CSV batch loader with sequence-only fail-fast, uncentered
  ranked ``.sdf`` output preserving chemistry, Metal VinaMetal in-place rescoring)
- ``diffdock_mlx.cli`` (end-to-end docking, ODE, score-only, batch CSV, VinaMetal ranking)
"""

from __future__ import annotations

import csv
import importlib.util
import inspect
import json
import logging
import math
import os
import subprocess
import sys
import tempfile
import warnings
from collections.abc import Mapping
from pathlib import Path

import mlx.core as mx
import numpy as np
import pytest
import yaml
from rdkit import Chem
from rdkit.Chem import AllChem

import diffdock_mlx.cli as cli_mod
from diffdock_mlx.config import (
    VALID_PB_FILTERS,
    VALID_PB_MODES,
    VALID_VINA_SCORING_FUNCTIONS,
    InferenceConfig,
    ModelConfig,
    load_bundled_default_inference_args,
    load_inference_config,
    load_model_config,
    merge_inference_config,
)
from diffdock_mlx.convert import sha256_file
from diffdock_mlx.diffusion import (
    align_conformer_kabsch,
    apply_so3_rotation,
    axis_angle_to_matrix,
    compute_perturbations,
    diffusion_coefficients,
    g_rot,
    g_tor,
    g_tr,
    get_so3_tables,
    get_step_dt,
    get_t_schedule,
    get_torus_tables,
    make_sample_rng,
    modify_conformer_coordinates,
    modify_conformer_torsion_angles,
    override_score_norm,
    quaternion_to_matrix,
    randomize_position,
    reverse_diffusion_step,
    rigid_transform_Kabsch_3D,
    sanitize_scores,
    so3,
    t_to_sigma,
    t_to_sigma_individual,
    torus,
)
from diffdock_mlx.esm2.cache import esm2_cache_path
from diffdock_mlx.featurization import parse_receptor_pdb
from diffdock_mlx.io import (
    RESULTS_SCORE_COLUMNS,
    BatchResultsCSVWriter,
    PoseBustersResult,
    PoseResult,
    VinaScore,
    build_uncentered_pose_mols,
    evaluate_poses_posebusters,
    extract_primary_confidence,
    load_batch_csv,
    load_batch_dataframe,
    load_receptor_mol,
    score_poses_vinametal,
    validate_complex_name,
    write_poses_sdf,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
CONVERTED_V11_DIR = (
    REPO_ROOT / "models"
    if (REPO_ROOT / "models" / "score_model" / "model.safetensors").is_file()
    else REPO_ROOT / "converted_models" / "v1.1"
)
PDB_6MOA = REPO_ROOT / "tutorial" / "data" / "6moa_protein_processed.pdb"
LIG_6MOA = REPO_ROOT / "tutorial" / "data" / "6moa_ligand.sdf"


def _default_v11_score_cfg() -> ModelConfig:
    """Return exact DiffDock-L v1.1 score model diffusion/graph config."""
    for candidate in (
        REPO_ROOT / "models" / "score_model",
        REPO_ROOT / "converted_models" / "v1.1" / "score_model",
    ):
        if (candidate / "model_parameters.yml").is_file():
            return load_model_config(candidate)
    return ModelConfig(
        ns=48,
        nv=10,
        num_conv_layers=11,
        num_prot_emb_layers=3,
        sh_lmax=2,
        all_atoms=False,
        crop_beyond=20.0,
        tr_sigma_min=0.1,
        tr_sigma_max=19.0,
        rot_sigma_min=0.03,
        rot_sigma_max=1.55,
        tor_sigma_min=0.0314,
        tor_sigma_max=3.14,
        no_torsion=False,
    )


def test_zero_torch_imported() -> None:
    """Pure-MLX config, diffusion, and io modules must never import PyTorch."""
    forbidden_prefixes = ("torch", "prody", "esm")
    loaded = [
        name
        for name in sys.modules
        if any(name == p or name.startswith(f"{p}.") for p in forbidden_prefixes)
    ]
    assert not loaded, f"Forbidden runtime modules loaded in current process: {loaded}"

    proc = subprocess.run(
        [
            sys.executable,
            "-c",
            (
                "import sys; "
                "import diffdock_mlx.config, diffdock_mlx.diffusion, diffdock_mlx.io; "
                "bad = [m for m in sys.modules if m == 'torch' or m.startswith('torch.') "
                "or m == 'prody' or m.startswith('prody.') or m == 'esm' or m.startswith('esm.')]; "
                "assert not bad, f'Forbidden imports: {bad}'"
            ),
        ],
        check=False,
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0, f"Subprocess purity check failed:\n{proc.stderr}"


def test_config_bundled_defaults_30_keys() -> None:
    """Bundled default_inference_args.yaml exposes all 30 upstream keys + 3 PoseBusters keys."""
    bundled = load_bundled_default_inference_args()
    assert len(bundled) == 33

    cfg = load_inference_config()
    assert isinstance(cfg, InferenceConfig)
    assert cfg.actual_steps == 19
    assert cfg.inference_steps == 20
    assert cfg.effective_steps == 19
    assert cfg.poses == 10
    assert cfg.batch_size == 10
    assert cfg.posebusters is True
    assert cfg.pb_mode == "dock"
    assert cfg.pb_filter == "rank"
    assert not hasattr(cfg, "samples_per_complex")
    assert cfg.ligand_csv is None
    assert not hasattr(cfg, "protein_ligand_csv")
    assert not hasattr(cfg, "ligand_description")
    assert cfg.sdf_mode == "single"
    assert cfg.out_csv is None
    assert cfg.sigma_schedule == "expbeta"
    assert cfg.inf_sched_alpha == 1.0
    assert cfg.inf_sched_beta == 1.0
    assert cfg.ode is False
    assert cfg.no_final_step_noise is True
    assert cfg.old_score_model is False
    assert cfg.old_filtering_model is True
    assert cfg.old_confidence_model is True
    assert np.isclose(cfg.initial_noise_std_proportion, 1.4601642460337794)
    assert np.allclose(
        cfg.temp_sampling,
        (1.170050527854316, 2.06391612594481, 7.044261621607846),
    )
    assert np.allclose(
        cfg.temp_psi,
        (0.727287304570729, 0.9022615585677628, 0.5946212391366862),
    )
    assert np.allclose(
        cfg.temp_sigma_data,
        (0.9299802531572672, 0.7464326999906034, 0.6943254174849822),
    )


def test_config_three_tier_yaml_and_cli_precedence(tmp_path: Path) -> None:
    """Enforce strict precedence: bundled defaults < --config YAML < explicit non-None CLI."""
    user_yaml = tmp_path / "dock.yaml"
    user_yaml.write_text(
        "protein_path: /data/6moa.pdb\n"
        "ligand: CC(=O)Oc1ccccc1C(=O)O\n"
        "ligand_csv: /data/batch.csv\n"
        "out_dir: /tmp/dock_out\n"
        "out_csv: /tmp/yaml_results.csv\n"
        "sdf_mode: multiple\n"
        "model_dir: converted_models/v1.1\n"
        "poses: 24\n"
        "batch_size: 6\n"
        "actual_steps: 15\n"
        "ode: true\n"
        "seed: 42\n"
        "temp_sampling_tr: 1.5\n",
        encoding="utf-8",
    )

    # Tier 2 (standalone YAML) overrides Tier 1 (bundled), and None CLI flags do NOT clobber YAML
    cfg_yaml_only = load_inference_config(
        config_path=user_yaml,
        cli_overrides={
            "protein_path": None,
            "ligand": None,
            "ligand_csv": None,
            "poses": None,
            "batch_size": None,
            "sdf_mode": None,
            "out_csv": None,
            "ode": None,
            "seed": None,
        },
    )
    assert cfg_yaml_only.protein_path == "/data/6moa.pdb"
    assert cfg_yaml_only.ligand == "CC(=O)Oc1ccccc1C(=O)O"
    assert cfg_yaml_only.ligand_csv == "/data/batch.csv"
    assert cfg_yaml_only.out_dir == "/tmp/dock_out"
    assert cfg_yaml_only.out_csv == "/tmp/yaml_results.csv"
    assert cfg_yaml_only.sdf_mode == "multiple"
    assert cfg_yaml_only.model_dir == "converted_models/v1.1"
    assert cfg_yaml_only.poses == 24
    assert cfg_yaml_only.batch_size == 6
    assert cfg_yaml_only.actual_steps == 15
    assert cfg_yaml_only.ode is True
    assert cfg_yaml_only.seed == 42
    assert np.isclose(cfg_yaml_only.temp_sampling_tr, 1.5)
    # Untouched bundled keys remain intact
    assert cfg_yaml_only.inference_steps == 20
    assert cfg_yaml_only.no_final_step_noise is True

    # Tier 3 (explicit non-None CLI flags) overrides Tier 2 (YAML), including explicit False
    cfg_cli = load_inference_config(
        config_path=user_yaml,
        cli_overrides={
            "poses": 5,
            "batch_size": 4,
            "sdf_mode": " SINGLE ",
            "out_csv": "/tmp/cli_results.csv",
            "ode": False,
            "seed": None,
            "ligand": "CCO",
        },
    )
    assert cfg_cli.poses == 5
    assert cfg_cli.batch_size == 4
    assert cfg_cli.sdf_mode == "single"
    assert cfg_cli.out_csv == "/tmp/cli_results.csv"
    assert cfg_cli.ode is False
    assert cfg_cli.seed == 42  # omitted None did not overwrite YAML
    assert cfg_cli.ligand == "CCO"
    assert cfg_cli.protein_path == "/data/6moa.pdb"

    # CLI parser exposes --poses / --ligand_csv / --sdf_mode / --out_csv (None-defaulted)
    # and rejects removed legacy flags (--samples_per_complex, --ligand_description, --protein_ligand_csv)
    parser = cli_mod.build_arg_parser()
    empty_args = parser.parse_args([])
    assert empty_args.poses is None
    assert empty_args.batch_size is None
    assert empty_args.sdf_mode is None
    assert empty_args.out_csv is None
    assert empty_args.ligand_csv is None
    parsed_new = parser.parse_args(
        [
            "--ligand_csv",
            "ligs.csv",
            "--poses",
            "4",
            "--batch_size",
            "4",
            "--sdf_mode",
            "multiple",
            "--out_csv",
            "r.csv",
        ]
    )
    assert parsed_new.ligand_csv == "ligs.csv"
    assert parsed_new.poses == 4
    assert parsed_new.batch_size == 4
    assert parsed_new.sdf_mode == "multiple"
    assert parsed_new.out_csv == "r.csv"
    for removed_argv in (
        ["--samples_per_complex", "5"],
        ["--ligand_description", "CCO"],
        ["--protein_ligand_csv", "ligs.csv"],
    ):
        with pytest.raises(SystemExit) as exc_old:
            parser.parse_args(removed_argv)
        assert exc_old.value.code == 2

    # Validation checks
    with pytest.raises(FileNotFoundError):
        load_inference_config(config_path=tmp_path / "missing.yaml")

    bad_yaml = tmp_path / "list.yaml"
    bad_yaml.write_text("- not\n- a\n- mapping\n", encoding="utf-8")
    with pytest.raises(TypeError):
        load_inference_config(config_path=bad_yaml)

    with pytest.raises(ValueError, match="actual_steps"):
        load_inference_config(cli_overrides={"inference_steps": 10, "actual_steps": 15})
    with pytest.raises(ValueError, match="poses"):
        load_inference_config(cli_overrides={"poses": 0})
    with pytest.raises(ValueError, match="poses"):
        load_inference_config(cli_overrides={"poses": -3})
    with pytest.raises(ValueError, match="batch_size"):
        load_inference_config(cli_overrides={"batch_size": 0})
    with pytest.raises(ValueError, match="batch_size"):
        load_inference_config(cli_overrides={"batch_size": -2})
    with pytest.raises(ValueError, match="Unsupported sdf_mode"):
        load_inference_config(cli_overrides={"sdf_mode": "per_pose"})


def test_model_config_loading_score_and_confidence(tmp_path: Path) -> None:
    """ModelConfig parses both real/synthetic score and confidence model_parameters.yml."""
    score_cfg = _default_v11_score_cfg()
    assert score_cfg.ns == 48
    assert score_cfg.nv == 10
    assert score_cfg.num_conv_layers == 11
    assert score_cfg.num_prot_emb_layers == 3
    assert score_cfg.sh_lmax == 2
    assert score_cfg.crop_beyond == 20.0
    assert score_cfg.knn_only_graph is True
    assert score_cfg.tr_sigma_max == 19.0

    # Test confidence config from disk if present, else synthetic YAML matching v1.1
    conf_dir = None
    for candidate in (
        REPO_ROOT / "models" / "confidence_model",
        REPO_ROOT / "converted_models" / "v1.1" / "confidence_model",
    ):
        if (candidate / "model_parameters.yml").is_file():
            conf_dir = candidate
            break
    if conf_dir is None:
        conf_yml = tmp_path / "model_parameters.yml"
        conf_yml.write_text(
            "ns: 24\nnv: 6\nnum_conv_layers: 5\nall_atoms: true\n"
            "rmsd_classification_cutoff: [2.0]\nesm_embeddings_path: data/esm.pt\n",
            encoding="utf-8",
        )
        conf_cfg = load_model_config(conf_yml)
    else:
        conf_cfg = load_model_config(conf_dir)

    assert conf_cfg.ns == 24
    assert conf_cfg.nv == 6
    assert conf_cfg.all_atoms is True
    assert conf_cfg.crop_beyond is None
    assert conf_cfg.num_confidence_outputs == 2
    assert conf_cfg.has_lm_embeddings is True


def test_schedules_and_diffusion_coefficients() -> None:
    """Verify expbeta schedule, step-18 dt jump, t_to_sigma, and g_tr/g_rot/g_tor."""
    score_cfg = _default_v11_score_cfg()
    sched = get_t_schedule("expbeta", inference_steps=20, inf_sched_alpha=1.0, inf_sched_beta=1.0)
    assert sched.shape == (20,)
    assert np.all(np.diff(sched) < 0.0)
    assert np.allclose(sched, np.linspace(1.0, 0.0, 21)[:-1], atol=1e-12)

    # Exact upstream v1.1.3 dt handling: final step at actual_steps=19 jumps 0.10 -> 0.0
    for idx in range(18):
        assert np.isclose(get_step_dt(sched, idx, actual_steps=19), 0.05)
    assert np.isclose(get_step_dt(sched, 18, actual_steps=19), 0.10)
    assert np.isclose(get_step_dt(sched, 19, actual_steps=20), 0.05)

    # Both 2-arg and 4-arg t_to_sigma match individual formula
    tr_s, rot_s, tor_s = t_to_sigma(0.5, score_cfg)
    assert (tr_s, rot_s, tor_s) == t_to_sigma(0.5, 0.5, 0.5, score_cfg)
    assert np.isclose(
        tr_s,
        t_to_sigma_individual(0.5, "exponential", score_cfg.tr_sigma_min, score_cfg.tr_sigma_max),
    )

    # All 3 diffusion coefficients use sqrt(2 * ln(max/min)) verbatim (sampling.py:133-134, 149)
    tr_g_val, rot_g_val, tor_g_val = diffusion_coefficients(tr_s, rot_s, tor_s, score_cfg)
    assert np.isclose(
        tr_g_val, g_tr(tr_s, score_cfg.tr_sigma_min, score_cfg.tr_sigma_max)
    )
    assert np.isclose(
        rot_g_val,
        rot_s * math.sqrt(2.0 * math.log(score_cfg.rot_sigma_max / score_cfg.rot_sigma_min)),
    )
    assert np.isclose(
        rot_g_val, g_rot(rot_s, score_cfg.rot_sigma_min, score_cfg.rot_sigma_max)
    )
    assert np.isclose(
        tor_g_val, g_tor(tor_s, score_cfg.tor_sigma_min, score_cfg.tor_sigma_max)
    )


def test_so3_tables_caching_and_rodrigues(tmp_path: Path) -> None:
    """Verify IGSO(3) lookup tables cache cleanly, score_norm is finite, and check SO(3) exp."""
    cache_dir = tmp_path / "tables"
    tables = get_so3_tables(cache_dir=cache_dir)
    assert (cache_dir / "so3_tables_v1.npz").is_file()
    assert not (REPO_ROOT / ".so3_omegas_array4.npy").exists()

    # Reload from disk cache and verify bit-exact match
    so3._CACHED_TABLES.pop(cache_dir / "so3_tables_v1.npz", None)
    tables_reloaded = get_so3_tables(cache_dir=cache_dir)
    assert np.array_equal(
        tables.exp_score_norms, tables_reloaded.exp_score_norms, equal_nan=True
    )
    assert np.array_equal(tables.cdf_vals, tables_reloaded.cdf_vals)

    # 19-step diffusion schedule score_norm values are finite positive float32 and increase as sigma shrinks
    score_cfg = _default_v11_score_cfg()
    sched = get_t_schedule("expbeta", inference_steps=20, inf_sched_alpha=1.0, inf_sched_beta=1.0)
    rot_sigmas = np.array(
        [t_to_sigma(float(t), score_cfg)[1] for t in sched[:19]],
        dtype=np.float64,
    )
    ours_mx = so3.score_norm(mx.array(rot_sigmas, dtype=mx.float32), cache_dir=cache_dir)
    assert isinstance(ours_mx, mx.array) and ours_mx.dtype == mx.float32
    ours_np = np.asarray(ours_mx)
    assert ours_np.shape == (19,) and np.isfinite(ours_np).all() and np.all(ours_np > 0.0)
    assert np.all(np.diff(ours_np) > 0.0)

    # Sample / score_vec / axis_angle_to_matrix (including small-angle Taylor branch)
    rng = make_sample_rng(7, "so3", 0)
    rot_vec = so3.sample_vec(0.5, rng=rng, cache_dir=cache_dir)
    assert rot_vec.shape == (3,) and np.isfinite(rot_vec).all()
    sv = so3.score_vec(0.5, rot_vec, cache_dir=cache_dir)
    assert sv.shape == (3,) and np.isfinite(sv).all()
    assert np.allclose(so3.score_vec(0.5, np.zeros(3), cache_dir=cache_dir), 0.0)

    for vec in (np.array([0.0, 0.0, 0.0]), np.array([1e-8, -2e-8, 3e-8]), np.array([0.4, -0.7, 0.5])):
        rmat = axis_angle_to_matrix(vec)
        assert np.allclose(rmat @ rmat.T, np.eye(3), atol=1e-12)
        assert np.isclose(np.linalg.det(rmat), 1.0, atol=1e-12)

    pts = rng.standard_normal((12, 3)).astype(np.float32)
    tr = np.array([1.5, -2.0, 0.5], dtype=np.float32)
    rotated = apply_so3_rotation(pts, np.array([0.3, -0.5, 0.2]), tr_vec=tr)
    assert np.allclose(rotated.mean(axis=0), pts.mean(axis=0) + tr, atol=1e-5)


def test_torus_tables_parity_guard_and_override(tmp_path: Path) -> None:
    """Verify torus fast 40KB cache, full float64 tables, div-by-zero guard & override hook."""
    # Fast inference path writes only the lightweight 40 KB score_norm cache
    fast_dir = tmp_path / "fast_tables"
    sig_mx = mx.array([0.05, 0.25, 1.0, 3.0], dtype=mx.float32)
    sn_mx = torus.score_norm(sig_mx, cache_dir=fast_dir)
    assert isinstance(sn_mx, mx.array) and sn_mx.dtype == mx.float32
    assert bool(mx.all(mx.isfinite(sn_mx)))
    assert (fast_dir / "torus_score_norm_v1.npy").stat().st_size < 50_000
    assert not (fast_dir / "torus_tables_v1.npz").exists()

    # Quadrature matches exact analytical Fisher info 1/sigma^2 for small sigma
    small_sig = 0.2
    assert np.isclose(
        float(torus.score_norm(small_sig, cache_dir=fast_dir)),
        1.0 / (small_sig ** 2),
        rtol=5e-3,
    )

    # Full float64 tables cache cleanly with zero CWD dotfiles
    full_dir = tmp_path / "full_tables"
    tables = get_torus_tables(cache_dir=full_dir)
    assert (full_dir / "torus_tables_v1.npz").is_file()
    assert not (REPO_ROOT / ".p.npy").exists() and not (REPO_ROOT / ".score.npy").exists()
    assert np.isfinite(tables.p_table).all() and np.isfinite(tables.score_table).all()
    assert np.isfinite(tables.score_norm_table).all()

    # v1.1.2 div-by-zero guard & boundary checks
    xs = np.array([0.0, 1e-12, np.pi - 1e-9, -np.pi + 1e-9])
    sigs = np.array([3e-3 * np.pi, 3e-3 * np.pi, 3e-3 * np.pi, 2.0 * np.pi])
    sc = torus.score(xs, sigs, cache_dir=full_dir)
    assert np.isfinite(sc).all()
    assert sc[0] == 0.0
    assert np.isfinite(torus.p(xs, sigs, cache_dir=full_dir)).all()

    # Override hook: scalar, (sigmas, values), and full (5001,) array + clean restore
    baseline = float(torus.score_norm(0.5, cache_dir=fast_dir))
    with override_score_norm(123.45):
        assert np.isclose(float(torus.score_norm(0.5, cache_dir=fast_dir)), 123.45)
    assert np.isclose(float(torus.score_norm(0.5, cache_dir=fast_dir)), baseline)

    with override_score_norm(([0.2, 1.5], [77.0, 88.0])):
        got = torus.score_norm(np.array([0.2, 1.5]), cache_dir=fast_dir)
        assert np.allclose(got, [77.0, 88.0])
    assert np.isclose(float(torus.score_norm(0.2, cache_dir=fast_dir)), float(torus.score_norm(0.2, cache_dir=full_dir)))

    full_override = np.full((torus.SIGMA_N + 1,), 9.5, dtype=np.float64)
    with override_score_norm(full_override):
        assert np.allclose(torus.score_norm(np.array([0.1, 2.0]), cache_dir=fast_dir), 9.5)
    assert np.isclose(float(torus.score_norm(0.5, cache_dir=fast_dir)), baseline)


def test_torsion_rodrigues_kabsch_and_rigid_ligand() -> None:
    """Rodrigues + Kabsch preserve bond lengths/angles; rigid K=0 is a clean no-op."""
    # 6-atom zig-zag chain with 2 rotatable bonds: (1, 2) and (3, 4)
    coords = np.array(
        [
            [-3.0, 0.4, 0.1],
            [-1.8, -0.2, 0.3],
            [-0.5, 0.1, 0.0],
            [0.8, -0.3, -0.2],
            [2.0, 0.4, 0.1],
            [3.1, -0.1, 0.6],
        ],
        dtype=np.float32,
    )
    rot_edges = np.array([[1, 2], [3, 4]], dtype=np.int64)
    mask_rotate = np.array(
        [
            [False, False, True, True, True, True],
            [False, False, False, False, True, True],
        ],
        dtype=bool,
    )

    def _bond_lengths(p: np.ndarray) -> np.ndarray:
        return np.linalg.norm(p[1:] - p[:-1], axis=1)

    def _bond_angles(p: np.ndarray) -> np.ndarray:
        v1 = p[:-2] - p[1:-1]
        v2 = p[2:] - p[1:-1]
        cos_a = np.sum(v1 * v2, axis=1) / (
            np.linalg.norm(v1, axis=1) * np.linalg.norm(v2, axis=1)
        )
        return np.arccos(np.clip(cos_a, -1.0, 1.0))

    twisted = modify_conformer_torsion_angles(
        coords, rot_edges, mask_rotate, np.array([1.15, -0.85])
    )
    assert np.allclose(_bond_lengths(coords), _bond_lengths(twisted), atol=1e-5)
    assert np.allclose(_bond_angles(coords), _bond_angles(twisted), atol=1e-5)

    rot_mat, trans = rigid_transform_Kabsch_3D(twisted, coords)
    assert np.isclose(np.linalg.det(rot_mat), 1.0, atol=1e-12)
    assert np.allclose(rot_mat @ rot_mat.T, np.eye(3), atol=1e-12)
    aligned = align_conformer_kabsch(twisted, coords)
    assert np.allclose(aligned, twisted @ rot_mat.T + trans, atol=1e-5)
    assert np.linalg.norm(aligned - coords) <= np.linalg.norm(twisted - coords) + 1e-6

    # Rigid ligand (num_rot_bonds == 0) skips torsion & Kabsch cleanly
    tr_u = np.array([0.8, -0.4, 1.2])
    rot_u = np.array([0.2, -0.3, 0.1])
    rigid_out = modify_conformer_coordinates(
        coords,
        tr_update=tr_u,
        rot_update=rot_u,
        torsion_updates=np.zeros((0,), dtype=np.float32),
        rotatable_edges=np.zeros((0, 2), dtype=np.int64),
        mask_rotate=np.zeros((0, coords.shape[0]), dtype=bool),
    )
    expected_rigid = apply_so3_rotation(coords, rot_u, tr_vec=tr_u)
    assert np.allclose(rigid_out, expected_rigid, atol=1e-6)


def test_sampler_rng_reproducibility_and_randomize_position() -> None:
    """Per-sample RNG is deterministic and randomize_position uses std_rec * prop / 1.73."""
    rng_a = make_sample_rng(2025, "6moa", 3)
    rng_b = make_sample_rng(2025, "6moa", 3)
    rng_c = make_sample_rng(2025, "6moa", 4)
    assert np.array_equal(rng_a.standard_normal(10), rng_b.standard_normal(10))
    assert not np.array_equal(
        make_sample_rng(2025, "6moa", 3).standard_normal(10),
        rng_c.standard_normal(10),
    )

    rec_rng = make_sample_rng(1, "rec", 0)
    rec_pos = rec_rng.standard_normal((120, 3)).astype(np.float32) * 12.0
    rec_pos -= rec_pos.mean(axis=0, keepdims=True)
    lig_pos = np.array(
        [[-1.0, 0.0, 0.0], [0.0, 0.5, 0.0], [1.0, 0.0, 0.2], [2.0, -0.3, 0.0]],
        dtype=np.float32,
    )

    # Exact reproducibility
    p1 = randomize_position(
        lig_pos,
        rec_pos,
        tr_sigma_max=19.0,
        initial_noise_std_proportion=1.4601642460337794,
        rng=make_sample_rng(99, "c1", 0),
    )
    p2 = randomize_position(
        lig_pos,
        rec_pos,
        tr_sigma_max=19.0,
        initial_noise_std_proportion=1.4601642460337794,
        rng=make_sample_rng(99, "c1", 0),
    )
    assert np.array_equal(p1, p2)

    # Empirical translation std matches std_rec * initial_noise_std_proportion / 1.73
    prop = 1.4601642460337794
    std_rec = float(np.sqrt(np.mean(np.sum(rec_pos.astype(np.float64) ** 2, axis=1))))
    expected_std = std_rec * prop / 1.73
    centers = np.array(
        [
            randomize_position(
                lig_pos,
                rec_pos,
                tr_sigma_max=19.0,
                initial_noise_std_proportion=prop,
                rng=make_sample_rng(100, "stat", i),
            ).mean(axis=0)
            for i in range(600)
        ]
    )
    empirical_std = float(np.std(centers))
    assert abs(empirical_std - expected_std) / expected_std < 0.08

    # no_random centers ligand at receptor pocket mean
    p_norand = randomize_position(
        lig_pos, rec_pos, no_random=True, rng=make_sample_rng(5, "nr", 0)
    )
    assert np.allclose(p_norand.mean(axis=0), rec_pos.mean(axis=0), atol=1e-5)

    # choose_residue places ligand center near one receptor CA
    p_res = randomize_position(
        lig_pos, rec_pos, choose_residue=True, rng=make_sample_rng(5, "cr", 0)
    )
    min_dist = float(np.min(np.linalg.norm(rec_pos - p_res.mean(axis=0), axis=1)))
    assert min_dist < 0.1


def test_randomize_position_blind_negative_proportion_and_choose_residue() -> None:
    """Blind mode honors negative initial_noise_std_proportion and uncentered choose_residue."""
    from types import SimpleNamespace

    rec_rng = make_sample_rng(2, "rec_shift", 0)
    offset = np.array([25.0, -15.0, 40.0], dtype=np.float32)
    rec_base = rec_rng.standard_normal((120, 3)).astype(np.float32) * 10.0
    rec_base -= rec_base.mean(axis=0, keepdims=True)
    rec_pos = rec_base + offset
    rec_mean = rec_pos.mean(axis=0)
    lig_pos = np.array(
        [[-1.0, 0.0, 0.0], [0.0, 0.5, 0.0], [1.0, 0.0, 0.2], [2.0, -0.3, 0.0]],
        dtype=np.float32,
    )

    # 1. Negative initial_noise_std_proportion in blind mode stays centered on mean(rec_pos)
    #    (NOT pocket origin [0, 0, 0]) and hits the sigma-scaled branch std_tr = -prop * tr_sigma_max.
    p_neg_norand = randomize_position(
        lig_pos,
        rec_pos,
        tr_sigma_max=19.0,
        initial_noise_std_proportion=-1.0,
        no_random=True,
        rng=make_sample_rng(10, "neg_nr", 0),
    )
    assert np.allclose(p_neg_norand.mean(axis=0), rec_mean, atol=1e-4)

    tr_sigma_max = 19.0
    centers_neg = np.array(
        [
            randomize_position(
                lig_pos,
                rec_pos,
                tr_sigma_max=tr_sigma_max,
                initial_noise_std_proportion=-1.0,
                rng=make_sample_rng(101, "blind_neg", i),
            ).mean(axis=0)
            for i in range(1000)
        ]
    )
    assert np.allclose(centers_neg.mean(axis=0), rec_mean, atol=2.5)
    assert float(np.linalg.norm(centers_neg.mean(axis=0))) > 40.0
    empirical_std = float(np.std(centers_neg - rec_mean))
    assert abs(empirical_std - tr_sigma_max) / tr_sigma_max < 0.08

    # Non-unit negative proportion scales tr_sigma_max proportionally in blind mode
    centers_half = np.array(
        [
            randomize_position(
                lig_pos,
                rec_pos,
                tr_sigma_max=10.0,
                initial_noise_std_proportion=-0.5,
                rng=make_sample_rng(102, "blind_neg_half", i),
            ).mean(axis=0)
            for i in range(800)
        ]
    )
    assert np.allclose(centers_half.mean(axis=0), rec_mean, atol=1.0)
    assert abs(float(np.std(centers_half - rec_mean)) - 5.0) / 5.0 < 0.08

    # 2. choose_residue=True on uncentered rec_pos lands near a real rec_pos[idx]
    #    without adding center_pocket a second time (both positive and negative proportion).
    for prop in (1.4601642460337794, -1.0):
        for i in range(20):
            p_res = randomize_position(
                lig_pos,
                rec_pos,
                initial_noise_std_proportion=prop,
                choose_residue=True,
                rng=make_sample_rng(55, f"cr_{prop}", i),
            )
            min_dist = float(np.min(np.linalg.norm(rec_pos - p_res.mean(axis=0), axis=1)))
            assert min_dist < 0.1

    # 3. Explicit pocket activators (pocket_mode, pocket_center, cropped receptor) still use pocket prior.
    p_pocket = randomize_position(
        lig_pos,
        rec_pos,
        tr_sigma_max=5.0,
        initial_noise_std_proportion=-1.0,
        pocket_mode=True,
        no_random_pocket=True,
        rng=make_sample_rng(7, "pm", 0),
    )
    assert np.allclose(p_pocket.mean(axis=0), np.zeros(3, dtype=np.float32), atol=1e-5)

    p_center = randomize_position(
        lig_pos,
        rec_pos,
        pocket_center=[3.0, -4.0, 5.0],
        no_random_pocket=True,
        rng=make_sample_rng(7, "pc", 0),
    )
    assert np.allclose(p_center.mean(axis=0), np.array([3.0, -4.0, 5.0], dtype=np.float32), atol=1e-5)

    p_cropped = randomize_position(
        lig_pos,
        rec_pos,
        receptor=SimpleNamespace(is_pocket_cropped=True),
        no_random_pocket=True,
        rng=make_sample_rng(7, "crop", 0),
    )
    assert np.allclose(p_cropped.mean(axis=0), np.zeros(3, dtype=np.float32), atol=1e-5)


def test_sampler_ode_mode_and_v113_nan_inf_clamping() -> None:
    """Verify ODE determinism (low-temp & std), v1.1.3 NaN/Inf clamping, and rigid-ligand step."""
    score_cfg = _default_v11_score_cfg()
    # Synthetic 8-atom chain ligand with 3 rotatable bonds: (1, 2), (3, 4), (5, 6)
    pos = np.array(
        [
            [-4.2, 0.3, 0.1],
            [-3.0, -0.2, 0.3],
            [-1.7, 0.2, 0.0],
            [-0.4, -0.3, -0.2],
            [0.9, 0.4, 0.1],
            [2.1, -0.1, 0.5],
            [3.3, 0.2, -0.1],
            [4.5, -0.3, 0.2],
        ],
        dtype=np.float32,
    )
    u = np.arange(7, dtype=np.int64)
    v = np.arange(1, 8, dtype=np.int64)
    edge_index = np.stack([np.concatenate([u, v]), np.concatenate([v, u])], axis=0)
    edge_mask = np.zeros((edge_index.shape[1],), dtype=bool)
    edge_mask[[1, 3, 5]] = True  # (1, 2), (3, 4), (5, 6)
    mask_rotate = np.array(
        [
            [False, False, True, True, True, True, True, True],
            [False, False, False, False, True, True, True, True],
            [False, False, False, False, False, False, True, True],
        ],
        dtype=bool,
    )
    sigmas = t_to_sigma(0.5, score_cfg)
    scores = (
        np.array([0.2, -0.3, 0.1], dtype=np.float32),
        np.array([-0.4, 0.1, 0.2], dtype=np.float32),
        np.array([0.5, -0.2, 0.3], dtype=np.float32),
    )

    # ODE mode is completely deterministic even with different RNG seeds and temp_sampling != 1.0
    cfg_ode_lowtemp = load_inference_config(cli_overrides={"ode": True})
    out_a = reverse_diffusion_step(
        pos,
        scores,
        sigmas,
        0.05,
        cfg_ode_lowtemp,
        score_cfg,
        no_noise=False,
        edge_index=edge_index,
        edge_mask=edge_mask,
        mask_rotate=mask_rotate,
        rng=make_sample_rng(1, "ode", 0),
    )
    out_b = reverse_diffusion_step(
        pos,
        scores,
        sigmas,
        0.05,
        cfg_ode_lowtemp,
        score_cfg,
        no_noise=False,
        edge_index=edge_index,
        edge_mask=edge_mask,
        mask_rotate=mask_rotate,
        rng=make_sample_rng(999, "ode", 7),
    )
    assert np.array_equal(out_a, out_b) and np.isfinite(out_a).all()

    # Standard ODE (temp_sampling == 1.0) uses exact 0.5 * g^2 * dt * score
    cfg_ode_std = load_inference_config(
        cli_overrides={
            "ode": True,
            "temp_sampling_tr": 1.0,
            "temp_sampling_rot": 1.0,
            "temp_sampling_tor": 1.0,
        }
    )
    tr_p, rot_p, tor_p = compute_perturbations(scores, sigmas, 0.05, cfg_ode_std, score_cfg)
    tr_g, rot_g, tor_g = diffusion_coefficients(*sigmas, score_cfg)
    assert np.allclose(tr_p, 0.5 * (tr_g ** 2) * 0.05 * scores[0])
    assert np.allclose(rot_p, 0.5 * (rot_g ** 2) * 0.05 * scores[1])
    assert tor_p is not None and np.allclose(tor_p, 0.5 * (tor_g ** 2) * 0.05 * scores[2])

    # v1.1.3 NaN / +Inf / -Inf score clamping prevents SVD/Kabsch crashes
    bad_scores = (
        np.array([np.nan, np.inf, -np.inf], dtype=np.float32),
        np.array([np.nan, 2.0, -4.0], dtype=np.float32),
        np.array([np.nan, np.inf, 10.0], dtype=np.float32),
    )
    tr_c, rot_c, tor_c, had_bad = sanitize_scores(*bad_scores)
    assert had_bad is True
    assert np.isfinite(tr_c).all() and np.isfinite(rot_c).all()
    assert tor_c is not None and np.isfinite(tor_c).all()
    assert np.isclose(rot_c[0], 0.01 * 3.0)  # 0.01 * mean(|[2, -4]|)

    cfg_sde = load_inference_config()
    safe_pos = reverse_diffusion_step(
        pos,
        bad_scores,
        sigmas,
        0.05,
        cfg_sde,
        score_cfg,
        no_noise=True,
        edge_index=edge_index,
        edge_mask=edge_mask,
        mask_rotate=mask_rotate,
    )
    assert safe_pos.shape == pos.shape and np.isfinite(safe_pos).all()

    # Rigid-ligand (0 rotatable bonds) stepping stays finite with empty tor_score
    rigid_pos = reverse_diffusion_step(
        pos,
        (scores[0], scores[1], np.zeros((0,), dtype=np.float32)),
        sigmas,
        0.05,
        cfg_ode_lowtemp,
        score_cfg,
        no_noise=True,
        edge_index=edge_index,
        edge_mask=np.zeros((edge_index.shape[1],), dtype=bool),
        mask_rotate=np.zeros((0, pos.shape[0]), dtype=bool),
    )
    assert rigid_pos.shape == pos.shape and np.isfinite(rigid_pos).all()


def test_csv_batch_loader_and_sequence_only_fail_fast(tmp_path: Path) -> None:
    """Verify name,smiles + extra columns, BOM, shared/override protein, duplicates & ESMFold fail-fast."""
    # 1. Primary name,smiles CSV with UTF-8 BOM, extra user columns & per-row protein_path override
    primary_csv = tmp_path / "screen.csv"
    primary_csv.write_bytes(
        (
            "\ufeffname,smiles,catalog_id,mw,protein_path\n"
            "aspirin,CC(=O)Oc1ccccc1C(=O)O,CAT-1,180.16,\n"
            "caffeine,CN1C=NC2=C1C(=O)N(C(=O)N2C)C,CAT-2,194.19,/alt/receptor.pdb\n"
        ).encode("utf-8")
    )
    entries, cols = load_batch_csv(primary_csv, default_protein_path="/shared/receptor.pdb")
    assert cols == ["name", "smiles", "catalog_id", "mw", "protein_path"]
    assert len(entries) == 2
    assert entries[0].complex_name == "aspirin"
    assert entries[0].protein_path == Path("/shared/receptor.pdb")
    assert entries[0].ligand == "CC(=O)Oc1ccccc1C(=O)O"
    assert entries[0].row_data == {
        "name": "aspirin",
        "smiles": "CC(=O)Oc1ccccc1C(=O)O",
        "catalog_id": "CAT-1",
        "mw": "180.16",
        "protein_path": "",
    }
    assert entries[1].complex_name == "caffeine"
    assert entries[1].protein_path == Path("/alt/receptor.pdb")
    assert entries[1].row_data["catalog_id"] == "CAT-2"

    # Minimal 2-column name,smiles CSV fails if no protein_path supplied via CLI/column
    minimal_csv = tmp_path / "minimal.csv"
    minimal_csv.write_text("name,smiles\nmol1,CCO\n", encoding="utf-8")
    with pytest.raises(ValueError, match="--protein_path"):
        load_batch_csv(minimal_csv)
    min_entries, min_cols = load_batch_csv(minimal_csv, default_protein_path="/shared/p.pdb")
    assert min_cols == ["name", "smiles"]
    assert len(min_entries) == 1 and min_entries[0].protein_path == Path("/shared/p.pdb")

    # Reject missing name column, blank name, blank smiles, duplicate name, and path-traversal name
    no_name_col = tmp_path / "no_name_col.csv"
    no_name_col.write_text("smiles\nCCO\n", encoding="utf-8")
    with pytest.raises(ValueError, match="name"):
        load_batch_csv(no_name_col, default_protein_path="/p.pdb")

    blank_name = tmp_path / "blank_name.csv"
    blank_name.write_text("name,smiles\n,CCO\n", encoding="utf-8")
    with pytest.raises(ValueError, match="missing required 'name'"):
        load_batch_csv(blank_name, default_protein_path="/p.pdb")

    blank_smiles = tmp_path / "blank_smiles.csv"
    blank_smiles.write_text("name,smiles\nmol1,\n", encoding="utf-8")
    with pytest.raises(ValueError, match="smiles"):
        load_batch_csv(blank_smiles, default_protein_path="/p.pdb")

    dup_csv = tmp_path / "dup.csv"
    dup_csv.write_text("name,smiles\naspirin,CCO\naspirin,CCC\n", encoding="utf-8")
    with pytest.raises(ValueError, match="Duplicate molecule name 'aspirin'"):
        load_batch_csv(dup_csv, default_protein_path="/p.pdb")

    trav_primary = tmp_path / "trav_primary.csv"
    trav_primary.write_text("name,smiles\n../escape,CCO\n", encoding="utf-8")
    with pytest.raises(ValueError, match="Invalid complex_name"):
        load_batch_csv(trav_primary, default_protein_path="/p.pdb")

    # 2. Multi-target CSV using per-row protein_path (no shared default_protein_path needed)
    multi_target_csv = tmp_path / "multi_target.csv"
    multi_target_csv.write_text(
        "name,smiles,protein_path\n"
        "1a0q,data/1a0q/1a0q_ligand.sdf,data/1a0q/1a0q_protein_processed.pdb\n"
        "1a0q_custom,COc(cc1)ccc1C#N,data/1a0q/1a0q_protein_processed.pdb\n",
        encoding="utf-8",
    )
    mt_entries, mt_cols = load_batch_csv(multi_target_csv)
    assert mt_cols == ["name", "smiles", "protein_path"]
    assert len(mt_entries) == 2
    assert mt_entries[0].complex_name == "1a0q"
    assert mt_entries[0].protein_path == Path("data/1a0q/1a0q_protein_processed.pdb")
    assert mt_entries[1].complex_name == "1a0q_custom"
    assert mt_entries[1].ligand == "COc(cc1)ccc1C#N"

    # Sequence-only row (no protein_path) MUST fail fast mentioning ESMFold
    seq_only_csv = tmp_path / "seq_only.csv"
    seq_only_csv.write_text(
        "name,smiles,protein_path,protein_sequence\n"
        "bad_row,CCO,,MKTAYIAKQRQ\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="ESMFold"):
        load_batch_csv(seq_only_csv)

    # Legacy upstream header without name/smiles and missing required columns fail fast
    legacy_csv = tmp_path / "legacy.csv"
    legacy_csv.write_text(
        "complex_name,protein_path,ligand_description\n1a0q,/tmp/p.pdb,CCO\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="must include 'name' and 'smiles'"):
        load_batch_csv(legacy_csv)

    bad_cols_csv = tmp_path / "bad_cols.csv"
    bad_cols_csv.write_text("name,protein_path\nc0,/tmp/p.pdb\n", encoding="utf-8")
    with pytest.raises(ValueError, match="smiles"):
        load_batch_csv(bad_cols_csv)

    # 3. Case-insensitive Name/SMILES/Protein_Path/Protein_Sequence headers preserve original names
    mixed_case_csv = tmp_path / "drugs.csv"
    mixed_case_csv.write_text(
        "Name,ChEMBL ID,SMILES,Protein_Path\n"
        "Aspirin,CHEMBL25,CC(=O)Oc1ccccc1C(=O)O,\n"
        "Caffeine,CHEMBL113,CN1C=NC2=C1C(=O)N(C(=O)N2C)C,/alt/rec.pdb\n",
        encoding="utf-8",
    )
    mc_entries, mc_cols = load_batch_csv(
        mixed_case_csv, default_protein_path="/shared/receptor.pdb"
    )
    assert mc_cols == ["Name", "ChEMBL ID", "SMILES", "Protein_Path"]
    assert len(mc_entries) == 2
    assert mc_entries[0].complex_name == "Aspirin"
    assert mc_entries[0].ligand == "CC(=O)Oc1ccccc1C(=O)O"
    assert mc_entries[0].protein_path == Path("/shared/receptor.pdb")
    assert mc_entries[0].row_data["ChEMBL ID"] == "CHEMBL25"
    assert mc_entries[1].protein_path == Path("/alt/rec.pdb")

    mc_out_csv = tmp_path / "mc_results.csv"
    with BatchResultsCSVWriter(mc_out_csv, mc_cols) as mc_writer:
        mc_writer.write_poses(
            mc_entries[0].row_data,
            [PoseResult(1, 0.25, -6.5, -7.0, 0.2, tmp_path / "Aspirin.sdf")],
        )
    with mc_out_csv.open("r", encoding="utf-8", newline="") as fh:
        mc_reader = csv.DictReader(fh)
        assert mc_reader.fieldnames == ["Name", "ChEMBL ID", "SMILES", "Protein_Path", *RESULTS_SCORE_COLUMNS]
        mc_rows = list(mc_reader)
    assert len(mc_rows) == 1
    assert mc_rows[0]["Name"] == "Aspirin" and mc_rows[0]["ChEMBL ID"] == "CHEMBL25"
    assert mc_rows[0]["status"] == "ok"

    seq_upper_csv = tmp_path / "seq_upper.csv"
    seq_upper_csv.write_text("NAME,SMILES,PROTEIN_SEQUENCE\nbad,CCO,MKTAYI\n", encoding="utf-8")
    with pytest.raises(ValueError, match="ESMFold"):
        load_batch_csv(seq_upper_csv)


def test_ranked_sdf_writer_uncentering_confidence_and_chemistry(tmp_path: Path) -> None:
    """Verify multi-record write_poses_sdf, BatchResultsCSVWriter, uncentering & RDKit chemistry."""
    # Chiral molecule with explicit hydrogens and formal charges
    smiles = "C[C@H](O)c1ccc([N+](=O)[O-])cc1"
    mol_with_hs = Chem.AddHs(Chem.MolFromSmiles(smiles))
    assert AllChem.EmbedMolecule(mol_with_hs, AllChem.ETKDGv3()) == 0
    heavy_ref = Chem.RemoveAllHs(mol_with_hs)
    n_heavy = heavy_ref.GetNumAtoms()
    base_coords = heavy_ref.GetConformer().GetPositions().astype(np.float32)

    orig_center = np.array([15.25, -8.50, 32.75], dtype=np.float32)
    poses = [
        base_coords + np.array([1.0, 0.0, 0.0], dtype=np.float32),
        base_coords + np.array([0.0, 2.0, 0.0], dtype=np.float32),
        base_coords + np.array([0.0, 0.0, 3.0], dtype=np.float32),
    ]
    # Multi-output confidence logits (num_confidence_outputs=2) + NaN guard
    confidences = [
        mx.array([-0.85, 1.20], dtype=mx.float32),
        np.array([1.42, -0.90], dtype=np.float32),
        np.array([np.nan, 0.50], dtype=np.float32),
    ]
    assert np.isclose(extract_primary_confidence(confidences[1]), 1.42, atol=1e-6)
    assert extract_primary_confidence(confidences[2]) == -1000.0
    assert extract_primary_confidence(np.array([np.inf, 0.5])) == -1000.0
    assert extract_primary_confidence(np.array([-np.inf])) == -1000.0
    assert extract_primary_confidence(float("inf")) == -1000.0
    assert extract_primary_confidence(float("-inf")) == -1000.0

    single_sdf = tmp_path / "ranked_out" / "chiral_lig.sdf"
    results = write_poses_sdf(
        rdkit_mol=mol_with_hs,
        poses=poses,
        confidences=confidences,
        original_center=orig_center,
        sdf_path=single_sdf,
        mol_name="chiral_lig",
        remove_hs=True,
    )

    assert len(results) == 3
    assert all(isinstance(r, PoseResult) and r.sdf_path == single_sdf for r in results)
    assert [r.rank for r in results] == [1, 2, 3]
    assert np.isclose(results[0].confidence, 1.42, atol=1e-6)
    assert np.isclose(results[1].confidence, -0.85, atol=1e-6)
    assert np.isclose(results[2].confidence, -1000.0)
    assert single_sdf.is_file()

    # Round-trip RDKit read: verify 3 multi-record poses, titles, metadata, coords, charges & chirality
    written_mols = [m for m in Chem.SDMolSupplier(str(single_sdf), removeHs=False) if m is not None]
    assert len(written_mols) == 3
    assert [m.GetProp("_Name") for m in written_mols] == [
        "chiral_lig_rank1",
        "chiral_lig_rank2",
        "chiral_lig_rank3",
    ]
    assert [m.GetProp("MOL_NAME") for m in written_mols] == ["chiral_lig"] * 3
    assert [m.GetProp("POSE_RANK") for m in written_mols] == ["1", "2", "3"]
    assert [m.GetProp("DIFFDOCK_CONFIDENCE") for m in written_mols] == [
        "1.4200",
        "-0.8500",
        "-1000.0000",
    ]

    rank1_mol = written_mols[0]
    assert rank1_mol.GetNumAtoms() == n_heavy
    expected_r1_coords = poses[1] + orig_center.reshape(1, 3)
    assert np.allclose(rank1_mol.GetConformer().GetPositions(), expected_r1_coords, atol=1e-3)
    Chem.AssignStereochemistryFrom3D(rank1_mol)
    assert Chem.MolToSmiles(rank1_mol, isomericSmiles=True) == Chem.MolToSmiles(
        heavy_ref, isomericSmiles=True
    )
    charges = sorted(a.GetFormalCharge() for a in rank1_mol.GetAtoms() if a.GetFormalCharge() != 0)
    assert charges == [-1, 1]
    # Caller's molecule must NOT be mutated
    assert mol_with_hs.GetNumAtoms() > n_heavy

    # Non-finite (+/-Inf) confidence logits clamp to -1000.0 and never outrank a finite pose
    inf_conf_sdf = tmp_path / "inf_conf" / "inf_ranked.sdf"
    inf_results = write_poses_sdf(
        rdkit_mol=mol_with_hs,
        poses=poses,
        confidences=[float("inf"), -0.25, float("-inf")],
        original_center=orig_center,
        sdf_path=inf_conf_sdf,
        mol_name="inf_ranked",
        remove_hs=True,
    )
    assert [r.rank for r in inf_results] == [1, 2, 3]
    assert np.isclose(inf_results[0].confidence, -0.25, atol=1e-6)
    assert inf_results[1].confidence == -1000.0
    assert inf_results[2].confidence == -1000.0
    inf_mols = [m for m in Chem.SDMolSupplier(str(inf_conf_sdf), removeHs=False) if m is not None]
    assert [m.GetProp("DIFFDOCK_CONFIDENCE") for m in inf_mols] == [
        "-0.2500",
        "-1000.0000",
        "-1000.0000",
    ]
    assert np.allclose(
        inf_mols[0].GetConformer().GetPositions(),
        poses[1] + orig_center.reshape(1, 3),
        atol=1e-3,
    )

    # Confidence=None fallback writes multi-record SDF omitting DIFFDOCK_CONFIDENCE
    no_conf_sdf = tmp_path / "no_conf" / "unscored.sdf"
    unscored = write_poses_sdf(
        rdkit_mol=mol_with_hs,
        poses=poses[:2],
        confidences=None,
        original_center=orig_center,
        sdf_path=no_conf_sdf,
        mol_name="unscored",
        remove_hs=True,
    )
    assert len(unscored) == 2 and all(r.confidence is None for r in unscored)
    unscored_mols = [m for m in Chem.SDMolSupplier(str(no_conf_sdf), removeHs=False) if m is not None]
    assert [m.GetProp("_Name") for m in unscored_mols] == ["unscored_rank1", "unscored_rank2"]
    assert all(not m.HasProp("DIFFDOCK_CONFIDENCE") for m in unscored_mols)

    # Shared Chem.SDWriter streams multiple molecules into one combined docked_poses.sdf
    combined_sdf = tmp_path / "combined" / "docked_poses.sdf"
    combined_sdf.parent.mkdir(parents=True, exist_ok=True)
    shared_writer = Chem.SDWriter(str(combined_sdf))
    try:
        res_a = write_poses_sdf(
            mol_with_hs,
            poses[:2],
            [0.5, -0.2],
            orig_center,
            combined_sdf,
            mol_name="molA",
            vina_scores=[VinaScore(-6.5, -7.2, 0.3), VinaScore(-5.1, -5.8, 0.2)],
            writer=shared_writer,
        )
        res_b = write_poses_sdf(
            mol_with_hs,
            poses[:1],
            [0.1],
            orig_center,
            combined_sdf,
            mol_name="molB",
            vina_scores=[None],
            writer=shared_writer,
        )
    finally:
        shared_writer.close()
    combo_mols = [m for m in Chem.SDMolSupplier(str(combined_sdf), removeHs=False) if m is not None]
    assert [m.GetProp("_Name") for m in combo_mols] == ["molA_rank1", "molA_rank2", "molB_rank1"]
    assert combo_mols[0].GetProp("VINA_AFFINITY") == "-6.500"
    assert not combo_mols[2].HasProp("VINA_AFFINITY")

    # BatchResultsCSVWriter preserves input cols, omits sdf_path/sdf_file, flushes ok & error rows
    results_csv = tmp_path / "results.csv"
    in_cols = ["name", "smiles", "extra_tag"]
    with BatchResultsCSVWriter(results_csv, in_cols) as csv_w:
        csv_w.write_poses({"name": "molA", "smiles": smiles, "extra_tag": "A1"}, res_a)
        csv_w.write_error({"name": "molBad", "smiles": "bad", "extra_tag": "E1"}, ValueError("bad\nline"))
        csv_w.write_poses({"name": "molB", "smiles": smiles, "extra_tag": "B1"}, res_b)
    with results_csv.open("r", encoding="utf-8", newline="") as fh:
        reader = csv.DictReader(fh)
        assert reader.fieldnames == [*in_cols, *RESULTS_SCORE_COLUMNS]
        assert "sdf_file" not in reader.fieldnames and "sdf_path" not in reader.fieldnames
        rows = list(reader)
    assert len(rows) == 4
    assert rows[0]["name"] == "molA" and rows[0]["extra_tag"] == "A1" and rows[0]["pose_rank"] == "1"
    assert rows[0]["diffdock_confidence"] == "0.5000" and rows[0]["vina_affinity"] == "-6.500"
    assert rows[0]["status"] == "ok"
    assert rows[2]["name"] == "molBad" and rows[2]["pose_rank"] == "" and rows[2]["vina_affinity"] == ""
    assert rows[2]["status"] == "error: ValueError: bad line"
    assert rows[3]["name"] == "molB" and rows[3]["vina_affinity"] == "" and rows[3]["status"] == "ok"


def test_config_string_bool_coercion_and_model_config_mapping_safety(tmp_path: Path) -> None:
    """Verify strict bool parsing (#7), Mapping protocol (#11), and safe YAML loading (#2)."""
    quoted_yaml = tmp_path / "quoted_bools.yaml"
    quoted_yaml.write_text(
        'ode: "false"\nno_final_step_noise: "0"\nno_random: "no"\nchoose_residue: "yes"\n',
        encoding="utf-8",
    )
    cfg = load_inference_config(config_path=quoted_yaml)
    assert cfg.ode is False
    assert cfg.no_final_step_noise is False
    assert cfg.no_random is False
    assert cfg.choose_residue is True

    cfg_true = load_inference_config(cli_overrides={"ode": "true", "no_random": "1"})
    assert cfg_true.ode is True
    assert cfg_true.no_random is True

    with pytest.raises(ValueError, match="Invalid boolean"):
        load_inference_config(cli_overrides={"ode": "maybe"})

    # ModelConfig implements Mapping cleanly over raw YAML keys while keeping typed attrs
    yml = tmp_path / "model_parameters.yml"
    yml.write_text("ns: 24\nnv: 6\nall_atoms: true\ncustom_flag: 123\n", encoding="utf-8")
    mcfg = load_model_config(yml)
    assert isinstance(mcfg, Mapping)
    assert len(mcfg) == 4
    assert set(mcfg) == {"ns", "nv", "all_atoms", "custom_flag"}
    assert dict(mcfg)["custom_flag"] == 123
    assert mcfg["ns"] == 24 and mcfg.ns == 24 and mcfg.all_atoms is True
    assert mcfg.get("knn_only_graph") is True
    assert "from_dict" not in mcfg

    # Reject unsafe YAML tags by default; allow only with explicit allow_unsafe_yaml=True
    unsafe_yml = tmp_path / "unsafe.yml"
    unsafe_yml.write_text("ns: !!python/tuple [24]\n", encoding="utf-8")
    with pytest.raises(yaml.YAMLError):
        load_model_config(unsafe_yml)
    loaded_unsafe = load_model_config(unsafe_yml, allow_unsafe_yaml=True)
    assert loaded_unsafe["ns"] == (24,)


def test_complex_name_validation_and_csv_path_traversal_rejection(tmp_path: Path) -> None:
    """Reject path traversal or separator characters in complex_name (#6)."""
    assert validate_complex_name("1a0q_custom-01.v2") == "1a0q_custom-01.v2"

    for bad in ("", "   ", ".", "..", "../escape", "a/b", "a\\b", "/tmp/abs", "foo\x00bar"):
        with pytest.raises(ValueError, match="Invalid complex_name"):
            validate_complex_name(bad)

    bad_csv = tmp_path / "traversal.csv"
    bad_csv.write_text(
        "name,smiles,protein_path\n../../outside,CCO,/tmp/p.pdb\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="Invalid complex_name"):
        load_batch_csv(bad_csv)


def test_so3_nonpositive_eps_and_tilde_cache_expansion(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Guard eps<=0 against invalid int64 cast warnings and expand '~' cache dirs (#9)."""
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        assert so3._eps_to_index(0.0) == 0
        assert so3._eps_to_index(-1.0) == 0
        arr_idx = so3._eps_to_index(np.array([-5.0, 0.0, 1e-9, 100.0]))
        assert np.array_equal(arr_idx, np.array([0, 0, 0, so3.N_EPS - 1]))
        assert torus._sigma_to_index(0.0) == 0
        assert torus._sigma_to_index(-1.0) == 0

    monkeypatch.setenv("HOME", str(tmp_path))
    p_esm = esm2_cache_path("MKTAYI", cache_dir="~/esm_cache")
    assert p_esm.parent == tmp_path / "esm_cache"

    get_so3_tables(cache_dir="~/tbl_cache")
    assert (tmp_path / "tbl_cache" / "so3_tables_v1.npz").is_file()

    torus.score_norm(0.5, cache_dir="~/tbl_cache")
    assert (tmp_path / "tbl_cache" / "torus_score_norm_v1.npy").is_file()
    assert not (Path.cwd() / "~").exists()


def _load_upload_script_module():
    script_path = REPO_ROOT / "scripts" / "upload_to_hf.py"
    spec = importlib.util.spec_from_file_location("upload_to_hf_mod", script_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.mark.slow
def test_cli_e2e_config_precedence_ode_score_only_and_csv(tmp_path: Path) -> None:
    """End-to-end CLI tests: --config + CLI override, ODE, score-only (#4), CSV & traversal (#6)."""
    if not (CONVERTED_V11_DIR / "score_model" / "model.safetensors").is_file() or not PDB_6MOA.is_file():
        pytest.skip("Converted v1.1 models or 6moa PDB missing")

    esm_cache = tmp_path / "esm2_cache"
    receptor = parse_receptor_pdb(PDB_6MOA, all_atoms=False, center=True)
    rec_center = receptor.original_center.reshape(3)

    # 1. Single-complex CLI run: bundled < --config YAML < explicit CLI overrides (full 19 steps)
    out_cli = tmp_path / "cli_out"
    cfg_yaml = tmp_path / "dock_6moa.yaml"
    cfg_yaml.write_text(
        f"protein_path: {PDB_6MOA}\n"
        f"ligand: {LIG_6MOA}\n"
        f"model_dir: {CONVERTED_V11_DIR}\n"
        f"out_dir: {out_cli}\n"
        f"esm2_cache_dir: {esm_cache}\n"
        "poses: 10\n"
        "ode: false\n",
        encoding="utf-8",
    )
    rc = cli_mod.main(
        [
            "--config",
            str(cfg_yaml),
            "--poses",
            "2",
            "--seed",
            "42",
        ]
    )
    assert rc == 0
    cli_sdf = out_cli / "6moa_ligand.sdf"
    assert cli_sdf.is_file()
    assert not (out_cli / "rank1.sdf").exists()
    cli_mols = [m for m in Chem.SDMolSupplier(str(cli_sdf), removeHs=False) if m is not None]
    assert len(cli_mols) == 2
    assert [m.GetProp("_Name") for m in cli_mols] == ["6moa_ligand_rank1", "6moa_ligand_rank2"]

    rank1_mol, rank2_mol = cli_mols
    Chem.SanitizeMol(rank1_mol)
    for tag in ("MOL_NAME", "POSE_RANK", "DIFFDOCK_CONFIDENCE", "VINA_AFFINITY", "VINA_INTER", "VINA_INTRA"):
        assert rank1_mol.HasProp(tag)
    for tag in ("DIFFDOCK_CONFIDENCE", "VINA_AFFINITY", "VINA_INTER", "VINA_INTRA"):
        assert math.isfinite(float(rank1_mol.GetProp(tag)))
    assert float(rank1_mol.GetProp("DIFFDOCK_CONFIDENCE")) >= float(
        rank2_mol.GetProp("DIFFDOCK_CONFIDENCE")
    )
    r1_center = rank1_mol.GetConformer().GetPositions().mean(axis=0)
    assert np.linalg.norm(r1_center - rec_center) < 25.0

    # 2. ODE mode via CLI flag (--ode overrides YAML ode: false)
    out_ode = tmp_path / "ode_out"
    rc_ode = cli_mod.main(
        [
            "--config",
            str(cfg_yaml),
            "--out_dir",
            str(out_ode),
            "--ode",
            "--poses",
            "1",
            "--inference_steps",
            "10",
            "--actual_steps",
            "10",
            "--seed",
            "7",
        ]
    )
    assert rc_ode == 0 and (out_ode / "6moa_ligand.sdf").is_file()

    # 3. Score-only docking with --score_model_dir only (verifies #4 require_confidence=False)
    out_score_only = tmp_path / "score_only_out"
    score_only_cfg = load_inference_config(
        cli_overrides={
            "score_model_dir": str(CONVERTED_V11_DIR / "score_model"),
            "esm2_cache_dir": str(esm_cache),
            "poses": 1,
            "inference_steps": 10,
            "actual_steps": 10,
            "seed": 7,
        }
    )
    ranked_so = cli_mod.dock_complex(
        PDB_6MOA, LIG_6MOA, out_score_only, cfg=score_only_cfg, skip_confidence=True
    )
    assert len(ranked_so) == 1 and ranked_so[0][1] == out_score_only / "complex.sdf"
    assert (out_score_only / "complex.sdf").is_file()

    # 4. Batch CSV run + path-traversal rejection in run_inference (#6)
    batch_csv = tmp_path / "batch.csv"
    batch_csv.write_text(
        "name,smiles,protein_path\n"
        f"6moa_batch,{LIG_6MOA},{PDB_6MOA}\n",
        encoding="utf-8",
    )
    out_batch = tmp_path / "batch_out"
    batch_cfg = load_inference_config(
        cli_overrides={
            "ligand_csv": str(batch_csv),
            "model_dir": str(CONVERTED_V11_DIR),
            "out_dir": str(out_batch),
            "esm2_cache_dir": str(esm_cache),
            "poses": 1,
            "inference_steps": 10,
            "actual_steps": 10,
            "seed": 11,
        }
    )
    batch_res = cli_mod.run_inference(batch_cfg)
    assert "6moa_batch" in batch_res
    assert (out_batch / "6moa_batch.sdf").is_file()
    assert (out_batch / "results.csv").is_file()

    bad_cfg = load_inference_config(
        cli_overrides={
            "protein_path": str(PDB_6MOA),
            "ligand": str(LIG_6MOA),
            "complex_name": "../escape",
            "out_dir": str(tmp_path / "escaped"),
        }
    )
    with pytest.raises(ValueError, match="Invalid complex_name"):
        cli_mod.run_inference(bad_cfg)

    assert "torch" not in sys.modules


def test_upload_to_hf_staging_guards_and_cli(tmp_path: Path) -> None:
    """Verify upload_to_hf hardlinking, frontmatter, manifests, overlap guards & CLI (#12)."""
    upload_mod = _load_upload_script_module()

    models_dir = tmp_path / "models"
    for sub, cls_name in (
        ("score_model", "DiffDockScoreModel"),
        ("confidence_model", "DiffDockConfidenceModel"),
    ):
        sub_dir = models_dir / sub
        sub_dir.mkdir(parents=True)
        st_path = sub_dir / "model.safetensors"
        st_path.write_bytes(f"dummy-{sub}-safetensors-bytes".encode())
        (sub_dir / "model_parameters.yml").write_text("ns: 24\n", encoding="utf-8")
        per_manifest = {
            "source_ckpt": f"{sub}.pt",
            "model_class": cls_name,
            "num_tensors": 10,
            "num_params": 1000,
            "dtype": "float32",
            "sha256": sha256_file(st_path),
        }
        (sub_dir / "manifest.json").write_text(json.dumps(per_manifest), encoding="utf-8")

    staging_dir = tmp_path / "hf_staging"
    root_manifest = upload_mod.stage_hf_bundle(
        models_dir, staging_dir, "testuser/diffdock-l-mlx"
    )

    # Hardlink inode match & distinct root vs per-model manifests
    for sub in ("score_model", "confidence_model"):
        src_st = models_dir / sub / "model.safetensors"
        dst_st = staging_dir / sub / "model.safetensors"
        assert dst_st.stat().st_ino == src_st.stat().st_ino
        assert root_manifest["staging_link_modes"][sub] == "hardlink"
        sub_man = json.loads((staging_dir / sub / "manifest.json").read_text(encoding="utf-8"))
        assert "models" not in sub_man and sub_man["sha256"] == root_manifest["models"][sub]["sha256"]

    saved_root = json.loads((staging_dir / "manifest.json").read_text(encoding="utf-8"))
    assert set(saved_root["models"]) == {"score_model", "confidence_model"}
    assert (staging_dir / "default_inference_args.yaml").is_file()
    assert (staging_dir / "LICENSE").is_file()

    # README YAML frontmatter contains license: mit
    readme = (staging_dir / "README.md").read_text(encoding="utf-8")
    assert readme.startswith("---\n")
    frontmatter = yaml.safe_load(readme.split("---", 2)[1])
    assert frontmatter["license"] == "mit"

    # Bidirectional overlap guards prevent rmtree from deleting source weights
    for bad_staging in (models_dir, models_dir / "score_model", tmp_path):
        with pytest.raises(ValueError, match="overlaps"):
            upload_mod.stage_hf_bundle(models_dir, bad_staging, "testuser/diffdock-l-mlx")
    assert (models_dir / "score_model" / "model.safetensors").is_file()

    # --stage-only and --upload are mutually exclusive
    parser = upload_mod.build_arg_parser()
    assert parser.parse_args([]).upload is False
    assert parser.parse_args(["--stage-only"]).upload is False
    assert parser.parse_args(["--upload"]).upload is True
    with pytest.raises(SystemExit) as exc_info:
        parser.parse_args(["--stage-only", "--upload"])
    assert exc_info.value.code == 2


def test_vinametal_config_sdf_metadata_errors_and_lazy_import(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify lazy import purity, Vina config/SDF metadata/ranking, missing-extra & prep guards."""
    # 1. Clean subprocess confirms zero torch / vina_metal / meeko / pandas imported eagerly
    probe = subprocess.run(
        [
            sys.executable,
            "-c",
            (
                "import sys, diffdock_mlx, diffdock_mlx.cli, diffdock_mlx.config, "
                "diffdock_mlx.io, diffdock_mlx.io.vina, diffdock_mlx.io.posebusters\n"
                "from diffdock_mlx import DiffDock\n"
                "assert callable(DiffDock) and callable(diffdock_mlx.dock_complex) "
                "and callable(diffdock_mlx.dock_batch)\n"
                "for mod in ('torch', 'vina_metal', 'meeko', 'pandas', 'posebusters'):\n"
                "    assert mod not in sys.modules, f'{mod} imported eagerly'\n"
            ),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert probe.returncode == 0, probe.stderr

    # 2. InferenceConfig Vina defaults (enabled by default, rank_by="confidence"), validation & CLI
    cfg_default = load_inference_config()
    assert cfg_default.vina_score is True
    assert cfg_default.vina_sf == "vina"
    assert cfg_default.rank_by == "confidence"

    cfg_no_vina = load_inference_config(cli_overrides={"vina_score": False})
    assert cfg_no_vina.vina_score is False
    assert cfg_no_vina.rank_by == "confidence"

    cfg_vina = load_inference_config(
        cli_overrides={"rank_by": "VINA", "vina_sf": "VINARDO"}
    )
    assert cfg_vina.vina_score is True
    assert cfg_vina.vina_sf == "vinardo"
    assert cfg_vina.rank_by == "vina"

    # CLI --rank_by vina overrides a YAML vina_score: false, while explicit conflict raises ValueError
    no_vina_yaml = tmp_path / "no_vina.yaml"
    no_vina_yaml.write_text("vina_score: false\n", encoding="utf-8")
    cfg_override = load_inference_config(
        config_path=no_vina_yaml,
        cli_overrides={"rank_by": "vina"},
    )
    assert cfg_override.vina_score is True and cfg_override.rank_by == "vina"

    with pytest.raises(ValueError, match="rank_by='vina' requires vina_score=True"):
        load_inference_config(cli_overrides={"vina_score": False, "rank_by": "vina"})
    with pytest.raises(ValueError, match="Unsupported vina_sf"):
        load_inference_config(cli_overrides={"vina_sf": "ad4"})
    with pytest.raises(ValueError, match="Unsupported rank_by"):
        load_inference_config(cli_overrides={"rank_by": "rmsd"})

    parser = cli_mod.build_arg_parser()
    parsed_empty = parser.parse_args([])
    assert parsed_empty.vina_score is None
    assert parsed_empty.vina_sf is None
    assert parsed_empty.rank_by is None
    assert parser.parse_args(["--vina_score", "true"]).vina_score is True
    assert parser.parse_args(["--vina_score", "false"]).vina_score is False
    for bad_vina_argv in (["--vina_score", "maybe"], ["--no_vina_score"]):
        with pytest.raises(SystemExit) as exc_vina:
            parser.parse_args(bad_vina_argv)
        assert exc_vina.value.code == 2

    # 3. write_poses_sdf metadata properties, rank_by="vina" tie-break & None-last, skip-conf
    mol = Chem.AddHs(Chem.MolFromSmiles("CCO"))
    assert AllChem.EmbedMolecule(mol, AllChem.ETKDGv3()) == 0
    mol_noh = Chem.RemoveAllHs(mol)
    base = np.asarray(mol_noh.GetConformer().GetPositions(), dtype=np.float64)
    poses = [base + np.array([float(i), 0.0, 0.0]) for i in range(3)]
    center = np.array([10.0, -5.0, 2.0], dtype=np.float64)
    confs = [0.5, -1.0, 0.2]
    vscores = [
        None,
        VinaScore(affinity=-7.25, inter=-8.50, intra=0.12),
        VinaScore(affinity=-7.25, inter=-8.50, intra=0.12),
    ]

    out_vina_sdf = tmp_path / "ranked_by_vina" / "ethanol.sdf"
    ranked_v = write_poses_sdf(
        mol,
        poses,
        confs,
        center,
        out_vina_sdf,
        mol_name="ethanol",
        remove_hs=True,
        vina_scores=vscores,
        rank_by="vina",
    )
    # Pose 2 (aff -7.25, conf 0.2) beats Pose 1 (aff -7.25, conf -1.0); Pose 0 (None) is last
    assert [round(r.confidence, 2) for r in ranked_v if r.confidence is not None] == [0.2, -1.0, 0.5]
    v_mols = [m for m in Chem.SDMolSupplier(str(out_vina_sdf), removeHs=False) if m is not None]
    assert len(v_mols) == 3
    r1, _, r3 = v_mols
    assert r1.GetProp("_Name") == "ethanol_rank1"
    assert r1.GetProp("MOL_NAME") == "ethanol" and r1.GetProp("POSE_RANK") == "1"
    assert r1.GetProp("DIFFDOCK_CONFIDENCE") == "0.2000"
    assert r1.GetProp("VINA_AFFINITY") == "-7.250"
    assert r1.GetProp("VINA_INTER") == "-8.500"
    assert r1.GetProp("VINA_INTRA") == "0.120"
    assert r3.GetProp("DIFFDOCK_CONFIDENCE") == "0.5000"
    assert not r3.HasProp("VINA_AFFINITY")

    out_nconf_sdf = tmp_path / "skip_conf_vina" / "ethanol.sdf"
    ranked_nc = write_poses_sdf(
        mol,
        poses,
        None,
        center,
        out_nconf_sdf,
        mol_name="ethanol",
        remove_hs=True,
        vina_scores=[
            VinaScore(-2.0, -2.5, 0.1),
            VinaScore(-6.5, -7.0, 0.2),
            None,
        ],
        rank_by="vina",
    )
    assert len(ranked_nc) == 3
    nc_mols = [m for m in Chem.SDMolSupplier(str(out_nconf_sdf), removeHs=False) if m is not None]
    nc1 = nc_mols[0]
    assert not nc1.HasProp("DIFFDOCK_CONFIDENCE")
    assert nc1.GetProp("VINA_AFFINITY") == "-6.500"

    with pytest.raises(ValueError, match="Unsupported rank_by"):
        write_poses_sdf(
            mol, poses, confs, center, tmp_path / "bad_rank" / "x.sdf", rank_by="invalid"
        )

    # 4. Missing vina-metal raises clear install hint
    with monkeypatch.context() as mp:
        mp.setitem(sys.modules, "vina_metal", None)
        with pytest.raises(RuntimeError, match=r"pip install vina-metal"):
            score_poses_vinametal(tmp_path / "missing.pdb", mol_noh, poses[:1], center)

    # 5. Graceful Meeko receptor & per-pose prep error handling (warns & returns None, zero crash)
    pytest.importorskip("vina_metal")
    with warnings.catch_warnings(record=True) as rec_warns:
        warnings.simplefilter("always")
        bad_rec = score_poses_vinametal(tmp_path / "does_not_exist.pdb", mol_noh, poses[:2], center)
    assert bad_rec == [None, None]
    assert any("receptor preparation failed" in str(w.message).lower() for w in rec_warns)

    if PDB_6MOA.is_file() and LIG_6MOA.is_file():
        rec_6moa = parse_receptor_pdb(PDB_6MOA, all_atoms=False, center=True)
        lig_6moa = next(m for m in Chem.SDMolSupplier(str(LIG_6MOA), removeHs=True) if m is not None)
        good_pose = (
            np.asarray(lig_6moa.GetConformer().GetPositions(), dtype=np.float64)
            - rec_6moa.original_center.reshape(1, 3)
        )
        nan_pose = np.full_like(good_pose, np.nan)
        with warnings.catch_warnings(record=True) as pose_warns:
            warnings.simplefilter("always")
            mixed = score_poses_vinametal(
                PDB_6MOA,
                lig_6moa,
                [good_pose, nan_pose],
                rec_6moa.original_center,
            )
        assert isinstance(mixed[0], VinaScore) and math.isfinite(mixed[0].affinity)
        assert mixed[1] is None
        assert any("ligand preparation failed" in str(w.message).lower() for w in pose_warns)

    assert "torch" not in sys.modules


@pytest.mark.slow
def test_cli_e2e_vinametal_inplace_scoring_and_ranking(tmp_path: Path) -> None:
    """Live Metal VinaMetal E2E on 6moa: 0.0 A movement, 4 SDF tags, vina/vinardo & skip_conf."""
    pytest.importorskip("vina_metal")
    if not (CONVERTED_V11_DIR / "score_model" / "model.safetensors").is_file() or not PDB_6MOA.is_file():
        pytest.skip("Converted v1.1 models or 6moa PDB missing")

    esm_cache = tmp_path / "esm2_cache"

    # 1. Exact 0.0 A movement + default vina_score=True vs --vina_score false vs --rank_by vina
    out_default_nm = tmp_path / "no_model_default"
    out_novina_nm = tmp_path / "no_model_no_vina"
    out_rank_vina_nm = tmp_path / "no_model_rank_vina"
    common_nm = [
        "--protein_path",
        str(PDB_6MOA),
        "--ligand",
        str(LIG_6MOA),
        "--model_dir",
        str(CONVERTED_V11_DIR),
        "--esm2_cache_dir",
        str(esm_cache),
        "--no_model",
        "--poses",
        "2",
        "--inference_steps",
        "4",
        "--actual_steps",
        "4",
        "--pb_filter",
        "none",
        "--seed",
        "42",
    ]
    # Default CLI run (NO --vina_score flag): scores in place with VinaMetal, ranks by confidence
    assert cli_mod.main([*common_nm, "--out_dir", str(out_default_nm)]) == 0
    # --vina_score false: skips VinaMetal (only DIFFDOCK_CONFIDENCE tag)
    assert cli_mod.main([*common_nm, "--out_dir", str(out_novina_nm), "--vina_score", "false"]) == 0
    # --rank_by vina (NO --vina_score flag needed): sorts ascending by VINA_AFFINITY
    assert cli_mod.main([*common_nm, "--out_dir", str(out_rank_vina_nm), "--rank_by", "vina"]) == 0

    def _read_ranked(d: Path, filename: str = "6moa_ligand.sdf") -> list[Chem.Mol]:
        sdf_file = d / filename
        assert sdf_file.is_file()
        mols = [m for m in Chem.SDMolSupplier(str(sdf_file), removeHs=False) if m is not None]
        assert len(mols) == 2
        return mols

    default_nm_mols = _read_ranked(out_default_nm)
    novina_nm_mols = _read_ranked(out_novina_nm)
    rank_vina_nm_mols = _read_ranked(out_rank_vina_nm)

    # Default run embeds all 4 tags and ranks descending by DiffDock confidence
    for m in default_nm_mols:
        for tag in ("DIFFDOCK_CONFIDENCE", "VINA_AFFINITY", "VINA_INTER", "VINA_INTRA"):
            assert m.HasProp(tag) and math.isfinite(float(m.GetProp(tag)))
    assert float(default_nm_mols[0].GetProp("DIFFDOCK_CONFIDENCE")) >= float(
        default_nm_mols[1].GetProp("DIFFDOCK_CONFIDENCE")
    )

    # --vina_score false embeds ONLY DIFFDOCK_CONFIDENCE and matches default coordinates to 0.0 A
    for m in novina_nm_mols:
        assert m.HasProp("DIFFDOCK_CONFIDENCE")
        for tag in ("VINA_AFFINITY", "VINA_INTER", "VINA_INTRA"):
            assert not m.HasProp(tag)

    novina_coords = [
        np.asarray(m.GetConformer().GetPositions(), dtype=np.float64) for m in novina_nm_mols
    ]
    for group in (default_nm_mols, rank_vina_nm_mols):
        coords = [np.asarray(m.GetConformer().GetPositions(), dtype=np.float64) for m in group]
        matched_dists = [
            min(float(np.max(np.abs(c - nc))) for nc in novina_coords) for c in coords
        ]
        assert max(matched_dists) == 0.0, (
            f"VinaMetal moved coordinates by {max(matched_dists):.3e} A"
        )
    assert float(rank_vina_nm_mols[0].GetProp("VINA_AFFINITY")) <= float(
        rank_vina_nm_mols[1].GetProp("VINA_AFFINITY")
    )

    # 2. Live Metal GPU score + confidence CLI run with --rank_by vina (no --vina_score needed)
    out_live_vina = tmp_path / "live_vina"
    rc = cli_mod.main(
        [
            "--protein_path",
            str(PDB_6MOA),
            "--ligand",
            str(LIG_6MOA),
            "--model_dir",
            str(CONVERTED_V11_DIR),
            "--out_dir",
            str(out_live_vina),
            "--esm2_cache_dir",
            str(esm_cache),
            "--poses",
            "2",
            "--inference_steps",
            "10",
            "--actual_steps",
            "10",
            "--pb_filter",
            "none",
            "--seed",
            "42",
            "--rank_by",
            "vina",
        ]
    )
    assert rc == 0
    live_mols = _read_ranked(out_live_vina)
    for m in live_mols:
        Chem.SanitizeMol(m)
        for tag in ("DIFFDOCK_CONFIDENCE", "VINA_AFFINITY", "VINA_INTER", "VINA_INTRA"):
            assert m.HasProp(tag) and math.isfinite(float(m.GetProp(tag)))

    affs = [float(m.GetProp("VINA_AFFINITY")) for m in live_mols]
    assert affs[0] <= affs[1]

    # Re-scoring written SDF poses in place reproduces embedded VINA_* tags (zero coord shift)
    zero_center = np.zeros((3,), dtype=np.float64)
    rescore_vina = score_poses_vinametal(
        PDB_6MOA,
        live_mols[0],
        [np.asarray(m.GetConformer().GetPositions(), dtype=np.float64) for m in live_mols],
        zero_center,
        sf_name="vina",
    )
    for m, rs in zip(live_mols, rescore_vina, strict=True):
        assert rs is not None
        # Allow tiny V2000 SDF 4-decimal coordinate formatting quantization (<= 1% or 0.01 kcal/mol)
        assert math.isclose(rs.affinity, float(m.GetProp("VINA_AFFINITY")), rel_tol=1e-2, abs_tol=1e-2)
        assert math.isclose(rs.inter, float(m.GetProp("VINA_INTER")), rel_tol=1e-2, abs_tol=1e-2)
        assert math.isclose(rs.intra, float(m.GetProp("VINA_INTRA")), rel_tol=1e-2, abs_tol=1e-2)

    # 3. Live CLI run with --vina_sf vinardo (default vina_score=True, no --vina_score needed)
    out_vinardo = tmp_path / "live_vinardo"
    rc_v = cli_mod.main(
        [
            "--protein_path",
            str(PDB_6MOA),
            "--ligand",
            str(LIG_6MOA),
            "--model_dir",
            str(CONVERTED_V11_DIR),
            "--out_dir",
            str(out_vinardo),
            "--esm2_cache_dir",
            str(esm_cache),
            "--poses",
            "1",
            "--inference_steps",
            "10",
            "--actual_steps",
            "10",
            "--seed",
            "42",
            "--vina_sf",
            "vinardo",
        ]
    )
    assert rc_v == 0
    vinardo_mol = next(
        m
        for m in Chem.SDMolSupplier(str(out_vinardo / "6moa_ligand.sdf"), removeHs=False)
        if m is not None
    )
    rs_vinardo = score_poses_vinametal(
        PDB_6MOA,
        vinardo_mol,
        [np.asarray(vinardo_mol.GetConformer().GetPositions(), dtype=np.float64)],
        zero_center,
        sf_name="vinardo",
    )[0]
    assert rs_vinardo is not None
    assert math.isclose(
        rs_vinardo.affinity, float(vinardo_mol.GetProp("VINA_AFFINITY")), rel_tol=1e-2, abs_tol=1e-2
    )

    # 4. Score-only dock_complex(skip_confidence=True) + rank_by="vina" with score_model_dir only
    out_skip = tmp_path / "skip_conf_live_vina"
    score_only_cfg = load_inference_config(
        cli_overrides={
            "score_model_dir": str(CONVERTED_V11_DIR / "score_model"),
            "poses": 2,
            "inference_steps": 10,
            "actual_steps": 10,
            "seed": 42,
            "rank_by": "vina",
            "pb_filter": "none",
            "esm2_cache_dir": str(esm_cache),
        }
    )
    skip_res = cli_mod.dock_complex(
        protein_pdb=PDB_6MOA,
        ligand_input=str(LIG_6MOA),
        out_dir=out_skip,
        cfg=score_only_cfg,
        skip_confidence=True,
    )
    assert len(skip_res) == 2
    skip_mols = _read_ranked(out_skip, filename="complex.sdf")
    assert not skip_mols[0].HasProp("DIFFDOCK_CONFIDENCE")
    assert float(skip_mols[0].GetProp("VINA_AFFINITY")) <= float(
        skip_mols[1].GetProp("VINA_AFFINITY")
    )
    assert "torch" not in sys.modules


def test_vinametal_scoring_functions_config_and_cli_validation() -> None:
    """Verify all 6 vina-metal>=0.2.0 presets are accepted by InferenceConfig/CLI and bad names rejected."""
    expected = ("vina", "default", "vinardo", "ad4_scoring", "dkoes_scoring", "dkoes_fast")
    assert expected == VALID_VINA_SCORING_FUNCTIONS

    parser = cli_mod.build_arg_parser()
    for sf in expected:
        cfg_direct = InferenceConfig(vina_sf=sf.upper())
        assert cfg_direct.vina_sf == sf
        cfg_loaded = load_inference_config(cli_overrides={"vina_sf": f"  {sf.upper()}  "})
        assert cfg_loaded.vina_sf == sf
        parsed = parser.parse_args(["--vina_sf", sf])
        assert parsed.vina_sf == sf

    for bad_sf in ("ad4", "smina", "unknown"):
        with pytest.raises(ValueError, match="Unsupported vina_sf"):
            InferenceConfig(vina_sf=bad_sf)
        with pytest.raises(ValueError, match="Unsupported vina_sf"):
            load_inference_config(cli_overrides={"vina_sf": bad_sf})
        with pytest.raises(SystemExit) as exc_info:
            parser.parse_args(["--vina_sf", bad_sf])
        assert exc_info.value.code == 2
        with pytest.raises(ValueError, match="Unsupported Vina scoring function"):
            score_poses_vinametal(
                PDB_6MOA,
                Chem.MolFromSmiles("CCO"),
                [np.zeros((3, 3), dtype=np.float64)],
                np.zeros((3,), dtype=np.float64),
                sf_name=bad_sf,
            )

    assert "torch" not in sys.modules


@pytest.mark.slow
@pytest.mark.parametrize("sf_name", VALID_VINA_SCORING_FUNCTIONS)
def test_vinametal_all_scoring_functions_parity(sf_name: str, tmp_path: Path) -> None:
    """Verify exact Metal parity (<1e-4 kcal/mol) vs VinaMetal(sf_name).score() across all 6 presets."""
    pytest.importorskip("vina_metal")
    if not PDB_6MOA.is_file() or not LIG_6MOA.is_file():
        pytest.skip("6moa tutorial files missing")

    import meeko
    from vina_metal import VinaMetal
    from vina_metal.prep import prep_receptor

    from diffdock_mlx.io.vina import _prepare_receptor_pdbqt

    rec_6moa = parse_receptor_pdb(PDB_6MOA, all_atoms=False, center=True)
    lig_6moa = next(m for m in Chem.SDMolSupplier(str(LIG_6MOA), removeHs=True) if m is not None)
    uncentered_coords = np.asarray(lig_6moa.GetConformer().GetPositions(), dtype=np.float64)
    centered_pose = uncentered_coords - rec_6moa.original_center.reshape(1, 3)

    # Reference evaluation directly via VinaMetal(sf_name).score() on identical Meeko PDBQTs
    rec_pdbqt = _prepare_receptor_pdbqt(PDB_6MOA, tmp_path, prep_receptor)
    lig_with_h = Chem.AddHs(lig_6moa, addCoords=True)
    preparator = meeko.MoleculePreparation(rigid_macrocycles=True)
    mol_setups = preparator.prepare(lig_with_h)
    pdbqt_str, is_ok, err_msg = meeko.PDBQTWriterLegacy.write_string(mol_setups[0])
    assert is_ok, err_msg

    vm_ref = VinaMetal(sf_name=sf_name)
    vm_ref.set_receptor(rec_pdbqt)
    vm_ref.set_ligand_from_string(pdbqt_str, name="6moa_ref")
    lig_center = uncentered_coords.mean(axis=0).tolist()
    vm_ref.compute_vina_maps(center=lig_center, box_size=[20.0, 20.0, 20.0], spacing=0.375)
    ref_aff, ref_inter, ref_intra = (float(x) for x in vm_ref.score(use_non_cache=True))

    scored = score_poses_vinametal(
        rec_pdbqt,
        lig_6moa,
        [centered_pose],
        rec_6moa.original_center,
        sf_name=sf_name,
        remove_hs=True,
    )[0]
    assert isinstance(scored, VinaScore)
    assert all(math.isfinite(v) for v in (scored.affinity, scored.inter, scored.intra))
    assert abs(scored.affinity - ref_aff) < 1e-4, (
        f"{sf_name} affinity diff: {scored.affinity} vs {ref_aff}"
    )
    assert abs(scored.inter - ref_inter) < 1e-4, (
        f"{sf_name} inter diff: {scored.inter} vs {ref_inter}"
    )
    assert abs(scored.intra - ref_intra) < 1e-4, (
        f"{sf_name} intra diff: {scored.intra} vs {ref_intra}"
    )

    if sf_name == "default":
        vina_res = score_poses_vinametal(
            rec_pdbqt,
            lig_6moa,
            [centered_pose],
            rec_6moa.original_center,
            sf_name="vina",
            remove_hs=True,
        )[0]
        assert isinstance(vina_res, VinaScore)
        assert abs(scored.affinity - vina_res.affinity) < 1e-6
        assert abs(scored.inter - vina_res.inter) < 1e-6
        assert abs(scored.intra - vina_res.intra) < 1e-6

    assert "torch" not in sys.modules


@pytest.mark.slow
def test_cli_e2e_batch_csv_single_multiple_sdf_and_results_csv(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Live Metal E2E batch screening: name,smiles CSV, single/multiple SDF, results.csv & receptor cache."""
    pytest.importorskip("vina_metal")
    if not (CONVERTED_V11_DIR / "score_model" / "model.safetensors").is_file() or not PDB_6MOA.is_file():
        pytest.skip("Converted v1.1 models or 6moa PDB missing")

    import diffdock_mlx.featurization.protein as prot_mod

    esm_cache = tmp_path / "esm2_cache"
    batch_csv = tmp_path / "ligands.csv"
    batch_csv.write_text(
        "name,smiles,catalog_id\n"
        "aspirin,CC(=O)Oc1ccccc1C(=O)O,CAT-001\n"
        "bad_mol,not_a_smiles,CAT-BAD\n"
        "caffeine,CN1C=NC2=C1C(=O)N(C(=O)N2C)C,CAT-002\n",
        encoding="utf-8",
    )
    expected_cols = [
        "name",
        "smiles",
        "catalog_id",
        "pose_rank",
        "diffdock_confidence",
        "vina_affinity",
        "vina_inter",
        "vina_intra",
        "pb_valid",
        "pb_failed",
        "status",
    ]

    # 1. --sdf_mode single (default): per-molecule <name>.sdf, error isolation & shared-protein cache
    parse_calls = 0
    orig_parse = prot_mod.parse_receptor_pdb

    def _spied_parse(*args, **kwargs):
        nonlocal parse_calls
        parse_calls += 1
        return orig_parse(*args, **kwargs)

    out_single = tmp_path / "batch_single"
    with monkeypatch.context() as mp:
        mp.setattr(prot_mod, "parse_receptor_pdb", _spied_parse)
        rc_single = cli_mod.main(
            [
                "--protein_path",
                str(PDB_6MOA),
                "--ligand_csv",
                str(batch_csv),
                "--model_dir",
                str(CONVERTED_V11_DIR),
                "--out_dir",
                str(out_single),
                "--esm2_cache_dir",
                str(esm_cache),
                "--poses",
                "2",
                "--inference_steps",
                "4",
                "--actual_steps",
                "4",
                "--seed",
                "42",
            ]
        )
    assert rc_single == 0
    assert parse_calls == 1, f"Expected shared receptor cached once, parsed {parse_calls} times"

    assert (out_single / "aspirin.sdf").is_file()
    assert (out_single / "caffeine.sdf").is_file()
    assert not (out_single / "bad_mol.sdf").exists()
    assert not list(out_single.rglob("rank1.sdf"))

    asp_mols = [
        m for m in Chem.SDMolSupplier(str(out_single / "aspirin.sdf"), removeHs=False) if m is not None
    ]
    caf_mols = [
        m for m in Chem.SDMolSupplier(str(out_single / "caffeine.sdf"), removeHs=False) if m is not None
    ]
    assert [m.GetProp("_Name") for m in asp_mols] == ["aspirin_rank1", "aspirin_rank2"]
    assert [m.GetProp("_Name") for m in caf_mols] == ["caffeine_rank1", "caffeine_rank2"]

    with (out_single / "results.csv").open("r", encoding="utf-8", newline="") as fh:
        reader = csv.DictReader(fh)
        assert reader.fieldnames == expected_cols
        assert "sdf_file" not in reader.fieldnames and "sdf_path" not in reader.fieldnames
        rows_single = list(reader)

    assert len(rows_single) == 5
    assert [r["name"] for r in rows_single] == ["aspirin", "aspirin", "bad_mol", "caffeine", "caffeine"]
    assert [r["catalog_id"] for r in rows_single] == ["CAT-001", "CAT-001", "CAT-BAD", "CAT-002", "CAT-002"]

    # Exact string parity between results.csv and SDF metadata tags
    for row, mol in zip([rows_single[0], rows_single[1], rows_single[3], rows_single[4]], [*asp_mols, *caf_mols], strict=True):
        assert row["status"] == "ok"
        assert row["pose_rank"] == mol.GetProp("POSE_RANK")
        assert row["diffdock_confidence"] == mol.GetProp("DIFFDOCK_CONFIDENCE")
        assert row["vina_affinity"] == mol.GetProp("VINA_AFFINITY")
        assert row["vina_inter"] == mol.GetProp("VINA_INTER")
        assert row["vina_intra"] == mol.GetProp("VINA_INTRA")
        assert row["pb_valid"] == mol.GetProp("PB_VALID")
        assert row["pb_failed"] == mol.GetProp("PB_FAILED")

    err_row = rows_single[2]
    assert err_row["status"].startswith("error:")
    for blank_col in (
        "pose_rank",
        "diffdock_confidence",
        "vina_affinity",
        "vina_inter",
        "vina_intra",
        "pb_valid",
        "pb_failed",
    ):
        assert err_row[blank_col] == ""

    # 2. --sdf_mode multiple + custom --out_csv: one combined docked_poses.sdf in CSV + rank order
    out_multi = tmp_path / "batch_multi"
    custom_csv = tmp_path / "custom_dir" / "screening_summary.csv"
    rc_multi = cli_mod.main(
        [
            "--protein_path",
            str(PDB_6MOA),
            "--ligand_csv",
            str(batch_csv),
            "--model_dir",
            str(CONVERTED_V11_DIR),
            "--out_dir",
            str(out_multi),
            "--out_csv",
            str(custom_csv),
            "--sdf_mode",
            "multiple",
            "--esm2_cache_dir",
            str(esm_cache),
            "--poses",
            "2",
            "--inference_steps",
            "4",
            "--actual_steps",
            "4",
            "--seed",
            "42",
        ]
    )
    assert rc_multi == 0
    combined_sdf = out_multi / "docked_poses.sdf"
    assert combined_sdf.is_file()
    assert not (out_multi / "aspirin.sdf").exists()
    assert not (out_multi / "caffeine.sdf").exists()

    combo_mols = [m for m in Chem.SDMolSupplier(str(combined_sdf), removeHs=False) if m is not None]
    assert [m.GetProp("_Name") for m in combo_mols] == [
        "aspirin_rank1",
        "aspirin_rank2",
        "caffeine_rank1",
        "caffeine_rank2",
    ]
    with custom_csv.open("r", encoding="utf-8", newline="") as fh:
        reader_m = csv.DictReader(fh)
        assert reader_m.fieldnames == expected_cols
        rows_multi = list(reader_m)
    assert len(rows_multi) == 5
    for row, mol in zip([rows_multi[0], rows_multi[1], rows_multi[3], rows_multi[4]], combo_mols, strict=True):
        assert row["status"] == "ok"
        assert row["pose_rank"] == mol.GetProp("POSE_RANK")
        assert row["diffdock_confidence"] == mol.GetProp("DIFFDOCK_CONFIDENCE")
        assert row["vina_affinity"] == mol.GetProp("VINA_AFFINITY")
        assert row["vina_inter"] == mol.GetProp("VINA_INTER")
        assert row["vina_intra"] == mol.GetProp("VINA_INTRA")
    assert rows_multi[2]["status"].startswith("error:")

    # 3. --vina_score false leaves vina_* columns blank while keeping diffdock_confidence & status=ok
    out_novina = tmp_path / "batch_novina"
    rc_nv = cli_mod.main(
        [
            "--protein_path",
            str(PDB_6MOA),
            "--ligand_csv",
            str(batch_csv),
            "--model_dir",
            str(CONVERTED_V11_DIR),
            "--out_dir",
            str(out_novina),
            "--esm2_cache_dir",
            str(esm_cache),
            "--poses",
            "1",
            "--inference_steps",
            "4",
            "--actual_steps",
            "4",
            "--vina_score",
            "false",
            "--seed",
            "42",
        ]
    )
    assert rc_nv == 0
    with (out_novina / "results.csv").open("r", encoding="utf-8", newline="") as fh:
        rows_nv = list(csv.DictReader(fh))
    assert len(rows_nv) == 3
    for ok_row in (rows_nv[0], rows_nv[2]):
        assert ok_row["status"] == "ok"
        assert math.isfinite(float(ok_row["diffdock_confidence"]))
        assert ok_row["vina_affinity"] == ""
        assert ok_row["vina_inter"] == ""
        assert ok_row["vina_intra"] == ""
    assert rows_nv[1]["status"].startswith("error:")
    asp_nv = next(
        m for m in Chem.SDMolSupplier(str(out_novina / "aspirin.sdf"), removeHs=False) if m is not None
    )
    assert asp_nv.HasProp("DIFFDOCK_CONFIDENCE")
    assert not asp_nv.HasProp("VINA_AFFINITY")
    assert "torch" not in sys.modules


@pytest.mark.slow
def test_cli_e2e_batched_pose_docking_matches_batch_size_one(tmp_path: Path) -> None:
    """Live Metal E2E: dock_complex with batch_size=3 matches batch_size=1 closely."""
    if not (CONVERTED_V11_DIR / "score_model" / "model.safetensors").is_file() or not PDB_6MOA.is_file():
        pytest.skip("Converted v1.1 models or 6moa PDB missing")

    from diffdock_mlx.nn.weights import load_score_and_confidence_models

    esm_cache = tmp_path / "esm2_cache"
    score_model, score_cfg, conf_model, conf_cfg = load_score_and_confidence_models(
        CONVERTED_V11_DIR / "score_model",
        CONVERTED_V11_DIR / "confidence_model",
    )

    out_b1 = tmp_path / "b1"
    out_b3 = tmp_path / "b3"
    common_overrides = {
        "poses": 3,
        "inference_steps": 5,
        "actual_steps": 5,
        "ode": True,
        "seed": 42,
        "esm2_cache_dir": str(esm_cache),
    }
    cfg_b1 = load_inference_config(cli_overrides={**common_overrides, "batch_size": 1})
    cfg_b3 = load_inference_config(cli_overrides={**common_overrides, "batch_size": 3})

    res_b1 = cli_mod.dock_complex(
        PDB_6MOA,
        LIG_6MOA,
        out_b1,
        cfg=cfg_b1,
        complex_id="6moa_b",
        seed=42,
        score_model=score_model,
        score_cfg=score_cfg,
        conf_model=conf_model,
        conf_cfg=conf_cfg,
    )
    res_b3 = cli_mod.dock_complex(
        PDB_6MOA,
        LIG_6MOA,
        out_b3,
        cfg=cfg_b3,
        complex_id="6moa_b",
        seed=42,
        score_model=score_model,
        score_cfg=score_cfg,
        conf_model=conf_model,
        conf_cfg=conf_cfg,
    )

    assert len(res_b1) == len(res_b3) == 3
    mols_b1 = [m for m in Chem.SDMolSupplier(str(out_b1 / "6moa_b.sdf"), removeHs=False) if m is not None]
    mols_b3 = [m for m in Chem.SDMolSupplier(str(out_b3 / "6moa_b.sdf"), removeHs=False) if m is not None]
    assert len(mols_b1) == len(mols_b3) == 3

    for mol in (*mols_b1, *mols_b3):
        Chem.SanitizeMol(mol)
        for tag in ("MOL_NAME", "POSE_RANK", "DIFFDOCK_CONFIDENCE", "VINA_AFFINITY", "VINA_INTER", "VINA_INTRA"):
            assert mol.HasProp(tag)
        for num_tag in ("DIFFDOCK_CONFIDENCE", "VINA_AFFINITY", "VINA_INTER", "VINA_INTRA"):
            assert math.isfinite(float(mol.GetProp(num_tag)))

    # Top-1 confidence and 3D coordinates match closely between batch_size=1 and batch_size=3
    assert math.isclose(res_b1[0][0], res_b3[0][0], rel_tol=1e-3, abs_tol=1e-2)
    c1 = np.asarray(mols_b1[0].GetConformer().GetPositions(), dtype=np.float64)
    c3 = np.asarray(mols_b3[0].GetConformer().GetPositions(), dtype=np.float64)
    assert np.allclose(c1, c3, atol=1e-2)
    assert "torch" not in sys.modules


class _DuckDataFrame:
    """Minimal duck-typed DataFrame for testing zero-pandas loader paths."""

    def __init__(self, columns: list[str], rows: list[dict[str, object]]) -> None:
        self.columns = list(columns)
        self._rows = [dict(r) for r in rows]

    def to_dict(self, orient: str = "records") -> list[dict[str, object]]:
        assert orient == "records"
        return [dict(r) for r in self._rows]


def test_load_batch_dataframe_duck_typed_nan_and_validation() -> None:
    """Verify duck-typed load_batch_dataframe handles NaN/NA, case-insensitive headers & guards."""
    df_like = _DuckDataFrame(
        ["Name", "ChEMBL ID", "SMILES", "MW", "Protein_Path"],
        [
            {
                "Name": "aspirin",
                "ChEMBL ID": "CHEMBL25",
                "SMILES": "CC(=O)Oc1ccccc1C(=O)O",
                "MW": 180.16,
                "Protein_Path": float("nan"),
            },
            {
                "Name": "caffeine",
                "ChEMBL ID": None,
                "SMILES": "CN1C=NC2=C1C(=O)N(C(=O)N2C)C",
                "MW": np.float32("nan"),
                "Protein_Path": "/alt/rec.pdb",
            },
        ],
    )
    entries, cols = load_batch_dataframe(df_like, default_protein_path="/shared/rec.pdb")
    assert cols == ["Name", "ChEMBL ID", "SMILES", "MW", "Protein_Path"]
    assert len(entries) == 2
    assert entries[0].complex_name == "aspirin"
    assert entries[0].protein_path == Path("/shared/rec.pdb")
    assert entries[0].ligand == "CC(=O)Oc1ccccc1C(=O)O"
    assert entries[0].row_data == {
        "Name": "aspirin",
        "ChEMBL ID": "CHEMBL25",
        "SMILES": "CC(=O)Oc1ccccc1C(=O)O",
        "MW": "180.16",
        "Protein_Path": "",
    }
    assert entries[1].complex_name == "caffeine"
    assert entries[1].protein_path == Path("/alt/rec.pdb")
    assert entries[1].row_data["ChEMBL ID"] == ""
    assert entries[1].row_data["MW"] == ""

    # Validation checks: type guard, missing cols, duplicate names, traversal, ESMFold fail-fast
    with pytest.raises(TypeError, match="DataFrame-like"):
        load_batch_dataframe({"name": ["a"], "smiles": ["CCO"]}, default_protein_path="/p.pdb")
    with pytest.raises(ValueError, match="must include 'name' and 'smiles'"):
        load_batch_dataframe(_DuckDataFrame(["Name"], [{"Name": "a"}]), default_protein_path="/p.pdb")
    with pytest.raises(ValueError, match="Duplicate molecule name 'dup'"):
        load_batch_dataframe(
            _DuckDataFrame(
                ["name", "smiles"],
                [{"name": "dup", "smiles": "CCO"}, {"name": "dup", "smiles": "CCC"}],
            ),
            default_protein_path="/p.pdb",
        )
    with pytest.raises(ValueError, match="Invalid complex_name"):
        load_batch_dataframe(
            _DuckDataFrame(["name", "smiles"], [{"name": "../escape", "smiles": "CCO"}]),
            default_protein_path="/p.pdb",
        )
    with pytest.raises(ValueError, match="ESMFold"):
        load_batch_dataframe(
            _DuckDataFrame(
                ["Name", "SMILES", "Protein_Sequence"],
                [{"Name": "a", "SMILES": "CCO", "Protein_Sequence": "MKTAYI"}],
            )
        )

    # If pandas is installed in the test env, also verify pd.NA / pd.NaT normalization
    if importlib.util.find_spec("pandas") is not None:
        import pandas as pd

        real_df = pd.DataFrame(
            {
                "Name": ["aspirin"],
                "Tag": pd.Series([pd.NA], dtype="string"),
                "Date": [pd.NaT],
                "SMILES": ["CC(=O)Oc1ccccc1C(=O)O"],
            }
        )
        pd_entries, pd_cols = load_batch_dataframe(real_df, default_protein_path="/shared/rec.pdb")
        assert pd_cols == ["Name", "Tag", "Date", "SMILES"]
        assert pd_entries[0].row_data["Tag"] == ""
        assert pd_entries[0].row_data["Date"] == ""


@pytest.mark.slow
def test_dock_batch_python_api_dataframe_and_csv(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Live Metal E2E for diffdock_mlx.dock_batch with DataFrame, CSV, and no-pandas fallback."""
    if not (CONVERTED_V11_DIR / "score_model" / "model.safetensors").is_file() or not PDB_6MOA.is_file():
        pytest.skip("Converted v1.1 models or 6moa PDB missing")

    import diffdock_mlx
    from diffdock_mlx.nn.weights import load_score_and_confidence_models

    esm_cache = tmp_path / "esm2_cache"
    score_model, score_cfg, conf_model, conf_cfg = load_score_and_confidence_models(
        CONVERTED_V11_DIR / "score_model",
        CONVERTED_V11_DIR / "confidence_model",
    )
    base_cfg = load_inference_config(
        cli_overrides={
            "inference_steps": 4,
            "actual_steps": 4,
            "esm2_cache_dir": str(esm_cache),
            "model_dir": str(CONVERTED_V11_DIR),
        }
    )

    has_pandas = importlib.util.find_spec("pandas") is not None
    expected_cols = ["Name", "ChEMBL ID", "SMILES", *RESULTS_SCORE_COLUMNS]
    rows_input = [
        {"Name": "aspirin", "ChEMBL ID": "CHEMBL25", "SMILES": "CC(=O)Oc1ccccc1C(=O)O"},
        {"Name": "bad_mol", "ChEMBL ID": float("nan"), "SMILES": "not_a_smiles"},
        {"Name": "caffeine", "ChEMBL ID": "CHEMBL113", "SMILES": "CN1C=NC2=C1C(=O)N(C(=O)N2C)C"},
    ]
    if has_pandas:
        import pandas as pd

        lig_df: object = pd.DataFrame(rows_input)
    else:
        lig_df = _DuckDataFrame(["Name", "ChEMBL ID", "SMILES"], rows_input)

    # 1. DataFrame input -> single-molecule SDFs + results.csv + returned table parity
    out_df = tmp_path / "api_df"
    res_df = diffdock_mlx.dock_batch(
        PDB_6MOA,
        lig_df,
        out_dir=out_df,
        cfg=base_cfg,
        poses=2,
        batch_size=2,
        seed=42,
        score_model=score_model,
        score_cfg=score_cfg,
        conf_model=conf_model,
        conf_cfg=conf_cfg,
    )
    assert (out_df / "aspirin.sdf").is_file()
    assert (out_df / "caffeine.sdf").is_file()
    assert not (out_df / "bad_mol.sdf").exists()
    assert (out_df / "results.csv").is_file()

    with (out_df / "results.csv").open("r", encoding="utf-8", newline="") as fh:
        csv_reader = csv.DictReader(fh)
        assert csv_reader.fieldnames == expected_cols
        csv_rows = list(csv_reader)
    assert len(csv_rows) == 5
    assert csv_rows[2]["Name"] == "bad_mol"
    assert csv_rows[2]["ChEMBL ID"] == ""
    assert csv_rows[2]["status"].startswith("error:")

    asp_mols = [m for m in Chem.SDMolSupplier(str(out_df / "aspirin.sdf"), removeHs=False) if m is not None]
    caf_mols = [m for m in Chem.SDMolSupplier(str(out_df / "caffeine.sdf"), removeHs=False) if m is not None]
    assert len(asp_mols) == 2 and len(caf_mols) == 2

    for row, mol in zip([csv_rows[0], csv_rows[1], csv_rows[3], csv_rows[4]], [*asp_mols, *caf_mols], strict=True):
        assert row["status"] == "ok"
        assert row["pose_rank"] == mol.GetProp("POSE_RANK")
        assert row["diffdock_confidence"] == mol.GetProp("DIFFDOCK_CONFIDENCE")
        assert row["vina_affinity"] == mol.GetProp("VINA_AFFINITY")
        assert row["vina_inter"] == mol.GetProp("VINA_INTER")
        assert row["vina_intra"] == mol.GetProp("VINA_INTRA")

    if has_pandas:
        import pandas as pd

        assert isinstance(res_df, pd.DataFrame)
        assert list(res_df.columns) == expected_cols
        assert len(res_df) == 5
        assert res_df.loc[0, "Name"] == "aspirin"
        assert res_df.loc[0, "ChEMBL ID"] == "CHEMBL25"
        assert pd.isna(res_df.loc[2, "ChEMBL ID"])
        assert str(res_df.loc[2, "status"]).startswith("error:")
        assert math.isclose(
            float(res_df.loc[0, "diffdock_confidence"]),
            float(asp_mols[0].GetProp("DIFFDOCK_CONFIDENCE")),
            abs_tol=1e-4,
        )
        assert math.isclose(
            float(res_df.loc[0, "vina_affinity"]),
            float(asp_mols[0].GetProp("VINA_AFFINITY")),
            abs_tol=1e-3,
        )
    else:
        assert isinstance(res_df, list) and res_df == csv_rows

    # 2. CSV path input + sdf_mode="multiple" + custom out_csv + vina_score=False
    csv_in = tmp_path / "in.csv"
    csv_in.write_text(
        "Name,SMILES\naspirin,CC(=O)Oc1ccccc1C(=O)O\ncaffeine,CN1C=NC2=C1C(=O)N(C(=O)N2C)C\n",
        encoding="utf-8",
    )
    out_csv_dir = tmp_path / "api_csv"
    custom_csv = tmp_path / "custom" / "batch_out.csv"
    res_csv = diffdock_mlx.dock_batch(
        PDB_6MOA,
        csv_in,
        out_dir=out_csv_dir,
        cfg=base_cfg,
        poses=1,
        sdf_mode="multiple",
        out_csv=custom_csv,
        vina_score=False,
        seed=42,
        score_model=score_model,
        score_cfg=score_cfg,
        conf_model=conf_model,
        conf_cfg=conf_cfg,
    )
    assert (out_csv_dir / "docked_poses.sdf").is_file()
    assert custom_csv.is_file()
    combo = [
        m for m in Chem.SDMolSupplier(str(out_csv_dir / "docked_poses.sdf"), removeHs=False) if m is not None
    ]
    assert [m.GetProp("_Name") for m in combo] == ["aspirin_rank1", "caffeine_rank1"]
    assert len(res_csv) == 2

    # 3. Graceful fallback to list[dict[str, str]] when pandas is unavailable
    out_nopd = tmp_path / "api_nopd"
    no_model_cfg = load_inference_config(
        cli_overrides={
            "no_model": True,
            "posebusters": False,
            "inference_steps": 2,
            "actual_steps": 2,
            "esm2_cache_dir": str(esm_cache),
            "model_dir": str(CONVERTED_V11_DIR),
        }
    )
    with monkeypatch.context() as mp:
        mp.setitem(sys.modules, "pandas", None)
        res_nopd = diffdock_mlx.dock_batch(
            PDB_6MOA,
            _DuckDataFrame(["Name", "SMILES"], [{"Name": "aspirin", "SMILES": "CC(=O)Oc1ccccc1C(=O)O"}]),
            out_dir=out_nopd,
            cfg=no_model_cfg,
            poses=1,
            vina_score=False,
            seed=42,
            score_model=score_model,
            score_cfg=score_cfg,
            conf_model=conf_model,
            conf_cfg=conf_cfg,
        )
    assert isinstance(res_nopd, list) and len(res_nopd) == 1
    assert res_nopd[0]["Name"] == "aspirin" and res_nopd[0]["status"] == "ok"
    assert "torch" not in sys.modules


@pytest.mark.slow
def test_diffdock_class_api_dock_and_batch_dock(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Live Metal E2E for DiffDock class: default seed=42, shared receptor cache & error guards."""
    if not (CONVERTED_V11_DIR / "score_model" / "model.safetensors").is_file() or not PDB_6MOA.is_file():
        pytest.skip("Converted v1.1 models or 6moa PDB missing")

    import diffdock_mlx.featurization.protein as prot_mod
    from diffdock_mlx import DiffDock

    esm_cache = tmp_path / "esm2_cache"

    # 1. Default seed=42 and missing-argument guards (zero protein/ligand passed)
    dd_bare = DiffDock(
        model_dir=CONVERTED_V11_DIR,
        esm2_cache_dir=esm_cache,
        inference_steps=4,
        actual_steps=4,
        poses=2,
        batch_size=2,
    )
    assert dd_bare.cfg.seed == 42
    assert dd_bare.cfg.poses == 2
    assert dd_bare.cfg.batch_size == 2
    with pytest.raises(ValueError, match="protein_pdb"):
        dd_bare.dock(tmp_path / "no_prot", ligand=LIG_6MOA)
    with pytest.raises(ValueError, match="ligand"):
        dd_bare.dock(tmp_path / "no_lig", protein_pdb=PDB_6MOA)
    with pytest.raises(TypeError, match="batch_dock"):
        dd_bare.dock(
            tmp_path / "df_to_dock",
            protein_pdb=PDB_6MOA,
            ligand=_DuckDataFrame(["Name", "SMILES"], [{"Name": "a", "SMILES": "CCO"}]),
        )
    with pytest.raises(ValueError, match="ligands"):
        dd_bare.batch_dock(tmp_path / "no_batch_ligs", protein_pdb=PDB_6MOA)

    # 2. dd.dock() + dd.batch_dock(DataFrame) + dd.batch_dock(CSV) share receptor cache (parsed ONCE)
    parse_calls = 0
    orig_parse = prot_mod.parse_receptor_pdb

    def _spied_parse(*args, **kwargs):
        nonlocal parse_calls
        parse_calls += 1
        return orig_parse(*args, **kwargs)

    dd = DiffDock(
        protein_pdb=PDB_6MOA,
        poses=2,
        batch_size=2,
        inference_steps=4,
        actual_steps=4,
        model_dir=CONVERTED_V11_DIR,
        esm2_cache_dir=esm_cache,
    )
    assert dd.cfg.seed == 42

    has_pandas = importlib.util.find_spec("pandas") is not None
    rows_in = [
        {"Name": "aspirin", "SMILES": "CC(=O)Oc1ccccc1C(=O)O"},
        {"Name": "caffeine", "SMILES": "CN1C=NC2=C1C(=O)N(C(=O)N2C)C"},
    ]
    if has_pandas:
        import pandas as pd

        df_in: object = pd.DataFrame(rows_in)
    else:
        df_in = _DuckDataFrame(["Name", "SMILES"], rows_in)

    csv_in = tmp_path / "screen.csv"
    csv_in.write_text(
        "Name,SMILES\naspirin,CC(=O)Oc1ccccc1C(=O)O\n",
        encoding="utf-8",
    )

    out_single = tmp_path / "dd_single"
    out_df = tmp_path / "dd_df"
    out_csv = tmp_path / "dd_csv"

    with monkeypatch.context() as mp:
        mp.setattr(prot_mod, "parse_receptor_pdb", _spied_parse)

        ranked_single = dd.dock(out_single, ligand=LIG_6MOA, complex_name="6moa_dd")
        res_df = dd.batch_dock(out_df, ligands=df_in, poses=2)
        res_csv = dd.batch_dock(out_csv, ligands=csv_in, poses=1, vina_score=False)

    assert parse_calls == 1, f"Expected shared receptor parsed once across dock+batch_dock, got {parse_calls}"

    assert len(ranked_single) == 2 and ranked_single[0][1] == out_single / "6moa_dd.sdf"
    single_mols = [
        m for m in Chem.SDMolSupplier(str(out_single / "6moa_dd.sdf"), removeHs=False) if m is not None
    ]
    assert len(single_mols) == 2
    assert single_mols[0].HasProp("DIFFDOCK_CONFIDENCE") and single_mols[0].HasProp("VINA_AFFINITY")

    assert (out_df / "aspirin.sdf").is_file() and (out_df / "caffeine.sdf").is_file()
    assert (out_df / "results.csv").is_file()
    assert len(res_df) == 4
    if has_pandas:
        import pandas as pd

        assert isinstance(res_df, pd.DataFrame)
        assert list(res_df["status"]) == ["ok"] * 4
        assert isinstance(res_csv, pd.DataFrame)
        assert len(res_csv) == 1 and res_csv.loc[0, "Name"] == "aspirin"
    else:
        assert isinstance(res_df, list) and len(res_df) == 4
        assert isinstance(res_csv, list) and len(res_csv) == 1

    assert (out_csv / "aspirin.sdf").is_file() and (out_csv / "results.csv").is_file()
    assert "torch" not in sys.modules


def test_posebusters_config_cli_lazy_import_and_diffdock_init_contract(tmp_path: Path) -> None:
    """Verify PoseBusters config/CLI validation, strict lazy imports, and DiffDock API surface."""
    # 1. Clean subprocess confirms zero posebusters/pandas/vina_metal/meeko/torch on CLI import
    probe = subprocess.run(
        [
            sys.executable,
            "-c",
            (
                "import sys, diffdock_mlx, diffdock_mlx.cli, diffdock_mlx.config, "
                "diffdock_mlx.io, diffdock_mlx.io.posebusters\n"
                "for mod in ('posebusters', 'pandas', 'vina_metal', 'meeko', 'torch'):\n"
                "    assert mod not in sys.modules, f'{mod} imported eagerly'\n"
            ),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert probe.returncode == 0, probe.stderr

    # 2. InferenceConfig defaults, YAML/CLI 3-tier precedence, case normalization & validation
    assert VALID_PB_MODES == ("dock", "dock_fast", "redock", "redock_fast")
    assert VALID_PB_FILTERS == ("none", "rank", "drop")
    cfg_default = load_inference_config()
    assert cfg_default.posebusters is True
    assert cfg_default.pb_mode == "dock"
    assert cfg_default.pb_filter == "rank"

    for valid_mode in VALID_PB_MODES:
        assert InferenceConfig(pb_mode=valid_mode).pb_mode == valid_mode
        assert (
            load_inference_config(cli_overrides={"pb_mode": valid_mode.upper()}).pb_mode
            == valid_mode
        )

    pb_yaml = tmp_path / "pb.yaml"
    pb_yaml.write_text(
        "posebusters: true\npb_mode: dock_fast\npb_filter: drop\n",
        encoding="utf-8",
    )
    cfg_yaml = load_inference_config(config_path=pb_yaml)
    assert cfg_yaml.posebusters is True
    assert cfg_yaml.pb_mode == "dock_fast"
    assert cfg_yaml.pb_filter == "drop"

    cfg_cli = load_inference_config(
        config_path=pb_yaml,
        cli_overrides={"posebusters": False, "pb_mode": "REDOCK_FAST", "pb_filter": "NONE"},
    )
    assert cfg_cli.posebusters is False
    assert cfg_cli.pb_mode == "redock_fast"
    assert cfg_cli.pb_filter == "none"

    for bad_mode in ("gen", "mol", "invalid"):
        with pytest.raises(ValueError, match="Unsupported pb_mode"):
            InferenceConfig(pb_mode=bad_mode)
    for bad_filter in ("strict", "keep", "invalid"):
        with pytest.raises(ValueError, match="Unsupported pb_filter"):
            InferenceConfig(pb_filter=bad_filter)

    # 3. CLI parser flags & validation
    parser = cli_mod.build_arg_parser()
    empty_ns = parser.parse_args([])
    assert empty_ns.posebusters is None
    assert empty_ns.pb_mode is None
    assert empty_ns.pb_filter is None
    for valid_mode in VALID_PB_MODES:
        assert parser.parse_args(["--pb_mode", valid_mode]).pb_mode == valid_mode
    parsed = parser.parse_args(
        ["--posebusters", "false", "--pb_mode", "redock", "--pb_filter", "drop"]
    )
    assert parsed.posebusters is False
    assert parsed.pb_mode == "redock"
    assert parsed.pb_filter == "drop"
    for bad_argv in (
        ["--posebusters", "maybe"],
        ["--pb_mode", "mol"],
        ["--pb_filter", "strict"],
    ):
        with pytest.raises(SystemExit) as exc_info:
            parser.parse_args(bad_argv)
        assert exc_info.value.code == 2

    # 4. API contract: PoseBusters options live on DiffDock.__init__ ONLY, NOT dock()/batch_dock()
    from diffdock_mlx import DiffDock

    init_params = inspect.signature(DiffDock.__init__).parameters
    dock_params = inspect.signature(DiffDock.dock).parameters
    batch_params = inspect.signature(DiffDock.batch_dock).parameters
    for kw in ("posebusters", "pb_mode", "pb_filter"):
        assert kw in init_params
        assert kw not in dock_params, f"DiffDock.dock() must not expose {kw}"
        assert kw not in batch_params, f"DiffDock.batch_dock() must not expose {kw}"
    assert init_params["posebusters"].default is None
    assert init_params["pb_mode"].default is None
    assert init_params["pb_filter"].default is None


@pytest.mark.parametrize("pb_mode", ("dock", "dock_fast"))
def test_posebusters_evaluate_poses_parity_dock_and_dock_fast(
    pb_mode: str,
    tmp_path: Path,
) -> None:
    """Verify evaluate_poses_posebusters matches file-based PoseBusters.bust() in dock & dock_fast."""
    pytest.importorskip("posebusters")
    if not PDB_6MOA.is_file() or not LIG_6MOA.is_file():
        pytest.skip("6moa tutorial files missing")

    from posebusters import PoseBusters

    rec_6moa = parse_receptor_pdb(PDB_6MOA, all_atoms=False, center=True)
    lig_6moa = next(m for m in Chem.SDMolSupplier(str(LIG_6MOA), removeHs=True) if m is not None)
    uncentered = np.asarray(lig_6moa.GetConformer().GetPositions(), dtype=np.float64)
    centered_valid = uncentered - rec_6moa.original_center.reshape(1, 3)
    # Create an intentionally clashing pose overlapping the first receptor CA coordinate
    ca0_uncentered = rec_6moa.ca_coords[0].astype(np.float64) + rec_6moa.original_center.reshape(3)
    centered_clash = (
        uncentered - uncentered.mean(axis=0, keepdims=True) + ca0_uncentered.reshape(1, 3)
    ) - rec_6moa.original_center.reshape(1, 3)

    pose_mols = build_uncentered_pose_mols(
        lig_6moa,
        [centered_valid, centered_clash],
        rec_6moa.original_center,
        remove_hs=True,
    )
    sdf_ref = tmp_path / f"poses_{pb_mode}.sdf"
    writer = Chem.SDWriter(str(sdf_ref))
    for i, m in enumerate(pose_mols):
        m_copy = Chem.Mol(m)
        m_copy.SetProp("_Name", f"pose_{i}")
        writer.write(m_copy)
    writer.close()

    rec_mol = load_receptor_mol(PDB_6MOA)
    res_inmem = evaluate_poses_posebusters(
        pose_mols,
        PDB_6MOA,
        mode=pb_mode,
        receptor_mol=rec_mol,
    )
    assert len(res_inmem) == 2

    df_file = PoseBusters(config=pb_mode, max_workers=0).bust(
        mol_pred=sdf_ref,
        mol_cond=PDB_6MOA,
        full_report=False,
    )
    assert len(df_file) == 2

    import pandas as pd

    for idx, pb_res in enumerate(res_inmem):
        row = df_file.iloc[idx]
        expected_failed = [str(col) for col, val in row.items() if pd.isna(val) or not bool(val)]
        assert pb_res.pb_valid is (len(expected_failed) == 0)
        assert pb_res.pb_failed == ";".join(expected_failed)

    assert res_inmem[0].pb_valid is True and res_inmem[0].pb_failed == ""
    assert res_inmem[1].pb_valid is False and res_inmem[1].pb_failed != ""

    assert evaluate_poses_posebusters([], PDB_6MOA, mode=pb_mode) == []
    with pytest.raises(ValueError, match="Unsupported PoseBusters mode"):
        evaluate_poses_posebusters(pose_mols, PDB_6MOA, mode="mol")


@pytest.mark.slow
@pytest.mark.parametrize("pb_mode", ("redock", "redock_fast"))
def test_posebusters_redock_parity_and_smiles_validation(
    pb_mode: str,
    tmp_path: Path,
) -> None:
    """Verify redock/redock_fast parity vs file-path PoseBusters.bust(), SMILES guard, and E2E."""
    pytest.importorskip("posebusters")
    if not PDB_6MOA.is_file() or not LIG_6MOA.is_file():
        pytest.skip("6moa tutorial files missing")

    import pandas as pd
    from posebusters import PoseBusters

    rec_6moa = parse_receptor_pdb(PDB_6MOA, all_atoms=False, center=True)
    lig_6moa = next(m for m in Chem.SDMolSupplier(str(LIG_6MOA), removeHs=True) if m is not None)
    uncentered = np.asarray(lig_6moa.GetConformer().GetPositions(), dtype=np.float64)
    centered_crystal = uncentered - rec_6moa.original_center.reshape(1, 3)
    centered_shifted = centered_crystal + np.array([[6.0, 0.0, 0.0]], dtype=np.float64)

    pose_mols = build_uncentered_pose_mols(
        lig_6moa,
        [centered_crystal, centered_shifted],
        rec_6moa.original_center,
        remove_hs=True,
    )
    sdf_ref = tmp_path / f"poses_{pb_mode}.sdf"
    writer = Chem.SDWriter(str(sdf_ref))
    for i, m in enumerate(pose_mols):
        m_copy = Chem.Mol(m)
        m_copy.SetProp("_Name", f"pose_{i}")
        writer.write(m_copy)
    writer.close()

    rec_mol = load_receptor_mol(PDB_6MOA)
    res_from_path = evaluate_poses_posebusters(
        pose_mols,
        PDB_6MOA,
        mode=pb_mode,
        receptor_mol=rec_mol,
        true_ligand=LIG_6MOA,
    )
    res_from_mol = evaluate_poses_posebusters(
        pose_mols,
        PDB_6MOA,
        mode=pb_mode,
        receptor_mol=rec_mol,
        true_ligand=lig_6moa,
    )
    assert len(res_from_path) == 2
    assert res_from_mol == res_from_path

    df_file = PoseBusters(config=pb_mode, max_workers=0).bust(
        mol_pred=sdf_ref,
        mol_true=LIG_6MOA,
        mol_cond=PDB_6MOA,
        full_report=False,
    )
    assert len(df_file) == 2
    assert len(df_file.columns) == (28 if pb_mode == "redock" else 27)

    for idx, pb_res in enumerate(res_from_path):
        row = df_file.iloc[idx]
        expected_failed = [str(col) for col, val in row.items() if pd.isna(val) or not bool(val)]
        assert pb_res.pb_valid is (len(expected_failed) == 0)
        assert pb_res.pb_failed == ";".join(expected_failed)

    assert res_from_path[0].pb_valid is True and res_from_path[0].pb_failed == ""
    assert res_from_path[1].pb_valid is False
    assert "rmsd_≤_2å" in res_from_path[1].pb_failed.split(";")

    # Edge cases: empty pose list, missing true_ligand, non-existent true_ligand file
    assert evaluate_poses_posebusters([], PDB_6MOA, mode=pb_mode, true_ligand=LIG_6MOA) == []
    with pytest.raises(ValueError, match="requires a 3D reference ligand file"):
        evaluate_poses_posebusters(pose_mols, PDB_6MOA, mode=pb_mode, true_ligand=None)
    with pytest.raises(FileNotFoundError, match="does not exist"):
        evaluate_poses_posebusters(
            pose_mols,
            PDB_6MOA,
            mode=pb_mode,
            receptor_mol=rec_mol,
            true_ligand=tmp_path / "missing_ref.sdf",
        )

    # SMILES inputs (normal and >255-char, confirming zero OSError: ENAMETOOLONG) fail fast
    smi_cfg = load_inference_config(
        cli_overrides={
            "posebusters": True,
            "pb_mode": pb_mode,
            "no_model": True,
            "vina_score": False,
            "inference_steps": 2,
            "actual_steps": 2,
        }
    )
    for bad_input in ("CCO", "C" * 300, Path("C" * 300)):
        with pytest.raises(ValueError, match="redock"):
            cli_mod.dock_complex(
                PDB_6MOA,
                bad_input,
                tmp_path / "out_bad_smi",
                cfg=smi_cfg,
                skip_confidence=True,
            )

    # Live DiffDock E2E with 3D reference ligand file under redock / redock_fast
    if (CONVERTED_V11_DIR / "score_model" / "model.safetensors").is_file():
        from diffdock_mlx import DiffDock

        dd = DiffDock(
            protein_pdb=PDB_6MOA,
            poses=1,
            batch_size=1,
            inference_steps=2,
            actual_steps=2,
            vina_score=False,
            posebusters=True,
            pb_mode=pb_mode,
            pb_filter="none",
            model_dir=CONVERTED_V11_DIR,
            esm2_cache_dir=tmp_path / "esm_redock",
            cfg=load_inference_config(
                cli_overrides={"no_model": True, "inference_steps": 2, "actual_steps": 2}
            ),
        )
        out_rd = tmp_path / f"e2e_{pb_mode}"
        ranked = dd.dock(out_rd, ligand=LIG_6MOA, complex_name=f"6moa_{pb_mode}")
        assert len(ranked) == 1
        sdf_out = out_rd / f"6moa_{pb_mode}.sdf"
        assert sdf_out.is_file()
        out_mols = [m for m in Chem.SDMolSupplier(str(sdf_out), removeHs=False) if m is not None]
        assert len(out_mols) == 1
        assert out_mols[0].HasProp("PB_VALID")
        assert out_mols[0].HasProp("PB_FAILED")
        assert out_mols[0].GetProp("PB_VALID") in ("True", "False")

    assert "torch" not in sys.modules


def test_posebusters_pb_filter_none_rank_drop_and_sdf_csv(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify pb_filter (none/rank/drop incl. 0-passing), SDF/CSV tags, and DiffDock cache reuse."""
    pytest.importorskip("posebusters")

    # 1. Deterministic unit tests of write_poses_sdf across pb_filter = none / rank / drop
    mol = Chem.AddHs(Chem.MolFromSmiles("CCO"))
    assert AllChem.EmbedMolecule(mol, AllChem.ETKDGv3()) == 0
    mol_noh = Chem.RemoveAllHs(mol)
    base = np.asarray(mol_noh.GetConformer().GetPositions(), dtype=np.float64)
    poses = [base + np.array([float(i), 0.0, 0.0]) for i in range(3)]
    center = np.zeros((3,), dtype=np.float64)
    # Pose 0 has highest confidence (+0.9) but FAILS PB; Pose 1 (+0.2) & Pose 2 (-0.5) PASS PB
    confs = [0.9, 0.2, -0.5]
    pb_mixed = [
        PoseBustersResult(pb_valid=False, pb_failed="minimum_distance_to_protein;volume_overlap_with_protein"),
        PoseBustersResult(pb_valid=True, pb_failed=""),
        PoseBustersResult(pb_valid=True, pb_failed=""),
    ]

    # pb_filter="none": keeps pure confidence order [0.9 (False), 0.2 (True), -0.5 (True)]
    res_none = write_poses_sdf(
        mol,
        poses,
        confs,
        center,
        tmp_path / "pb_none.sdf",
        mol_name="eth",
        pb_results=pb_mixed,
        pb_filter="none",
        rank_by="confidence",
    )
    assert [(round(r.confidence, 1), r.pb_valid) for r in res_none] == [
        (0.9, False),
        (0.2, True),
        (-0.5, True),
    ]
    none_mols = [m for m in Chem.SDMolSupplier(str(tmp_path / "pb_none.sdf"), removeHs=False) if m is not None]
    assert none_mols[0].GetProp("PB_VALID") == "False"
    assert none_mols[0].GetProp("PB_FAILED") == "minimum_distance_to_protein;volume_overlap_with_protein"
    assert none_mols[1].GetProp("PB_VALID") == "True"
    assert none_mols[1].GetProp("PB_FAILED") == ""

    # pb_filter="rank": promotes pb_valid=True ahead of False preserving confidence order inside each
    res_rank = write_poses_sdf(
        mol,
        poses,
        confs,
        center,
        tmp_path / "pb_rank.sdf",
        mol_name="eth",
        pb_results=pb_mixed,
        pb_filter="rank",
        rank_by="confidence",
    )
    assert [(r.rank, round(r.confidence, 1), r.pb_valid) for r in res_rank] == [
        (1, 0.2, True),
        (2, -0.5, True),
        (3, 0.9, False),
    ]

    # pb_filter="drop": discards Pose 0 and renumbers surviving valid poses 1..2
    res_drop = write_poses_sdf(
        mol,
        poses,
        confs,
        center,
        tmp_path / "pb_drop.sdf",
        mol_name="eth",
        pb_results=pb_mixed,
        pb_filter="drop",
        rank_by="confidence",
    )
    assert [(r.rank, round(r.confidence, 1), r.pb_valid) for r in res_drop] == [
        (1, 0.2, True),
        (2, -0.5, True),
    ]
    drop_mols = [m for m in Chem.SDMolSupplier(str(tmp_path / "pb_drop.sdf"), removeHs=False) if m is not None]
    assert [m.GetProp("_Name") for m in drop_mols] == ["eth_rank1", "eth_rank2"]

    # pb_filter="drop" when 0 poses pass: writes NO SDF file and returns []
    pb_all_fail = [PoseBustersResult(pb_valid=False, pb_failed="volume_overlap_with_protein")] * 3
    zero_sdf = tmp_path / "pb_drop_zero.sdf"
    res_zero = write_poses_sdf(
        mol,
        poses,
        confs,
        center,
        zero_sdf,
        mol_name="eth",
        pb_results=pb_all_fail,
        pb_filter="drop",
        rank_by="confidence",
    )
    assert res_zero == []
    assert not zero_sdf.exists()

    # 2. Live DiffDock class E2E: pb_filter="drop" 0-passing edge case, posebusters=False, & rec cache
    if not (CONVERTED_V11_DIR / "score_model" / "model.safetensors").is_file() or not PDB_6MOA.is_file():
        return

    import diffdock_mlx.io.posebusters as pb_mod
    from diffdock_mlx import DiffDock

    esm_cache = tmp_path / "esm2_cache"

    # (a) DiffDock(..., pb_mode="dock_fast", pb_filter="drop") inheriting cleanly into dock/batch_dock
    rec_load_calls = 0
    orig_load_rec = pb_mod.load_receptor_mol

    def _spied_load_rec(*args, **kwargs):
        nonlocal rec_load_calls
        rec_load_calls += 1
        return orig_load_rec(*args, **kwargs)

    def _always_fail_pb(
        pose_mols,
        protein_pdb,
        *,
        mode="dock",
        receptor_mol=None,
        true_ligand=None,
    ):
        del protein_pdb, mode
        assert receptor_mol is not None
        assert true_ligand is None
        return [PoseBustersResult(pb_valid=False, pb_failed="internal_energy")] * len(pose_mols)

    dd_drop = DiffDock(
        protein_pdb=PDB_6MOA,
        poses=2,
        batch_size=2,
        inference_steps=2,
        actual_steps=2,
        vina_score=False,
        posebusters=True,
        pb_mode="dock_fast",
        pb_filter="drop",
        model_dir=CONVERTED_V11_DIR,
        esm2_cache_dir=esm_cache,
        cfg=load_inference_config(cli_overrides={"no_model": True, "inference_steps": 2, "actual_steps": 2}),
    )
    assert dd_drop.cfg.posebusters is True
    assert dd_drop.cfg.pb_mode == "dock_fast"
    assert dd_drop.cfg.pb_filter == "drop"

    out_drop_single = tmp_path / "dd_drop_single"
    out_drop_batch = tmp_path / "dd_drop_batch"
    batch_csv = tmp_path / "drop_batch.csv"
    batch_csv.write_text("name,smiles\naspirin,CC(=O)Oc1ccccc1C(=O)O\n", encoding="utf-8")

    with monkeypatch.context() as mp:
        mp.setattr(pb_mod, "load_receptor_mol", _spied_load_rec)
        mp.setattr(pb_mod, "evaluate_poses_posebusters", _always_fail_pb)
        dock_empty = dd_drop.dock(out_drop_single, ligand="CCO", complex_name="eth_zero")
        dd_drop.batch_dock(out_drop_batch, ligands=batch_csv)

    assert rec_load_calls == 1, f"Expected receptor_mol cached once, loaded {rec_load_calls} times"
    assert dock_empty == []
    assert not (out_drop_single / "eth_zero.sdf").exists()
    assert not (out_drop_batch / "aspirin.sdf").exists()
    with (out_drop_batch / "results.csv").open("r", encoding="utf-8", newline="") as fh:
        drop_rows = list(csv.DictReader(fh))
    assert len(drop_rows) == 1
    assert drop_rows[0]["name"] == "aspirin"
    assert drop_rows[0]["status"] == "ok (0/2 pb_valid)"
    for col in ("pose_rank", "diffdock_confidence", "vina_affinity", "vina_inter", "vina_intra", "pb_valid", "pb_failed"):
        assert drop_rows[0][col] == ""

    # (b) DiffDock(..., posebusters=False): omits PB_VALID/PB_FAILED tags & leaves CSV pb_* blank
    dd_nopb = DiffDock(
        protein_pdb=PDB_6MOA,
        poses=1,
        batch_size=1,
        inference_steps=2,
        actual_steps=2,
        vina_score=False,
        posebusters=False,
        model_dir=CONVERTED_V11_DIR,
        esm2_cache_dir=esm_cache,
        cfg=load_inference_config(cli_overrides={"no_model": True, "inference_steps": 2, "actual_steps": 2}),
    )
    out_nopb = tmp_path / "dd_nopb"
    dd_nopb.batch_dock(out_nopb, ligands=batch_csv)
    nopb_mol = next(
        m for m in Chem.SDMolSupplier(str(out_nopb / "aspirin.sdf"), removeHs=False) if m is not None
    )
    assert not nopb_mol.HasProp("PB_VALID")
    assert not nopb_mol.HasProp("PB_FAILED")
    with (out_nopb / "results.csv").open("r", encoding="utf-8", newline="") as fh:
        nopb_rows = list(csv.DictReader(fh))
    assert len(nopb_rows) == 1
    assert nopb_rows[0]["status"] == "ok"
    assert nopb_rows[0]["pb_valid"] == ""
    assert nopb_rows[0]["pb_failed"] == ""
    assert "torch" not in sys.modules


def _make_tagged_sdf_mol(
    smiles: str,
    shift_x: float,
    title: str,
    props: dict[str, str],
) -> Chem.Mol:
    """Create a deterministic 3D heavy-atom RDKit Mol shifted by ``shift_x`` with SDF tags."""
    mol = Chem.AddHs(Chem.MolFromSmiles(smiles))
    params = AllChem.ETKDGv3()
    params.randomSeed = 42
    assert AllChem.EmbedMolecule(mol, params) == 0
    mol = Chem.RemoveAllHs(mol)
    conf = mol.GetConformer()
    for i in range(mol.GetNumAtoms()):
        p = conf.GetAtomPosition(i)
        conf.SetAtomPosition(i, (p.x + shift_x, p.y, p.z))
    mol.SetProp("_Name", title)
    for key, val in props.items():
        mol.SetProp(key, val)
    return mol


def test_pose_filter_semantics_directory_csv_lockstep_and_edge_cases(tmp_path: Path) -> None:
    """Verify pose_filter rules, tag/rank preservation, directory input, CSV lockstep, and errors."""
    from diffdock_mlx import DiffDock, pose_filter
    from diffdock_mlx.io import pose_filter as io_pose_filter

    assert pose_filter is io_pose_filter

    # Build synthetic multi-molecule SDF covering boundaries, missing/NaN tags, and fallbacks
    m_a1 = _make_tagged_sdf_mol(
        "CCO",
        1.0,
        "molA_rank1",
        {
            "MOL_NAME": "molA",
            "POSE_RANK": "1",
            "DIFFDOCK_CONFIDENCE": "1.2000",
            "VINA_AFFINITY": "-9.500",
            "VINA_INTER": "-10.000",
            "VINA_INTRA": "0.500",
            "PB_VALID": "False",
            "PB_FAILED": "volume_overlap_with_protein",
            "CUSTOM_TAG": "a1",
        },
    )
    m_a2 = _make_tagged_sdf_mol(
        "CCO",
        2.0,
        "molA_rank2",
        {
            "MOL_NAME": "molA",
            "POSE_RANK": "2",
            "DIFFDOCK_CONFIDENCE": "-0.5000",
            "VINA_AFFINITY": "-7.000",
            "VINA_INTER": "-7.400",
            "VINA_INTRA": "0.400",
            "PB_VALID": "True",
            "PB_FAILED": "",
            "CUSTOM_TAG": "a2",
        },
    )
    m_a3 = _make_tagged_sdf_mol(
        "CCO",
        3.0,
        "molA_rank3",
        {
            "MOL_NAME": "molA",
            "POSE_RANK": "3",
            "DIFFDOCK_CONFIDENCE": "-1.5000",
            "VINA_AFFINITY": "-8.200",
            "VINA_INTER": "-8.500",
            "VINA_INTRA": "0.300",
            "PB_VALID": "true",
            "PB_FAILED": "",
            "CUSTOM_TAG": "a3",
        },
    )
    m_a4 = _make_tagged_sdf_mol(
        "CCO",
        4.0,
        "molA_rank4",
        {
            "MOL_NAME": "molA",
            "POSE_RANK": "4",
            "DIFFDOCK_CONFIDENCE": "-2.1000",
            "VINA_AFFINITY": "-6.000",
            "VINA_INTER": "-6.200",
            "VINA_INTRA": "0.200",
            "PB_VALID": "True",
            "PB_FAILED": "",
        },
    )
    m_b1 = _make_tagged_sdf_mol(
        "CC(=O)O",
        5.0,
        "molB_rank1",
        {
            "MOL_NAME": "molB",
            "POSE_RANK": "1",
            "DIFFDOCK_CONFIDENCE": "0.3000",
            "VINA_AFFINITY": "-7.500",
            "VINA_INTER": "-7.900",
            "VINA_INTRA": "0.400",
            "PB_VALID": "True",
            "PB_FAILED": "",
            "CUSTOM_TAG": "b1",
        },
    )
    # Missing PB_VALID must fail both pb_valid=True and pb_valid=False
    m_b2 = _make_tagged_sdf_mol(
        "CC(=O)O",
        6.0,
        "molB_rank2",
        {
            "MOL_NAME": "molB",
            "POSE_RANK": "2",
            "DIFFDOCK_CONFIDENCE": "0.9000",
            "VINA_AFFINITY": "-8.500",
        },
    )
    # NaN DIFFDOCK_CONFIDENCE must fail conf_cutoff
    m_b3 = _make_tagged_sdf_mol(
        "CC(=O)O",
        7.0,
        "molB_rank3",
        {
            "MOL_NAME": "molB",
            "POSE_RANK": "3",
            "DIFFDOCK_CONFIDENCE": "nan",
            "VINA_AFFINITY": "-8.000",
            "PB_VALID": "True",
            "PB_FAILED": "",
        },
    )
    # Missing VINA_AFFINITY must fail vina_cutoff
    m_b4 = _make_tagged_sdf_mol(
        "CC(=O)O",
        8.0,
        "molB_rank4",
        {
            "MOL_NAME": "molB",
            "POSE_RANK": "4",
            "DIFFDOCK_CONFIDENCE": "0.5000",
            "PB_VALID": "True",
            "PB_FAILED": "",
        },
    )
    # Missing MOL_NAME tag -> fallback to _Name prefix before _rank
    m_c2 = _make_tagged_sdf_mol(
        "CCN",
        9.0,
        "molC_rank2",
        {
            "POSE_RANK": "2",
            "DIFFDOCK_CONFIDENCE": "0.1000",
            "VINA_AFFINITY": "-7.100",
            "VINA_INTER": "-7.300",
            "VINA_INTRA": "0.200",
            "PB_VALID": "True",
            "PB_FAILED": "",
            "CUSTOM_TAG": "c2",
        },
    )

    combined_sdf = tmp_path / "docked_poses.sdf"
    writer = Chem.SDWriter(str(combined_sdf))
    for m in (m_a1, m_a2, m_a3, m_a4, m_b1, m_b2, m_b3, m_b4, m_c2):
        writer.write(m)
    writer.close()

    # 1. Logical-AND filtering: pb_valid=True, conf_cutoff=-1.5 (>=), vina_cutoff=-7.0 (<=), top_k=1
    out_sdf_1 = tmp_path / "filtered_top1.sdf"
    out_csv_1 = tmp_path / "filtered_summary.csv"
    res_top1 = DiffDock.pose_filter(
        combined_sdf,
        out_sdf=out_sdf_1,
        pb_valid=True,
        conf_cutoff=-1.5,
        vina_cutoff=-7.0,
        top_k=1,
        out_csv=out_csv_1,
    )
    assert out_sdf_1.is_file() and out_csv_1.is_file()
    kept_mols = [
        m for m in Chem.SDMolSupplier(str(out_sdf_1), removeHs=False, sanitize=False) if m is not None
    ]
    assert [m.GetProp("_Name") for m in kept_mols] == ["molA_rank2", "molB_rank1", "molC_rank2"]
    # Original POSE_RANK, custom tags, Vina/PB tags, and exact 3D coordinates preserved verbatim
    assert [m.GetProp("POSE_RANK") for m in kept_mols] == ["2", "1", "2"]
    assert [m.GetProp("CUSTOM_TAG") for m in kept_mols] == ["a2", "b1", "c2"]
    assert kept_mols[0].GetProp("VINA_AFFINITY") == "-7.000"
    assert kept_mols[0].GetProp("VINA_INTER") == "-7.400"
    assert kept_mols[0].GetProp("VINA_INTRA") == "0.400"
    assert kept_mols[0].GetProp("PB_VALID") == "True"
    assert kept_mols[0].GetProp("PB_FAILED") == ""
    np.testing.assert_allclose(
        np.asarray(kept_mols[0].GetConformer().GetPositions()),
        np.asarray(m_a2.GetConformer().GetPositions()),
        atol=1e-4,
    )

    expected_summary_cols = [
        "name",
        "pose_rank",
        "diffdock_confidence",
        "vina_affinity",
        "vina_inter",
        "vina_intra",
        "pb_valid",
        "pb_failed",
    ]
    if hasattr(res_top1, "columns"):
        assert list(res_top1.columns) == expected_summary_cols
        assert list(res_top1["name"]) == ["molA", "molB", "molC"]
        assert list(res_top1["pose_rank"]) == [2, 1, 2]
    else:
        assert [r["name"] for r in res_top1] == ["molA", "molB", "molC"]
        assert [r["pose_rank"] for r in res_top1] == [2, 1, 2]

    with out_csv_1.open("r", encoding="utf-8", newline="") as fh:
        summary_rows = list(csv.DictReader(fh))
    assert [r["name"] for r in summary_rows] == ["molA", "molB", "molC"]
    assert [r["pose_rank"] for r in summary_rows] == ["2", "1", "2"]

    # 2. top_k=2 retains both exact-boundary molA poses in SDF rank order (rank 2 then rank 3)
    res_top2 = pose_filter(
        combined_sdf,
        pb_valid=True,
        conf_cutoff=-1.5,
        vina_cutoff=-7.0,
        top_k=2,
    )
    if hasattr(res_top2, "columns"):
        assert list(zip(res_top2["name"], res_top2["pose_rank"], strict=True)) == [
            ("molA", 2),
            ("molA", 3),
            ("molB", 1),
            ("molC", 2),
        ]
    else:
        assert [(r["name"], r["pose_rank"]) for r in res_top2] == [
            ("molA", 2),
            ("molA", 3),
            ("molB", 1),
            ("molC", 2),
        ]

    # 3. pb_valid=False keeps ONLY explicitly False poses (excludes missing PB_VALID)
    res_false = pose_filter(combined_sdf, pb_valid=False)
    if hasattr(res_false, "columns"):
        assert list(zip(res_false["name"], res_false["pose_rank"], strict=True)) == [("molA", 1)]
    else:
        assert [(r["name"], r["pose_rank"]) for r in res_false] == [("molA", 1)]

    # 4. in_csv + out_csv lockstep filtering preserves ALL original input columns in exact order
    in_csv_path = tmp_path / "results.csv"
    in_csv_path.write_text(
        "Name,SMILES,Series,pose_rank,diffdock_confidence,vina_affinity,vina_inter,vina_intra,pb_valid,pb_failed,status\n"
        "molA,CCO,S1,1,1.2000,-9.500,-10.000,0.500,False,volume_overlap_with_protein,ok\n"
        "molA,CCO,S1,2,-0.5000,-7.000,-7.400,0.400,True,,ok\n"
        "molA,CCO,S1,3,-1.5000,-8.200,-8.500,0.300,True,,ok\n"
        "molA,CCO,S1,4,-2.1000,-6.000,-6.200,0.200,True,,ok\n"
        "molB,CC(=O)O,S2,1,0.3000,-7.500,-7.900,0.400,True,,ok\n"
        "molB,CC(=O)O,S2,2,0.9000,-8.500,,,,,ok\n"
        "molC,CCN,S3,2,0.1000,-7.100,-7.300,0.200,True,,ok\n"
        "badMol,XXX,S4,,,,,,,,error: ValueError: bad smiles\n"
        "zeroMol,CCC,S5,,,,,,,,ok (0/10 pb_valid)\n",
        encoding="utf-8",
    )
    out_csv_lockstep = tmp_path / "filtered_results.csv"
    df_lock = pose_filter(
        combined_sdf,
        pb_valid=True,
        conf_cutoff=-1.5,
        vina_cutoff=-7.0,
        top_k=1,
        in_csv=in_csv_path,
        out_csv=out_csv_lockstep,
    )
    expected_in_cols = [
        "Name",
        "SMILES",
        "Series",
        "pose_rank",
        "diffdock_confidence",
        "vina_affinity",
        "vina_inter",
        "vina_intra",
        "pb_valid",
        "pb_failed",
        "status",
    ]
    with out_csv_lockstep.open("r", encoding="utf-8", newline="") as fh:
        lock_reader = csv.DictReader(fh)
        assert list(lock_reader.fieldnames or ()) == expected_in_cols
        lock_rows = list(lock_reader)
    assert [(r["Name"], r["Series"], r["pose_rank"]) for r in lock_rows] == [
        ("molA", "S1", "2"),
        ("molB", "S2", "1"),
        ("molC", "S3", "2"),
    ]
    if hasattr(df_lock, "columns"):
        assert list(df_lock.columns) == expected_in_cols
        assert list(df_lock["Series"]) == ["S1", "S2", "S3"]

    # 5. Directory input (sorted deterministically, stem fallback on empty _Name, excludes out_sdf)
    sdf_dir = tmp_path / "per_mol_sdfs"
    sdf_dir.mkdir()
    w_b = Chem.SDWriter(str(sdf_dir / "b_mol.sdf"))
    w_b.write(m_b1)
    w_b.close()
    m_stem = _make_tagged_sdf_mol(
        "CCC",
        10.0,
        "",
        {"POSE_RANK": "1", "DIFFDOCK_CONFIDENCE": "0.2000", "PB_VALID": "True", "PB_FAILED": ""},
    )
    w_a = Chem.SDWriter(str(sdf_dir / "a_stem.sdf"))
    w_a.write(m_stem)
    w_a.close()
    dir_out = sdf_dir / "filtered.sdf"
    res_dir_1 = pose_filter(sdf_dir, out_sdf=dir_out, pb_valid=True)
    # Re-run with dir_out already present inside sdf_dir to confirm zero self-ingestion
    res_dir_2 = pose_filter(sdf_dir, out_sdf=dir_out, pb_valid=True)
    names_1 = list(res_dir_1["name"]) if hasattr(res_dir_1, "columns") else [r["name"] for r in res_dir_1]
    names_2 = list(res_dir_2["name"]) if hasattr(res_dir_2, "columns") else [r["name"] for r in res_dir_2]
    assert names_1 == ["a_stem", "molB"]
    assert names_2 == ["a_stem", "molB"]

    # 6. Zero surviving poses cleanly overwrites stale out_sdf to 0 bytes & writes header-only CSV
    stale_sdf = tmp_path / "stale.sdf"
    stale_sdf.write_bytes(combined_sdf.read_bytes())
    assert stale_sdf.stat().st_size > 0
    stale_csv = tmp_path / "stale_filtered.csv"
    res_zero = pose_filter(
        combined_sdf,
        out_sdf=stale_sdf,
        conf_cutoff=999.0,
        in_csv=in_csv_path,
        out_csv=stale_csv,
    )
    assert stale_sdf.is_file() and stale_sdf.stat().st_size == 0
    assert len(res_zero) == 0
    with stale_csv.open("r", encoding="utf-8", newline="") as fh:
        zero_reader = csv.DictReader(fh)
        assert list(zero_reader.fieldnames or ()) == expected_in_cols
        assert list(zero_reader) == []

    # 7. Validation errors
    with pytest.raises(FileNotFoundError):
        pose_filter(tmp_path / "does_not_exist.sdf")
    with pytest.raises(FileNotFoundError):
        pose_filter(combined_sdf, in_csv=tmp_path / "missing.csv")
    for bad_k in (0, -1, True):
        with pytest.raises(ValueError, match="top_k"):
            pose_filter(combined_sdf, top_k=bad_k)
    with pytest.raises(TypeError, match="pb_valid"):
        pose_filter(combined_sdf, pb_valid="true")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="conf_cutoff"):
        pose_filter(combined_sdf, conf_cutoff=float("nan"))
    bad_csv = tmp_path / "no_rank.csv"
    bad_csv.write_text("name,smiles\nmolA,CCO\n", encoding="utf-8")
    with pytest.raises(ValueError, match="pose_rank"):
        pose_filter(combined_sdf, in_csv=bad_csv)

    # 8. Standalone Python API works without GPU / MLX / model loading (verified in clean subprocess)
    cpu_probe = subprocess.run(
        [
            sys.executable,
            "-c",
            (
                "import sys\n"
                "from diffdock_mlx import DiffDock, pose_filter\n"
                f"res1 = pose_filter({str(combined_sdf)!r}, pb_valid=True, top_k=1)\n"
                f"res2 = DiffDock.pose_filter({str(combined_sdf)!r}, pb_valid=True, top_k=1)\n"
                "assert len(res1) == 3 and len(res2) == 3\n"
                "for mod in ('mlx', 'torch', 'posebusters', 'vina_metal', 'meeko'):\n"
                "    assert mod not in sys.modules, f'{mod} unexpectedly imported'\n"
            ),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert cpu_probe.returncode == 0, cpu_probe.stderr
    assert "torch" not in sys.modules


def test_pose_filter_cli_and_lazy_imports(tmp_path: Path) -> None:
    """Verify `diffdock-mlx pose_filter` CLI 1-line output, SDF/CSV files, and strict lazy imports."""
    # 1. Clean subprocess confirms `import diffdock_mlx` and `pose_filter --help` load zero heavy deps
    help_probe = subprocess.run(
        [
            sys.executable,
            "-c",
            (
                "import io, sys\n"
                "from contextlib import redirect_stdout\n"
                "import diffdock_mlx\n"
                "for mod in ('posebusters', 'pandas', 'vina_metal', 'meeko', 'torch', 'mlx', 'rdkit'):\n"
                "    assert mod not in sys.modules, f'{mod} imported eagerly on diffdock_mlx'\n"
                "import diffdock_mlx.cli as cli_mod\n"
                "buf = io.StringIO()\n"
                "try:\n"
                "    with redirect_stdout(buf):\n"
                "        cli_mod.main(['pose_filter', '--help'])\n"
                "except SystemExit as exc:\n"
                "    assert exc.code == 0, f'Unexpected exit code: {exc.code}'\n"
                "help_txt = buf.getvalue()\n"
                "for flag in ('--sdf', '--out_sdf', '--pb_valid', '--conf_cutoff', "
                "'--vina_cutoff', '--top_k', '--in_csv', '--out_csv'):\n"
                "    assert flag in help_txt, f'Missing {flag} in help output'\n"
                "for mod in ('posebusters', 'pandas', 'vina_metal', 'meeko', 'torch', 'mlx'):\n"
                "    assert mod not in sys.modules, f'{mod} imported eagerly on pose_filter --help'\n"
            ),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert help_probe.returncode == 0, help_probe.stderr

    # 2. Live CLI run via `diffdock_mlx.cli.main(['pose_filter', ...])` in subprocess
    in_sdf = tmp_path / "docked_poses.sdf"
    writer = Chem.SDWriter(str(in_sdf))
    for mol in (
        _make_tagged_sdf_mol(
            "CCO",
            0.0,
            "lig1_rank1",
            {
                "MOL_NAME": "lig1",
                "POSE_RANK": "1",
                "DIFFDOCK_CONFIDENCE": "-0.4000",
                "VINA_AFFINITY": "-8.100",
                "PB_VALID": "True",
                "PB_FAILED": "",
            },
        ),
        _make_tagged_sdf_mol(
            "CCO",
            1.0,
            "lig1_rank2",
            {
                "MOL_NAME": "lig1",
                "POSE_RANK": "2",
                "DIFFDOCK_CONFIDENCE": "-0.8000",
                "VINA_AFFINITY": "-7.200",
                "PB_VALID": "True",
                "PB_FAILED": "",
            },
        ),
        _make_tagged_sdf_mol(
            "CC(=O)O",
            2.0,
            "lig2_rank1",
            {
                "MOL_NAME": "lig2",
                "POSE_RANK": "1",
                "DIFFDOCK_CONFIDENCE": "0.1000",
                "VINA_AFFINITY": "-9.000",
                "PB_VALID": "False",
                "PB_FAILED": "internal_energy",
            },
        ),
        _make_tagged_sdf_mol(
            "CC(=O)O",
            3.0,
            "lig2_rank2",
            {
                "MOL_NAME": "lig2",
                "POSE_RANK": "2",
                "DIFFDOCK_CONFIDENCE": "-1.2000",
                "VINA_AFFINITY": "-7.500",
                "PB_VALID": "True",
                "PB_FAILED": "",
            },
        ),
    ):
        writer.write(mol)
    writer.close()

    in_csv = tmp_path / "results.csv"
    in_csv.write_text(
        "name,smiles,pose_rank,diffdock_confidence,vina_affinity,pb_valid,pb_failed,status\n"
        "lig1,CCO,1,-0.4000,-8.100,True,,ok\n"
        "lig1,CCO,2,-0.8000,-7.200,True,,ok\n"
        "lig2,CC(=O)O,1,0.1000,-9.000,False,internal_energy,ok\n"
        "lig2,CC(=O)O,2,-1.2000,-7.500,True,,ok\n",
        encoding="utf-8",
    )
    out_sdf = tmp_path / "filtered_poses.sdf"
    out_csv = tmp_path / "filtered_results.csv"

    cli_run = subprocess.run(
        [
            sys.executable,
            "-c",
            (
                "import sys\n"
                "from diffdock_mlx.cli import main\n"
                "rc = main([\n"
                "    'pose_filter',\n"
                f"    '--sdf', {str(in_sdf)!r},\n"
                f"    '--out_sdf', {str(out_sdf)!r},\n"
                "    '--pb_valid', 'true',\n"
                "    '--conf_cutoff', '-1.5',\n"
                "    '--vina_cutoff', '-7.0',\n"
                "    '--top_k', '1',\n"
                f"    '--in_csv', {str(in_csv)!r},\n"
                f"    '--out_csv', {str(out_csv)!r},\n"
                "])\n"
                "assert rc == 0\n"
                "for mod in ('posebusters', 'pandas', 'vina_metal', 'meeko', 'torch', 'mlx'):\n"
                "    assert mod not in sys.modules, f'{mod} imported by CLI pose_filter'\n"
            ),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert cli_run.returncode == 0, cli_run.stderr
    lines = [ln for ln in cli_run.stdout.splitlines() if ln.strip()]
    assert len(lines) == 1, f"Expected single 1-line summary, got: {cli_run.stdout!r}"
    assert lines[0] == f"Kept 2 / 4 poses across 2 molecules -> {out_sdf} ({out_csv})"

    out_mols = [
        m for m in Chem.SDMolSupplier(str(out_sdf), removeHs=False, sanitize=False) if m is not None
    ]
    assert [m.GetProp("_Name") for m in out_mols] == ["lig1_rank1", "lig2_rank2"]
    assert [m.GetProp("POSE_RANK") for m in out_mols] == ["1", "2"]
    with out_csv.open("r", encoding="utf-8", newline="") as fh:
        csv_rows = list(csv.DictReader(fh))
    assert [(r["name"], r["pose_rank"]) for r in csv_rows] == [("lig1", "1"), ("lig2", "2")]

    # 3. Single --out_sdf prints exact arrow format without parenthetical CSV
    out_sdf_only = tmp_path / "only.sdf"
    cli_only = subprocess.run(
        [
            sys.executable,
            "-c",
            (
                "from diffdock_mlx.cli import main\n"
                f"assert main(['pose_filter', '--sdf', {str(in_sdf)!r}, '--out_sdf', {str(out_sdf_only)!r}, '--pb_valid', 'true', '--top_k', '1']) == 0\n"
            ),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert cli_only.returncode == 0, cli_only.stderr
    assert cli_only.stdout.strip() == f"Kept 2 / 4 poses across 2 molecules -> {out_sdf_only}"
    assert "torch" not in sys.modules


def test_merge_inference_config_and_diffdock_init_override_semantics(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify merge_inference_config, DiffDock.__init__ override semantics, and step clamping."""
    import diffdock_mlx.nn.weights as weights_mod
    from diffdock_mlx import DiffDock
    from diffdock_mlx.config import POCKET_DEFAULT_INFERENCE_ARGS

    load_calls: list[tuple[InferenceConfig, bool]] = []

    def _stub_load_models(
        cfg: InferenceConfig,
        *,
        load_confidence: bool = True,
    ) -> tuple[object, ModelConfig, object | None, ModelConfig | None]:
        load_calls.append((cfg, load_confidence))
        score_cfg = ModelConfig()
        conf_cfg = ModelConfig() if load_confidence else None
        return object(), score_cfg, (object() if load_confidence else None), conf_cfg

    monkeypatch.setattr(weights_mod, "load_score_and_confidence_models", _stub_load_models)

    # 1. Zero-arg DiffDock() preserves exact defaults (seed=42, blind, 10 poses, 20/19 steps)
    dd_default = DiffDock()
    assert dd_default.type == "blind"
    assert dd_default.cfg.type == "blind"
    assert dd_default.cfg.seed == 42
    assert dd_default.cfg.poses == 10
    assert dd_default.cfg.batch_size == 10
    assert dd_default.cfg.inference_steps == 20
    assert dd_default.cfg.actual_steps == 19
    assert dd_default.cfg.effective_steps == 19
    assert dd_default.cfg.vina_score is True
    assert dd_default.cfg.posebusters is True
    assert dd_default.cfg.pb_mode == "dock"
    assert dd_default.cfg.pb_filter == "rank"
    assert dd_default.skip_confidence is False
    assert load_calls[-1][1] is True

    # Explicit seed=None with cfg=None stays None (not overwritten with 42)
    dd_unseeded = DiffDock(seed=None)
    assert dd_unseeded.cfg.seed is None

    # Blind & pocket step resolution when cfg=None and actual_steps is omitted
    assert DiffDock(inference_steps=10).cfg.actual_steps == 10
    assert DiffDock(inference_steps=30).cfg.actual_steps == 19
    assert DiffDock(type="pocket", inference_steps=10).cfg.actual_steps == 10
    assert DiffDock(type="pocket", inference_steps=30).cfg.actual_steps == 30

    # Signature uses None defaults for optional overrides (matching dock_complex/dock_batch/dock)
    # and _UNSET only for seed (distinguishing omitted seed from explicit seed=None)
    init_params = inspect.signature(DiffDock.__init__).parameters
    for kw in (
        "type",
        "poses",
        "batch_size",
        "vina_score",
        "posebusters",
        "pb_mode",
        "pb_filter",
        "ode",
        "skip_confidence",
    ):
        assert init_params[kw].default is None
    assert init_params["seed"].default is cli_mod._UNSET

    # 2. Bug 1: DiffDock(cfg=custom_cfg, ...) honors all 16 literal-default overrides + seed=None
    custom_cfg = load_inference_config(
        cli_overrides={
            "type": "pocket",
            "ref_ligand": "site_a.sdf",
            "pocket_buffer": 15.0,
            "include_hetatm": True,
            "poses": 4,
            "batch_size": 2,
            "sdf_mode": "multiple",
            "vina_score": False,
            "vina_sf": "vinardo",
            "posebusters": False,
            "pb_mode": "dock_fast",
            "pb_filter": "drop",
            "seed": 99,
            "inference_steps": 12,
            "actual_steps": 12,
            "ode": True,
            "skip_confidence": True,
        }
    )

    # Omitting kwargs preserves every custom field on custom_cfg (including skip_confidence=True)
    dd_keep = DiffDock(cfg=custom_cfg)
    assert dd_keep.cfg.type == "pocket"
    assert dd_keep.cfg.ref_ligand == "site_a.sdf"
    assert dd_keep.cfg.pocket_buffer == 15.0
    assert dd_keep.cfg.include_hetatm is True
    assert dd_keep.cfg.poses == 4
    assert dd_keep.cfg.batch_size == 2
    assert dd_keep.cfg.sdf_mode == "multiple"
    assert dd_keep.cfg.vina_score is False
    assert dd_keep.cfg.vina_sf == "vinardo"
    assert dd_keep.cfg.posebusters is False
    assert dd_keep.cfg.pb_mode == "dock_fast"
    assert dd_keep.cfg.pb_filter == "drop"
    assert dd_keep.cfg.seed == 99
    assert dd_keep.cfg.inference_steps == 12
    assert dd_keep.cfg.actual_steps == 12
    assert dd_keep.cfg.ode is True
    assert dd_keep.cfg.skip_confidence is True
    assert dd_keep.skip_confidence is True
    assert load_calls[-1][1] is False

    # Passing all default literals explicitly overrides custom_cfg cleanly
    dd_override_defaults = DiffDock(
        cfg=custom_cfg,
        type="blind",
        pocket_buffer=10.0,
        include_hetatm=False,
        poses=10,
        batch_size=10,
        sdf_mode="single",
        vina_score=True,
        vina_sf="vina",
        rank_by="confidence",
        posebusters=True,
        pb_mode="dock",
        pb_filter="rank",
        seed=42,
        inference_steps=20,
        ode=False,
        skip_confidence=False,
    )
    assert dd_override_defaults.type == "blind"
    assert dd_override_defaults.cfg.type == "blind"
    assert dd_override_defaults.cfg.pocket_buffer == 10.0
    assert dd_override_defaults.cfg.include_hetatm is False
    assert dd_override_defaults.cfg.poses == 10
    assert dd_override_defaults.cfg.batch_size == 10
    assert dd_override_defaults.cfg.sdf_mode == "single"
    assert dd_override_defaults.cfg.vina_score is True
    assert dd_override_defaults.cfg.vina_sf == "vina"
    assert dd_override_defaults.cfg.rank_by == "confidence"
    assert dd_override_defaults.cfg.posebusters is True
    assert dd_override_defaults.cfg.pb_mode == "dock"
    assert dd_override_defaults.cfg.pb_filter == "rank"
    assert dd_override_defaults.cfg.seed == 42
    assert dd_override_defaults.cfg.inference_steps == 20
    assert dd_override_defaults.cfg.ode is False
    assert dd_override_defaults.cfg.skip_confidence is False
    assert dd_override_defaults.skip_confidence is False
    assert load_calls[-1][1] is True

    # Explicitly overriding rank_by="confidence" onto a rank_by="vina" cfg + explicit seed=None
    vina_ranked_cfg = load_inference_config(cli_overrides={"rank_by": "vina", "seed": 77})
    dd_reset_rank_and_seed = DiffDock(cfg=vina_ranked_cfg, rank_by="confidence", seed=None)
    assert dd_reset_rank_and_seed.cfg.rank_by == "confidence"
    assert dd_reset_rank_and_seed.cfg.seed is None

    # 3. Bug 2: rank_by="vina" auto-enables vina_score=True unless vina_score=False is explicit
    no_vina_cfg = load_inference_config(cli_overrides={"vina_score": False})
    dd_vina_auto = DiffDock(cfg=no_vina_cfg, rank_by="vina")
    assert dd_vina_auto.cfg.rank_by == "vina"
    assert dd_vina_auto.cfg.vina_score is True
    with pytest.raises(ValueError, match="rank_by='vina' requires vina_score=True"):
        DiffDock(cfg=no_vina_cfg, rank_by="vina", vina_score=False)
    with pytest.raises(ValueError, match="rank_by='vina' requires vina_score=True"):
        DiffDock(cfg=load_inference_config(), rank_by="vina", vina_score=False)

    # 4. Bug 3: lowering inference_steps clamps actual_steps unless actual_steps is explicit
    dd_clamped = DiffDock(cfg=load_inference_config(), inference_steps=10)
    assert dd_clamped.cfg.inference_steps == 10
    assert dd_clamped.cfg.actual_steps == 10
    assert dd_clamped.cfg.effective_steps == 10
    with pytest.raises(ValueError, match="actual_steps"):
        DiffDock(cfg=load_inference_config(), inference_steps=10, actual_steps=15)

    # 5. Bug 4: blind <-> pocket switches handle defaults and step scaling/clamping symmetrically
    dd_pocket_clamped = DiffDock(cfg=load_inference_config(), type="pocket", inference_steps=10)
    assert dd_pocket_clamped.type == "pocket"
    assert dd_pocket_clamped.cfg.inference_steps == 10
    assert dd_pocket_clamped.cfg.actual_steps == 10
    assert dd_pocket_clamped.cfg.effective_steps == 10
    for key, val in POCKET_DEFAULT_INFERENCE_ARGS.items():
        if key not in ("inference_steps", "actual_steps"):
            assert getattr(dd_pocket_clamped.cfg, key) == val
    with pytest.raises(ValueError, match="actual_steps"):
        DiffDock(cfg=load_inference_config(), type="pocket", inference_steps=10, actual_steps=15)

    # blind -> pocket with inference_steps > 20 matches load_inference_config (actual_steps=30)
    dd_pocket_30 = DiffDock(cfg=load_inference_config(), type="pocket", inference_steps=30)
    assert dd_pocket_30.cfg.inference_steps == 30
    assert dd_pocket_30.cfg.actual_steps == 30
    blind_30_cfg = load_inference_config(cli_overrides={"inference_steps": 30})
    assert blind_30_cfg.actual_steps == 19
    pocket_from_blind_30 = merge_inference_config(blind_30_cfg, {"type": "pocket"})
    assert pocket_from_blind_30.inference_steps == 30
    assert pocket_from_blind_30.actual_steps == 30

    # Custom non-default blind parameter survives blind -> pocket switch
    custom_temp_blind = load_inference_config(cli_overrides={"temp_sampling_tr": 1.5})
    merged_pocket = merge_inference_config(custom_temp_blind, {"type": "pocket"})
    assert merged_pocket.temp_sampling_tr == 1.5
    assert merged_pocket.temp_sampling_rot == POCKET_DEFAULT_INFERENCE_ARGS["temp_sampling_rot"]
    assert merged_pocket.actual_steps == 20

    # pocket -> blind restores untouched pocket defaults, preserves custom param, and clamps steps
    bundled_blind = load_bundled_default_inference_args()
    pocket_custom = load_inference_config(
        cli_overrides={"type": "pocket", "temp_sampling_tr": 1.35}
    )
    dd_to_blind = DiffDock(cfg=pocket_custom, type="blind")
    assert dd_to_blind.type == "blind"
    assert dd_to_blind.cfg.temp_sampling_tr == 1.35  # custom pocket param preserved
    assert dd_to_blind.cfg.actual_steps == bundled_blind["actual_steps"] == 19
    assert np.isclose(
        dd_to_blind.cfg.initial_noise_std_proportion,
        bundled_blind["initial_noise_std_proportion"],
    )
    assert np.isclose(dd_to_blind.cfg.temp_sampling_rot, bundled_blind["temp_sampling_rot"])
    assert np.isclose(dd_to_blind.cfg.temp_psi_tr, bundled_blind["temp_psi_tr"])

    dd_to_blind_clamped = DiffDock(
        cfg=load_inference_config(cli_overrides={"type": "pocket"}),
        type="blind",
        inference_steps=10,
    )
    assert dd_to_blind_clamped.cfg.type == "blind"
    assert dd_to_blind_clamped.cfg.inference_steps == 10
    assert dd_to_blind_clamped.cfg.actual_steps == 10
    assert np.isclose(
        dd_to_blind_clamped.cfg.initial_noise_std_proportion,
        bundled_blind["initial_noise_std_proportion"],
    )

    # 6. Pocket site mutual exclusion via merge_inference_config & _apply_runtime_overrides
    cfg_center = load_inference_config(cli_overrides={"type": "pocket", "pocket_center": "1,2,3"})
    dd_ref_override = DiffDock(cfg=cfg_center, ref_ligand="new_ref.sdf")
    assert dd_ref_override.cfg.ref_ligand == "new_ref.sdf"
    assert dd_ref_override.cfg.pocket_center is None

    dd_center_override = DiffDock(cfg=dd_ref_override.cfg, pocket_center=(4.0, 5.0, 6.0))
    assert dd_center_override.cfg.pocket_center == (4.0, 5.0, 6.0)
    assert dd_center_override.cfg.ref_ligand is None

    rt_vina = cli_mod._apply_runtime_overrides(no_vina_cfg, out_dir="out", rank_by="vina")
    assert rt_vina.rank_by == "vina" and rt_vina.vina_score is True
    rt_ref = cli_mod._apply_runtime_overrides(cfg_center, out_dir="out", ref_ligand="rt.sdf")
    assert rt_ref.ref_ligand == "rt.sdf" and rt_ref.pocket_center is None

    # 7. load_inference_config clamps omitted actual_steps across CLI & YAML (preserving errors)
    assert load_inference_config(cli_overrides={"inference_steps": 10}).actual_steps == 10
    assert (
        load_inference_config(cli_overrides={"type": "pocket", "inference_steps": 10}).actual_steps
        == 10
    )
    assert merge_inference_config(None, {"inference_steps": 10}).actual_steps == 10
    with pytest.raises(ValueError, match="actual_steps"):
        merge_inference_config(None, {"inference_steps": 10, "actual_steps": 15})

    yaml_inf10 = tmp_path / "inf10.yaml"
    yaml_inf10.write_text("inference_steps: 10\n", encoding="utf-8")
    cfg_yaml_inf10 = load_inference_config(config_path=yaml_inf10)
    assert cfg_yaml_inf10.inference_steps == 10 and cfg_yaml_inf10.actual_steps == 10

    yaml_act15 = tmp_path / "act15.yaml"
    yaml_act15.write_text("actual_steps: 15\n", encoding="utf-8")
    cfg_yaml_act15_cli10 = load_inference_config(
        config_path=yaml_act15, cli_overrides={"inference_steps": 10}
    )
    assert cfg_yaml_act15_cli10.inference_steps == 10 and cfg_yaml_act15_cli10.actual_steps == 10

    yaml_invalid_steps = tmp_path / "invalid_steps.yaml"
    yaml_invalid_steps.write_text("inference_steps: 10\nactual_steps: 15\n", encoding="utf-8")
    with pytest.raises(ValueError, match="actual_steps"):
        load_inference_config(config_path=yaml_invalid_steps)
    assert "torch" not in sys.modules


def test_lazy_subpackage_imports_avoid_eager_mlx_and_heavy_deps(tmp_path: Path) -> None:
    """Subpackage imports stay lazy across nn/, featurization/, and diffusion/."""
    import diffdock_mlx.featurization as feat_pkg
    import diffdock_mlx.nn as nn_pkg

    cache_dir = tmp_path / "lazy_tables"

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

    # 1. diffdock_mlx.nn.weights must not load mlx, e3nn_mlx, rdkit, Bio, scipy, torch, or models
    _run_py(
        "import sys; "
        "import diffdock_mlx.nn.weights; "
        "prefixes = ('mlx', 'e3nn_mlx', 'rdkit', 'Bio', 'scipy', 'torch'); "
        "bad = [m for m in sys.modules if any(m == p or m.startswith(p + '.') for p in prefixes)]; "
        "bad_sub = [m for m in ('diffdock_mlx.nn.score_model', 'diffdock_mlx.nn.pocket_score_model', "
        "'diffdock_mlx.nn.confidence_model', 'diffdock_mlx.nn.equivariant') if m in sys.modules]; "
        "assert not bad and not bad_sub, f'Unexpected eager imports: {bad + bad_sub}'"
    )

    # 2. diffdock_mlx.featurization.ligand must not load mlx, Bio, torch, graph, or protein
    _run_py(
        "import sys; "
        "import diffdock_mlx.featurization.ligand; "
        "from diffdock_mlx.featurization.ligand import read_molecule; "
        "assert callable(read_molecule); "
        "prefixes = ('mlx', 'Bio', 'torch'); "
        "bad = [m for m in sys.modules if any(m == p or m.startswith(p + '.') for p in prefixes)]; "
        "bad_sub = [m for m in ('diffdock_mlx.featurization.graph', "
        "'diffdock_mlx.featurization.protein') if m in sys.modules]; "
        "assert not bad and not bad_sub, f'Unexpected eager imports: {bad + bad_sub}'"
    )

    # 3. Pure-CPU graph helpers (as_mlx=False) must not load mlx or torch
    _run_py(
        "import sys, numpy as np; "
        "from diffdock_mlx.featurization.graph import knn_graph, pad_edges_to_bucket; "
        "ei = knn_graph(np.array([[0., 0., 0.], [1., 0., 0.], [2., 0., 0.]], dtype=np.float32), k=1); "
        "pe = pad_edges_to_bucket(ei[0], ei[1], 3, 3, as_mlx=False); "
        "assert pe.bucket_size == 64 and isinstance(pe.edge_src, np.ndarray); "
        "prefixes = ('mlx', 'torch'); "
        "bad = [m for m in sys.modules if any(m == p or m.startswith(p + '.') for p in prefixes)]; "
        "assert not bad, f'Unexpected eager imports: {bad}'"
    )

    # Populate lightweight table cache once, then verify pure-NumPy diffusion imports load zero mlx
    so3_mx = so3.score_norm(mx.array([0.1, 0.5], dtype=mx.float32), cache_dir=cache_dir)
    tor_mx = torus.score_norm(mx.array([0.1, 0.5], dtype=mx.float32), cache_dir=cache_dir)
    assert isinstance(so3_mx, mx.array) and so3_mx.dtype == mx.float32 and so3_mx.shape == (2,)
    assert isinstance(tor_mx, mx.array) and tor_mx.dtype == mx.float32 and tor_mx.shape == (2,)
    assert bool(mx.all(mx.isfinite(so3_mx))) and bool(mx.all(mx.isfinite(tor_mx)))

    so3_np = so3.score_norm(np.array([0.1, 0.5], dtype=np.float64), cache_dir=cache_dir)
    tor_np = torus.score_norm(np.array([0.1, 0.5], dtype=np.float64), cache_dir=cache_dir)
    assert isinstance(so3_np, np.ndarray) and np.allclose(np.asarray(so3_mx), so3_np, rtol=1e-6)
    assert isinstance(tor_np, np.ndarray) and np.allclose(
        np.asarray(tor_mx), tor_np.astype(np.float32), rtol=1e-6
    )

    # 4. diffusion.so3 / diffusion.torus / diffusion.schedules load zero mlx/torch in fresh process
    _run_py(
        "import sys, numpy as np; "
        "import diffdock_mlx.diffusion.so3 as so3_mod; "
        "import diffdock_mlx.diffusion.torus as tor_mod; "
        "import diffdock_mlx.diffusion.schedules; "
        f"s_out = so3_mod.score_norm(np.array([0.1, 0.5]), cache_dir={str(cache_dir)!r}); "
        f"t_out = tor_mod.score_norm(np.array([0.1, 0.5]), cache_dir={str(cache_dir)!r}); "
        "assert isinstance(s_out, np.ndarray) and isinstance(t_out, np.ndarray); "
        "prefixes = ('mlx', 'torch'); "
        "bad = [m for m in sys.modules if any(m == p or m.startswith(p + '.') for p in prefixes)]; "
        "assert not bad, f'Unexpected eager imports: {bad}'"
    )

    # 5. PEP 562 __getattr__ and __dir__ resolve all public exports cleanly in fresh subprocess
    _run_py(
        "import diffdock_mlx.nn as nn_pkg; "
        "import diffdock_mlx.featurization as feat_pkg; "
        "from diffdock_mlx.nn import DiffDockScoreModel; "
        "from diffdock_mlx.featurization import parse_receptor_pdb; "
        "assert DiffDockScoreModel is not None and callable(parse_receptor_pdb); "
        "assert set(nn_pkg.__all__).issubset(set(dir(nn_pkg))); "
        "assert set(feat_pkg.__all__).issubset(set(dir(feat_pkg)))"
    )

    # Verify every single __all__ symbol resolves cleanly and unknown names raise AttributeError
    for pkg in (nn_pkg, feat_pkg):
        assert set(pkg.__all__).issubset(set(dir(pkg)))
        for sym in pkg.__all__:
            assert getattr(pkg, sym) is not None
        with pytest.raises(AttributeError):
            _ = pkg.__nonexistent_lazy_symbol__


def test_ensure_models_avoids_score_reload(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """_ensure_models loads only missing models and never reloads pre-loaded score weights."""
    from diffdock_mlx.nn import weights as weights_mod
    from diffdock_mlx.nn.confidence_model import DiffDockConfidenceModel

    both_calls: list[tuple[InferenceConfig, bool]] = []
    resolve_calls: list[tuple[InferenceConfig, bool]] = []
    single_calls: list[tuple[Path, object]] = []

    pre_score = object()
    pre_score_cfg = ModelConfig(raw={"role": "pre_score"})
    pre_conf = object()
    pre_conf_cfg = ModelConfig(raw={"role": "pre_conf"})
    loaded_score = object()
    loaded_score_cfg = ModelConfig(raw={"role": "loaded_score"})
    loaded_conf = object()
    loaded_conf_cfg = ModelConfig(raw={"role": "loaded_conf"})

    conf_dir_state: list[Path | None] = [tmp_path / "confidence_model"]

    def _stub_load_both(
        cfg: InferenceConfig, *, load_confidence: bool = True
    ) -> tuple[object, ModelConfig, object | None, ModelConfig | None]:
        both_calls.append((cfg, load_confidence))
        if load_confidence:
            return loaded_score, loaded_score_cfg, loaded_conf, loaded_conf_cfg
        return loaded_score, loaded_score_cfg, None, None

    def _stub_resolve_dirs(
        cfg: InferenceConfig, *, require_confidence: bool = True
    ) -> tuple[Path, Path | None]:
        resolve_calls.append((cfg, require_confidence))
        return tmp_path / "score_model", (conf_dir_state[0] if require_confidence else None)

    def _stub_load_single(model_dir: Path, model_cls: object) -> tuple[object, ModelConfig]:
        single_calls.append((model_dir, model_cls))
        return loaded_conf, loaded_conf_cfg

    monkeypatch.setattr(weights_mod, "load_score_and_confidence_models", _stub_load_both)
    monkeypatch.setattr(weights_mod, "resolve_model_dirs", _stub_resolve_dirs)
    monkeypatch.setattr(weights_mod, "load_single_model", _stub_load_single)

    cfg = InferenceConfig()
    cfg_skip = InferenceConfig(skip_confidence=True)

    # 1. Pre-loaded score + missing confidence -> load confidence ONLY (0 load_both calls)
    out = cli_mod._ensure_models(
        cfg,
        score_model=pre_score,
        score_cfg=pre_score_cfg,
        conf_model=None,
        conf_cfg=None,
        skip_confidence=False,
    )
    assert out == (pre_score, pre_score_cfg, loaded_conf, loaded_conf_cfg)
    assert both_calls == []
    assert resolve_calls == [(cfg, True)]
    assert single_calls == [(tmp_path / "confidence_model", DiffDockConfidenceModel)]

    # 1b. Pre-loaded score + pre-loaded conf_model (only conf_cfg missing) -> preserves conf_model
    both_calls.clear()
    resolve_calls.clear()
    single_calls.clear()
    out_half = cli_mod._ensure_models(
        cfg,
        score_model=pre_score,
        score_cfg=pre_score_cfg,
        conf_model=pre_conf,
        conf_cfg=None,
        skip_confidence=False,
    )
    assert out_half == (pre_score, pre_score_cfg, pre_conf, loaded_conf_cfg)
    assert both_calls == []
    assert resolve_calls == [(cfg, True)]
    assert single_calls == [(tmp_path / "confidence_model", DiffDockConfidenceModel)]

    # 2. Score-only pocket bundle (conf_dir=None) -> returns (score, score_cfg, None, None) cleanly
    both_calls.clear()
    resolve_calls.clear()
    single_calls.clear()
    conf_dir_state[0] = None
    out_pocket = cli_mod._ensure_models(
        cfg,
        score_model=pre_score,
        score_cfg=pre_score_cfg,
        conf_model=None,
        conf_cfg=None,
        skip_confidence=False,
    )
    assert out_pocket == (pre_score, pre_score_cfg, None, None)
    assert both_calls == []
    assert resolve_calls == [(cfg, True)]
    assert single_calls == []

    # 3. Both supplied, or skip_confidence=True / cfg.skip_confidence=True -> 0 loading calls
    both_calls.clear()
    resolve_calls.clear()
    single_calls.clear()
    assert cli_mod._ensure_models(
        cfg,
        score_model=pre_score,
        score_cfg=pre_score_cfg,
        conf_model=pre_conf,
        conf_cfg=pre_conf_cfg,
        skip_confidence=False,
    ) == (pre_score, pre_score_cfg, pre_conf, pre_conf_cfg)
    assert cli_mod._ensure_models(
        cfg,
        score_model=pre_score,
        score_cfg=pre_score_cfg,
        skip_confidence=True,
    ) == (pre_score, pre_score_cfg, None, None)
    assert cli_mod._ensure_models(
        cfg_skip,
        score_model=pre_score,
        score_cfg=pre_score_cfg,
    ) == (pre_score, pre_score_cfg, None, None)
    assert both_calls == [] and resolve_calls == [] and single_calls == []

    # 4. Missing score_model -> delegates to load_score_and_confidence_models
    out_all = cli_mod._ensure_models(cfg)
    assert out_all == (loaded_score, loaded_score_cfg, loaded_conf, loaded_conf_cfg)
    assert both_calls == [(cfg, True)]
    assert resolve_calls == [] and single_calls == []

    # 4b. Missing score_model with pre-loaded confidence -> load_confidence=False, keeps conf
    both_calls.clear()
    out_score_only = cli_mod._ensure_models(
        cfg,
        score_model=None,
        score_cfg=None,
        conf_model=pre_conf,
        conf_cfg=pre_conf_cfg,
    )
    assert out_score_only == (loaded_score, loaded_score_cfg, pre_conf, pre_conf_cfg)
    assert both_calls == [(cfg, False)]
    assert resolve_calls == [] and single_calls == []


def test_so3_exp_score_norm_fast_cache_isolation_and_parity(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """so3.score_norm uses 16KB/8KB .npy fast cache without pinning 64-96MB full tables."""
    variants = (
        ("diffdock_l", "so3_exp_score_norm_v1.npy", "so3_tables_v1.npz", so3.N_EPS, 20_000),
        (
            "pocket",
            "pocket_so3_exp_score_norm_v1.npy",
            "pocket_so3_tables_v1.npz",
            so3.POCKET_N_EPS,
            12_000,
        ),
    )
    probe_eps = np.array([0.05, 0.25, 0.5, 1.5], dtype=np.float64)
    tracked_table_keys: list[Path] = []
    tracked_sn_keys: list[Path] = []

    try:
        for table_name, sn_filename, npz_filename, expected_n_eps, max_bytes in variants:
            # 1. Cold start: writes both .npz and lightweight .npy, but does NOT pin full table
            cold_dir = tmp_path / f"cold_{table_name}"
            sn_path = cold_dir / sn_filename
            npz_path = cold_dir / npz_filename
            tracked_sn_keys.append(sn_path)
            tracked_table_keys.append(npz_path)

            val_cold = so3.score_norm(0.5, cache_dir=cold_dir, table=table_name)
            vec_cold = so3.score_norm(probe_eps, cache_dir=cold_dir, table=table_name)
            vec_mx = so3.score_norm(
                mx.array(probe_eps, dtype=mx.float32), cache_dir=cold_dir, table=table_name
            )
            assert isinstance(val_cold, np.ndarray) and val_cold.dtype == np.float32
            assert isinstance(vec_mx, mx.array) and vec_mx.dtype == mx.float32
            assert np.array_equal(np.asarray(vec_mx), vec_cold)
            assert sn_path.is_file() and sn_path.stat().st_size < max_bytes
            assert npz_path.is_file()
            assert npz_path not in so3._CACHED_TABLES
            assert sn_path in so3._CACHED_EXP_SCORE_NORMS

            cached_sn = so3._CACHED_EXP_SCORE_NORMS[sn_path]
            assert cached_sn.shape == (expected_n_eps,)
            assert cached_sn.dtype == np.float64

            # Bit-for-bit parity against full get_so3_tables (loaded from disk without recomputing)
            def _fail_compute(*_args: object, **_kwargs: object) -> so3.SO3Tables:
                raise AssertionError("_compute_so3_tables must not be called on cache hit")

            with monkeypatch.context() as mp:
                mp.setattr(so3, "_compute_so3_tables", _fail_compute)
                full_tables = get_so3_tables(cache_dir=cold_dir, table=table_name)
                assert np.array_equal(cached_sn, full_tables.exp_score_norms, equal_nan=True)
                disk_sn = np.load(sn_path, allow_pickle=False)
                assert np.array_equal(disk_sn, full_tables.exp_score_norms, equal_nan=True)
                if table_name == "pocket":
                    assert np.array_equal(cached_sn, full_tables.exp_score_norms)

                # 2. Delete .npz and clear memory caches: score_norm hits .npy directly
                npz_path.unlink()
                so3._CACHED_TABLES.pop(npz_path, None)
                so3._CACHED_EXP_SCORE_NORMS.pop(sn_path, None)

                val_npy_only = so3.score_norm(0.5, cache_dir=cold_dir, table=table_name)
                vec_npy_only = so3.score_norm(probe_eps, cache_dir=cold_dir, table=table_name)
                assert np.array_equal(val_npy_only, val_cold)
                assert np.array_equal(vec_npy_only, vec_cold)
                assert not npz_path.exists()
                assert npz_path not in so3._CACHED_TABLES
                assert sn_path in so3._CACHED_EXP_SCORE_NORMS

                # 3. Existing .npz without .npy reads ONLY exp_score_norms (never cdf_vals/score_norms)
                npz_only_dir = tmp_path / f"npz_only_{table_name}"
                npz_only_dir.mkdir()
                only_npz_path = npz_only_dir / npz_filename
                only_sn_path = npz_only_dir / sn_filename
                tracked_table_keys.append(only_npz_path)
                tracked_sn_keys.append(only_sn_path)
                np.savez(only_npz_path, exp_score_norms=full_tables.exp_score_norms)

                val_from_npz = so3.score_norm(0.5, cache_dir=npz_only_dir, table=table_name)
                assert np.array_equal(val_from_npz, val_cold)
                assert only_sn_path.is_file() and only_sn_path.stat().st_size < max_bytes
                assert only_npz_path not in so3._CACHED_TABLES
                assert only_sn_path in so3._CACHED_EXP_SCORE_NORMS
                assert np.array_equal(
                    so3._CACHED_EXP_SCORE_NORMS[only_sn_path],
                    full_tables.exp_score_norms,
                    equal_nan=True,
                )

                # 4. Wrong-shape or corrupt .npy falls back cleanly to .npz and repairs .npy
                so3._CACHED_EXP_SCORE_NORMS.pop(only_sn_path, None)
                np.save(only_sn_path, np.ones((2, expected_n_eps), dtype=np.float64))
                val_repaired = so3.score_norm(0.5, cache_dir=npz_only_dir, table=table_name)
                assert np.array_equal(val_repaired, val_cold)
                assert np.array_equal(
                    np.load(only_sn_path, allow_pickle=False),
                    full_tables.exp_score_norms,
                    equal_nan=True,
                )

                so3._CACHED_EXP_SCORE_NORMS.pop(only_sn_path, None)
                only_sn_path.write_bytes(b"corrupt-npy-bytes")
                val_repaired_corrupt = so3.score_norm(0.5, cache_dir=npz_only_dir, table=table_name)
                assert np.array_equal(val_repaired_corrupt, val_cold)
                assert np.array_equal(
                    np.load(only_sn_path, allow_pickle=False),
                    full_tables.exp_score_norms,
                    equal_nan=True,
                )

                # 5. In-memory _CACHED_TABLES hit avoids extra disk I/O
                mem_dir = tmp_path / f"mem_{table_name}"
                mem_npz = mem_dir / npz_filename
                mem_sn = mem_dir / sn_filename
                tracked_table_keys.append(mem_npz)
                tracked_sn_keys.append(mem_sn)
                so3._CACHED_TABLES[mem_npz] = full_tables

                val_mem = so3.score_norm(0.5, cache_dir=mem_dir, table=table_name)
                assert np.array_equal(val_mem, val_cold)
                assert not mem_sn.exists()
                assert mem_sn in so3._CACHED_EXP_SCORE_NORMS
    finally:
        for key in tracked_table_keys:
            so3._CACHED_TABLES.pop(key, None)
        for key in tracked_sn_keys:
            so3._CACHED_EXP_SCORE_NORMS.pop(key, None)


def test_inference_config_post_init_validation_and_sampler_guard() -> None:
    """InferenceConfig.__post_init__ validates steps/bools/ref_ligand and sample_poses guards steps."""
    from types import SimpleNamespace

    from diffdock_mlx.diffusion.sampler import sample_poses

    # 1. Step bounds & integer bool-guards on direct InferenceConfig(...)
    with pytest.raises(ValueError, match="inference_steps must be positive"):
        InferenceConfig(inference_steps=0)
    with pytest.raises(ValueError, match="inference_steps must be positive"):
        InferenceConfig(inference_steps=-2)
    with pytest.raises(ValueError, match=r"actual_steps \(25\) must be in \[1, inference_steps=10\]"):
        InferenceConfig(inference_steps=10, actual_steps=25)
    with pytest.raises(ValueError, match=r"actual_steps \(0\) must be in \[1, inference_steps=10\]"):
        InferenceConfig(inference_steps=10, actual_steps=0)
    with pytest.raises(TypeError, match="inference_steps must be an integer"):
        InferenceConfig(inference_steps=True)
    with pytest.raises(TypeError, match="poses must be an integer"):
        InferenceConfig(poses=False)
    cfg_none_actual = InferenceConfig(inference_steps=10, actual_steps=None)
    assert cfg_none_actual.actual_steps is None and cfg_none_actual.effective_steps == 10

    # 2. Uniform bool parsing across all bool fields before rank_by="vina" cross-check
    cfg_bools = InferenceConfig(
        vina_score="false",
        ode="true",
        no_final_step_noise="0",
        posebusters="no",
    )
    assert cfg_bools.vina_score is False
    assert cfg_bools.ode is True
    assert cfg_bools.no_final_step_noise is False
    assert cfg_bools.posebusters is False
    with pytest.raises(ValueError, match="rank_by='vina' requires vina_score=True"):
        InferenceConfig(vina_score="false", rank_by="vina")
    with pytest.raises(ValueError, match="Invalid boolean value"):
        InferenceConfig(ode="maybe")

    # 3. ref_ligand whitespace/empty normalization
    assert InferenceConfig(type="pocket", ref_ligand="   ").ref_ligand is None
    assert InferenceConfig(type="pocket", ref_ligand="").ref_ligand is None
    assert InferenceConfig(type="pocket", ref_ligand="  /tmp/ref.sdf  ").ref_ligand == "/tmp/ref.sdf"
    assert InferenceConfig(type="pocket", ref_ligand=Path("/tmp/ref.sdf")).ref_ligand == "/tmp/ref.sdf"

    # 4. sample_poses fast-fail guard on mutated or duck-typed cfg with invalid actual_steps
    dummy_ligand = SimpleNamespace(num_rot_bonds=0)
    dummy_receptor = SimpleNamespace(is_pocket_cropped=False)
    init_poses = [np.zeros((2, 3), dtype=np.float32)]

    mutated_cfg = InferenceConfig(inference_steps=4, actual_steps=4, no_model=True)
    mutated_cfg.actual_steps = 6
    with pytest.raises(ValueError, match=r"actual_steps \(6\) must be in \[1, len\(t_schedule\)=4\]"):
        sample_poses(
            score_model=None,
            score_cfg=_default_v11_score_cfg(),
            ligand=dummy_ligand,
            receptor=dummy_receptor,
            rec_graph=None,
            cfg=mutated_cfg,
            initial_poses=init_poses,
        )

    for bad_steps in (0, 9):
        duck_cfg = SimpleNamespace(
            type="blind",
            seed=0,
            poses=1,
            batch_size=1,
            sigma_schedule="expbeta",
            inference_steps=4,
            inf_sched_alpha=1.0,
            inf_sched_beta=1.0,
            effective_steps=bad_steps,
            no_model=True,
        )
        with pytest.raises(
            ValueError,
            match=rf"actual_steps \({bad_steps}\) must be in \[1, len\(t_schedule\)=4\]",
        ):
            sample_poses(
                score_model=None,
                score_cfg=_default_v11_score_cfg(),
                ligand=dummy_ligand,
                receptor=dummy_receptor,
                rec_graph=None,
                cfg=duck_cfg,
                initial_poses=init_poses,
            )


def test_cli_reversible_bool_flags_and_no_random_pocket(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Reversible CLI flags (--no_random, --no_random_pocket, --no_model, --choose_residue) override YAML."""
    parser = cli_mod.build_arg_parser()
    bool_flags = ("no_random", "no_random_pocket", "no_model", "choose_residue")

    # 1. Omitted flags parse to None so they never clobber YAML config values
    parsed_omitted = parser.parse_args([])
    for name in bool_flags:
        assert getattr(parsed_omitted, name) is None

    # 2. Bare flags parse to True (including when followed by another flag)
    parsed_bare = parser.parse_args([*(f"--{name}" for name in bool_flags), "--poses", "3"])
    for name in bool_flags:
        assert getattr(parsed_bare, name) is True
    assert parsed_bare.poses == 3

    # 3. Explicit true/false values (space and '=' forms) parse accurately; invalid values fail
    parsed_explicit_true = parser.parse_args(
        [
            "--no_random",
            "true",
            "--no_random_pocket=1",
            "--no_model",
            "yes",
            "--choose_residue=true",
        ]
    )
    for name in bool_flags:
        assert getattr(parsed_explicit_true, name) is True

    parsed_explicit_false = parser.parse_args(
        [
            "--no_random",
            "false",
            "--no_random_pocket",
            "false",
            "--no_model=false",
            "--choose_residue",
            "0",
        ]
    )
    for name in bool_flags:
        assert getattr(parsed_explicit_false, name) is False

    for name in bool_flags:
        with pytest.raises(SystemExit) as exc_info:
            parser.parse_args([f"--{name}", "maybe"])
        assert exc_info.value.code == 2

    # 4. 3-tier YAML < CLI precedence via load_inference_config & cli.main()
    yaml_path = tmp_path / "all_true.yaml"
    yaml_path.write_text(
        "no_random: true\n"
        "no_random_pocket: true\n"
        "no_model: true\n"
        "choose_residue: true\n",
        encoding="utf-8",
    )

    # Omitted CLI flags preserve YAML true
    cfg_from_yaml = load_inference_config(
        config_path=yaml_path,
        cli_overrides={k: v for k, v in vars(parsed_omitted).items() if k != "config" and v is not None},
    )
    for name in bool_flags:
        assert getattr(cfg_from_yaml, name) is True

    # Explicit '--<flag> false' overrides YAML true -> False via load_inference_config
    cfg_overridden = load_inference_config(
        config_path=yaml_path,
        cli_overrides={
            k: v for k, v in vars(parsed_explicit_false).items() if k != "config" and v is not None
        },
    )
    for name in bool_flags:
        assert getattr(cfg_overridden, name) is False

    # End-to-end cli.main() forwards all 4 flags (both false override and bare true) into InferenceConfig
    captured: list[InferenceConfig] = []
    monkeypatch.setattr(cli_mod, "run_inference", lambda cfg: captured.append(cfg) or {})

    assert (
        cli_mod.main(
            [
                "--config",
                str(yaml_path),
                "--no_random",
                "false",
                "--no_random_pocket",
                "false",
                "--no_model",
                "false",
                "--choose_residue",
                "false",
            ]
        )
        == 0
    )
    assert len(captured) == 1
    for name in bool_flags:
        assert getattr(captured[0], name) is False

    assert cli_mod.main(["--no_random", "--no_random_pocket", "--no_model", "--choose_residue"]) == 0
    assert len(captured) == 2
    for name in bool_flags:
        assert getattr(captured[1], name) is True


def test_clean_receptor_pdb_newlines_altlocs_and_hetatm(tmp_path: Path) -> None:
    """_clean_receptor_pdb preserves trailing newlines, keeps first altloc per atom, and strips HETATM/ANISOU/extra MODELs."""
    from diffdock_mlx.io.vina import _clean_receptor_pdb

    def _atom_line(
        serial: int,
        atom_name: str,
        alt: str,
        res_name: str,
        chain: str,
        res_seq: int,
        icode: str = " ",
        x: float = 1.0,
    ) -> str:
        return (
            f"ATOM  {serial:5d} {atom_name:<4s}{alt}{res_name:>3s} "
            f"{chain}{res_seq:4d}{icode}   {x:8.3f}{0.0:8.3f}{0.0:8.3f}"
            f"  1.00 20.00           C"
        )

    # 1. Missing trailing '\n' on last ATOM line (plus HETATM triggering rewrite) must NOT glue END onto ATOM
    no_nl_pdb = tmp_path / "no_trailing_nl.pdb"
    no_nl_pdb.write_text(
        "HETATM 9001  O   HOH A 501       9.000   9.000   9.000  1.00 20.00           O\n"
        + _atom_line(1, " N  ", " ", "ALA", "A", 1, x=1.0)
        + "\n"
        + _atom_line(2, " CA ", " ", "ALA", "A", 1, x=2.0),  # deliberately no trailing '\n'
        encoding="utf-8",
    )
    cleaned_no_nl = _clean_receptor_pdb(no_nl_pdb, tmp_path)
    assert cleaned_no_nl == tmp_path / "no_trailing_nl_polymer.pdb"
    raw_no_nl = cleaned_no_nl.read_text(encoding="utf-8")
    assert raw_no_nl.endswith("\n")
    no_nl_lines = raw_no_nl.splitlines()
    assert len(no_nl_lines) == 3
    assert no_nl_lines[0].startswith("ATOM  ") and "END" not in no_nl_lines[0]
    assert no_nl_lines[1].startswith("ATOM  ") and "END" not in no_nl_lines[1]
    assert no_nl_lines[2] == "END"
    assert not any(ln.startswith("HETATM") for ln in no_nl_lines)

    # Missing trailing '\n' on a final TER line also gets terminated cleanly before END
    no_nl_ter_pdb = tmp_path / "no_trailing_ter.pdb"
    no_nl_ter_pdb.write_text(
        "HETATM 9002  O   HOH A 502       9.000   9.000   9.000  1.00 20.00           O\n"
        + _atom_line(1, " CA ", " ", "ALA", "A", 1, x=1.0)
        + "\nTER",  # deliberately no trailing '\n'
        encoding="utf-8",
    )
    cleaned_ter = _clean_receptor_pdb(no_nl_ter_pdb, tmp_path)
    ter_lines = cleaned_ter.read_text(encoding="utf-8").splitlines()
    assert ter_lines[0].startswith("ATOM  ")
    assert ter_lines[1:] == ["TER", "END"]

    # 2. First-altloc-per-atom retention ('A'/'B' -> 'A', 'B'-only -> 'B', '1'/'2' -> '1',
    #    insertion-code separation, blank-then-'B' drop), HETATM/ANISOU/MODEL-2 strip, and HIS->HIE
    complex_pdb = tmp_path / "complex_altlocs.pdb"
    complex_pdb.write_text(
        "\n".join(
            [
                "MODEL        1",
                _atom_line(1, " CA ", "A", "ALA", "A", 1, x=1.0),
                _atom_line(2, " CA ", "B", "ALA", "A", 1, x=2.0),
                "ANISOU    1  CA AALA A   1     1000   1000   1000      0      0      0       C",
                _atom_line(3, " CA ", "B", "GLY", "A", 2, x=3.0),
                _atom_line(4, " CA ", "1", "SER", "A", 3, x=4.0),
                _atom_line(5, " CA ", "2", "SER", "A", 3, x=5.0),
                _atom_line(6, " CA ", "B", "SER", "A", 3, icode="A", x=6.0),
                _atom_line(7, " CA ", " ", "HIS", "A", 4, x=7.0),
                _atom_line(8, " CA ", "B", "HIS", "A", 4, x=7.5),
                _atom_line(9, " CB ", "B", "HIS", "A", 4, x=8.0),
                "HETATM 9010  ZN   ZN A 201      10.000  10.000  10.000  1.00 10.00          ZN",
                "TER",
                "ENDMDL",
                "MODEL        2",
                _atom_line(10, " CA ", " ", "VAL", "A", 99, x=99.0),
                "ENDMDL",
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    cleaned_poly = _clean_receptor_pdb(complex_pdb, tmp_path, default_his_to_hie=False)
    assert cleaned_poly == tmp_path / "complex_altlocs_polymer.pdb"
    poly_lines = cleaned_poly.read_text(encoding="utf-8").splitlines()
    poly_atoms = [ln for ln in poly_lines if ln.startswith("ATOM  ")]
    assert [float(ln[30:38]) for ln in poly_atoms] == [1.0, 3.0, 4.0, 6.0, 7.0, 8.0]
    assert all(ln[16] == " " for ln in poly_atoms)
    assert [ln[17:20] for ln in poly_atoms] == ["ALA", "GLY", "SER", "SER", "HIS", "HIS"]
    assert not any(ln.startswith(("HETATM", "ANISOU", "MODEL", "ENDMDL")) for ln in poly_lines)
    assert poly_lines[-2:] == ["TER", "END"]

    cleaned_hie = _clean_receptor_pdb(complex_pdb, tmp_path, default_his_to_hie=True)
    assert cleaned_hie == tmp_path / "complex_altlocs_hie.pdb"
    hie_lines = cleaned_hie.read_text(encoding="utf-8").splitlines()
    hie_atoms = [ln for ln in hie_lines if ln.startswith("ATOM  ")]
    assert [float(ln[30:38]) for ln in hie_atoms] == [1.0, 3.0, 4.0, 6.0, 7.0, 8.0]
    assert all(ln[16] == " " for ln in hie_atoms)
    assert [ln[17:20] for ln in hie_atoms] == ["ALA", "GLY", "SER", "SER", "HIE", "HIE"]
    assert hie_lines[-2:] == ["TER", "END"]

    # 3. Clean .pdb (no rewrite needed) and non-.pdb (.pdbqt) pass through unchanged
    clean_input = tmp_path / "already_clean.pdb"
    clean_input.write_text(_atom_line(1, " CA ", " ", "ALA", "A", 1, x=1.0) + "\nEND\n", encoding="utf-8")
    assert _clean_receptor_pdb(clean_input, tmp_path) == clean_input

    pdbqt_input = tmp_path / "rec.pdbqt"
    pdbqt_input.write_text("ATOM      1  CA  HIS A   1       1.000   0.000   0.000  1.00 20.00     0.000 C\n", encoding="utf-8")
    assert _clean_receptor_pdb(pdbqt_input, tmp_path, default_his_to_hie=True) == pdbqt_input


def test_score_poses_vinametal_empty_poses_empty_active_and_gpu_guards(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """score_poses_vinametal skips lazy import on empty poses and guards empty-active/GPU errors."""
    from types import SimpleNamespace

    import diffdock_mlx.io.vina as vina_mod

    rec_pdbqt = tmp_path / "rec.pdbqt"
    rec_pdbqt.write_text("END\n", encoding="utf-8")
    mol = Chem.MolFromSmiles("CCO")
    center = np.zeros((3,), dtype=np.float64)
    pose_a = np.zeros((3, 3), dtype=np.float64)
    pose_b = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [2.0, 0.0, 0.0]], dtype=np.float64)

    # 1. Empty poses returns [] without calling _import_vina_metal; invalid sf_name still fails fast
    import_calls = 0

    def _fail_import() -> tuple[object, ...]:
        nonlocal import_calls
        import_calls += 1
        raise AssertionError("_import_vina_metal must not be called for empty poses")

    with monkeypatch.context() as mp:
        mp.setattr(vina_mod, "_import_vina_metal", _fail_import)
        assert score_poses_vinametal(rec_pdbqt, mol, [], center) == []
        assert import_calls == 0
        with pytest.raises(ValueError, match="Unsupported Vina scoring function"):
            score_poses_vinametal(rec_pdbqt, mol, [], center, sf_name="not_a_sf")
        assert import_calls == 0

    with monkeypatch.context() as mp:
        mp.setitem(sys.modules, "vina_metal", None)
        assert score_poses_vinametal(rec_pdbqt, mol, [], center) == []

    # Shared pure-Python fake backend (zero Metal GPU required)
    class _FakeVinaMetal:
        def __init__(self, sf_name: str = "vina") -> None:
            self.sf_name = sf_name
            self._table = SimpleNamespace(taxonomy="xs19")

        def set_receptor(self, _rec_path: Path) -> None:
            pass

    def _fake_import() -> tuple[object, ...]:
        return (_FakeVinaMetal, object(), object(), object(), object(), object())

    # 2. Empty all_active (shape (0, 3)) emits RuntimeWarning and returns [None, None]
    def _prep_empty_active(
        _template: Chem.Mol,
        _coords: np.ndarray,
        _name: str,
        **_kwargs: object,
    ) -> SimpleNamespace:
        return SimpleNamespace(
            orig_coords=np.zeros((2, 3), dtype=np.float64),
            heavy_mask=np.zeros((2,), dtype=bool),
        )

    def _fail_score_batch(*_args: object, **_kwargs: object) -> list[VinaScore]:
        raise AssertionError("_score_batch_metal_non_cache must not run when all_active is empty")

    with monkeypatch.context() as mp:
        mp.setattr(vina_mod, "_import_vina_metal", _fake_import)
        mp.setattr(vina_mod, "_prep_pose_ligand_model", _prep_empty_active)
        mp.setattr(vina_mod, "_score_batch_metal_non_cache", _fail_score_batch)
        with warnings.catch_warnings(record=True) as empty_warns:
            warnings.simplefilter("always")
            empty_res = score_poses_vinametal(rec_pdbqt, mol, [pose_a, pose_b], center)
        assert empty_res == [None, None]
        assert any(
            issubclass(w.category, RuntimeWarning)
            and "no active ligand atoms" in str(w.message).lower()
            for w in empty_warns
        )

    # 3. Unexpected exception during active-coord/extent calculation warns and returns [None, None]
    def _raise_active_coords(*_args: object, **_kwargs: object) -> np.ndarray:
        raise RuntimeError("corrupt ligand active coordinates")

    with monkeypatch.context() as mp:
        mp.setattr(vina_mod, "_import_vina_metal", _fake_import)
        mp.setattr(vina_mod, "_prep_pose_ligand_model", _prep_empty_active)
        mp.setattr(vina_mod, "_ligand_active_coords", _raise_active_coords)
        with warnings.catch_warnings(record=True) as extent_warns:
            warnings.simplefilter("always")
            extent_res = score_poses_vinametal(rec_pdbqt, mol, [pose_a, pose_b], center)
        assert extent_res == [None, None]
        assert any(
            issubclass(w.category, RuntimeWarning)
            and "gpu scoring failed" in str(w.message).lower()
            and "corrupt ligand active coordinates" in str(w.message)
            for w in extent_warns
        )

    # 4. Batched Metal GPU scoring exception emits RuntimeWarning and returns [None, None]
    def _prep_compact(
        _template: Chem.Mol,
        coords: np.ndarray,
        name: str,
        **_kwargs: object,
    ) -> SimpleNamespace:
        return SimpleNamespace(
            name=name,
            orig_coords=np.asarray(coords, dtype=np.float64),
            heavy_mask=np.ones((coords.shape[0],), dtype=bool),
        )

    def _boom_batch(*_args: object, **_kwargs: object) -> list[VinaScore]:
        raise RuntimeError("Metal command buffer OOM")

    with monkeypatch.context() as mp:
        mp.setattr(vina_mod, "_import_vina_metal", _fake_import)
        mp.setattr(vina_mod, "_prep_pose_ligand_model", _prep_compact)
        mp.setattr(vina_mod, "_score_batch_metal_non_cache", _boom_batch)
        with warnings.catch_warnings(record=True) as batch_warns:
            warnings.simplefilter("always")
            batch_res = score_poses_vinametal(rec_pdbqt, mol, [pose_a, pose_b], center)
        assert batch_res == [None, None]
        assert any(
            issubclass(w.category, RuntimeWarning)
            and "gpu scoring failed" in str(w.message).lower()
            and "Metal command buffer OOM" in str(w.message)
            for w in batch_warns
        )

    # 5. Outlier per-pose branch: one failing pose warns and stays None while others keep scores
    far_pose = pose_b + np.array([[500.0, 0.0, 0.0]], dtype=np.float64)
    expected_good = VinaScore(affinity=-6.75, inter=-7.25, intra=0.15)
    scored_names: list[str] = []

    def _flaky_per_pose(
        _vm: object, lig_models: list[SimpleNamespace], **_kwargs: object
    ) -> list[VinaScore]:
        assert len(lig_models) == 1
        lig = lig_models[0]
        scored_names.append(lig.name)
        if lig.name == "pose_0":
            raise RuntimeError("outlier Metal kernel failure")
        return [expected_good]

    with monkeypatch.context() as mp:
        mp.setattr(vina_mod, "_import_vina_metal", _fake_import)
        mp.setattr(vina_mod, "_prep_pose_ligand_model", _prep_compact)
        mp.setattr(vina_mod, "_score_batch_metal_non_cache", _flaky_per_pose)
        with warnings.catch_warnings(record=True) as outlier_warns:
            warnings.simplefilter("always")
            outlier_res = score_poses_vinametal(rec_pdbqt, mol, [pose_a, far_pose], center)
        assert scored_names == ["pose_0", "pose_1"]
        assert outlier_res == [None, expected_good]
        assert any(
            issubclass(w.category, RuntimeWarning)
            and "gpu scoring failed for pose 0" in str(w.message).lower()
            and "outlier Metal kernel failure" in str(w.message)
            for w in outlier_warns
        )


def test_prep_pose_ligand_model_addhs_partial_deuterated_nh_and_full(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """_prep_pose_ligand_model calls Chem.AddHs iff any unmaterialized Hs remain (incl. [2H] & [nH])."""
    from types import SimpleNamespace

    import diffdock_mlx.io.vina as vina_mod
    from diffdock_mlx.io.vina import _prep_pose_ligand_model

    def _embed_full(smiles: str) -> Chem.Mol:
        mol = Chem.AddHs(Chem.MolFromSmiles(smiles))
        params = AllChem.ETKDGv3()
        params.randomSeed = 42
        assert AllChem.EmbedMolecule(mol, params) == 0
        return mol

    # 1. Deuterated benzene ([2H]c1ccccc1) after Chem.RemoveHs (keeps [2H], leaves 5 implicit ring Hs)
    deut_full = _embed_full("[2H]c1ccccc1")
    deut_template = Chem.RemoveHs(deut_full)
    assert deut_template.GetNumAtoms() == 7
    assert sum(a.GetAtomicNum() == 1 for a in deut_template.GetAtoms()) == 1
    assert sum(a.GetTotalNumHs(includeNeighbors=False) for a in deut_template.GetAtoms()) == 5
    deut_coords = (
        np.asarray(deut_template.GetConformer().GetPositions(), dtype=np.float64)
        + np.array([1.5, -2.0, 0.5], dtype=np.float64)
    )

    # 2. Partially hydrogenated polar-H-only ethanol (only O-H explicit, 5 C-Hs implicit)
    cco_full = _embed_full("CCO")
    rw_cco = Chem.RWMol(cco_full)
    c_h_idxs = [
        a.GetIdx()
        for a in rw_cco.GetAtoms()
        if a.GetAtomicNum() == 1 and a.GetNeighbors()[0].GetAtomicNum() == 6
    ]
    for idx in sorted(c_h_idxs, reverse=True):
        rw_cco.RemoveAtom(idx)
    cco_partial = rw_cco.GetMol()
    Chem.SanitizeMol(cco_partial)
    assert cco_partial.GetNumAtoms() == 4
    assert sum(a.GetAtomicNum() == 1 for a in cco_partial.GetAtoms()) == 1
    assert sum(a.GetTotalNumHs(includeNeighbors=False) for a in cco_partial.GetAtoms()) == 5
    cco_partial_coords = (
        np.asarray(cco_partial.GetConformer().GetPositions(), dtype=np.float64)
        + np.array([-0.5, 3.0, 1.25], dtype=np.float64)
    )

    # 3a. Indole with explicit [nH] property + 1 explicit C-H (5 implicit C-Hs + 1 [nH] missing)
    indole_full = _embed_full("c1ccc2[nH]ccc2c1")
    rw_ind = Chem.RWMol(indole_full)
    ind_n_hs = [
        a.GetIdx()
        for a in rw_ind.GetAtoms()
        if a.GetAtomicNum() == 1 and a.GetNeighbors()[0].GetAtomicNum() == 7
    ]
    ind_c_hs = [
        a.GetIdx()
        for a in rw_ind.GetAtoms()
        if a.GetAtomicNum() == 1 and a.GetNeighbors()[0].GetAtomicNum() == 6
    ]
    for idx in sorted(ind_n_hs + ind_c_hs[1:], reverse=True):
        rw_ind.RemoveAtom(idx)
    for atom in rw_ind.GetAtoms():
        if atom.GetAtomicNum() == 7:
            atom.SetNumExplicitHs(1)
    indole_partial = rw_ind.GetMol()
    Chem.SanitizeMol(indole_partial)
    assert indole_partial.GetNumAtoms() == 10
    assert sum(a.GetAtomicNum() == 1 for a in indole_partial.GetAtoms()) == 1
    n_atom_partial = next(a for a in indole_partial.GetAtoms() if a.GetAtomicNum() == 7)
    assert n_atom_partial.GetNumImplicitHs() == 0
    assert n_atom_partial.GetNumExplicitHs() == 1
    assert sum(a.GetTotalNumHs(includeNeighbors=False) for a in indole_partial.GetAtoms()) == 6
    indole_partial_coords = (
        np.asarray(indole_partial.GetConformer().GetPositions(), dtype=np.float64)
        + np.array([2.0, 1.0, -1.5], dtype=np.float64)
    )

    # 3b. Indole with all 6 C-Hs already explicit and ONLY [nH] unmaterialized
    #     (GetNumImplicitHs() == 0 on every atom; catches [nH] via GetTotalNumHs(False))
    rw_ind_nh = Chem.RWMol(indole_full)
    ind_nh_only_idxs = [
        a.GetIdx()
        for a in rw_ind_nh.GetAtoms()
        if a.GetAtomicNum() == 1 and a.GetNeighbors()[0].GetAtomicNum() == 7
    ]
    for idx in sorted(ind_nh_only_idxs, reverse=True):
        rw_ind_nh.RemoveAtom(idx)
    for atom in rw_ind_nh.GetAtoms():
        if atom.GetAtomicNum() == 7:
            atom.SetNumExplicitHs(1)
    indole_nh_only = rw_ind_nh.GetMol()
    Chem.SanitizeMol(indole_nh_only)
    assert indole_nh_only.GetNumAtoms() == 15
    assert all(a.GetNumImplicitHs() == 0 for a in indole_nh_only.GetAtoms())
    assert sum(a.GetTotalNumHs(includeNeighbors=False) for a in indole_nh_only.GetAtoms()) == 1
    indole_nh_coords = (
        np.asarray(indole_nh_only.GetConformer().GetPositions(), dtype=np.float64)
        + np.array([-2.25, 0.75, 2.5], dtype=np.float64)
    )

    # 4. Fully hydrogenated ethanol (all 6 Hs already explicit 3D atoms)
    assert cco_full.GetNumAtoms() == 9
    assert all(a.GetTotalNumHs(includeNeighbors=False) == 0 for a in cco_full.GetAtoms())
    cco_full_coords = (
        np.asarray(cco_full.GetConformer().GetPositions(), dtype=np.float64)
        + np.array([3.25, -1.5, 4.75], dtype=np.float64)
    )

    # Stub Meeko backend capturing the exact mol_pose passed to MoleculePreparation.prepare(...)
    captured_mols: list[Chem.Mol] = []

    class _StubMoleculePreparation:
        def __init__(self, *, rigid_macrocycles: bool = True) -> None:
            assert rigid_macrocycles is True

        def prepare(self, mol_pose: Chem.Mol) -> list[Chem.Mol]:
            captured_mols.append(mol_pose)
            return [mol_pose]

    class _StubPDBQTWriterLegacy:
        @staticmethod
        def write_string(_setup: Chem.Mol) -> tuple[str, bool, str]:
            return "MOCK_PDBQT\n", True, ""

    stub_meeko = SimpleNamespace(
        MoleculePreparation=_StubMoleculePreparation,
        PDBQTWriterLegacy=_StubPDBQTWriterLegacy,
    )

    def _stub_parse(pdbqt_str: str, *, is_string: bool, name: str) -> tuple[str, str]:
        assert is_string is True
        return pdbqt_str, name

    orig_add_hs = vina_mod.Chem.AddHs
    add_hs_calls = 0

    def _spy_add_hs(mol: Chem.Mol, *args: object, **kwargs: object) -> Chem.Mol:
        nonlocal add_hs_calls
        add_hs_calls += 1
        return orig_add_hs(mol, *args, **kwargs)

    cases = [
        ("deut_pose", deut_template, deut_coords, 12, True),
        ("cco_partial_pose", cco_partial, cco_partial_coords, 9, True),
        ("indole_partial_pose", indole_partial, indole_partial_coords, 16, True),
        ("indole_nh_only_pose", indole_nh_only, indole_nh_coords, 16, True),
        ("cco_full_pose", cco_full, cco_full_coords, 9, False),
    ]

    with monkeypatch.context() as mp:
        mp.setattr(vina_mod.Chem, "AddHs", _spy_add_hs)
        for pose_name, tmpl, coords, expected_atoms, expect_add_hs in cases:
            before_calls = add_hs_calls
            n_orig = tmpl.GetNumAtoms()
            parsed = _prep_pose_ligand_model(
                tmpl,
                coords,
                pose_name,
                meeko_mod=stub_meeko,
                parse_ligand_pdbqt_fn=_stub_parse,
            )
            assert parsed == ("MOCK_PDBQT\n", pose_name)
            assert (add_hs_calls - before_calls) == (1 if expect_add_hs else 0)
            prepared_mol = captured_mols[-1]
            assert prepared_mol.GetNumAtoms() == expected_atoms
            assert all(
                atom.GetTotalNumHs(includeNeighbors=False) == 0 for atom in prepared_mol.GetAtoms()
            )
            prepared_pos = np.asarray(prepared_mol.GetConformer().GetPositions(), dtype=np.float64)
            assert np.isfinite(prepared_pos).all()
            if expect_add_hs:
                assert np.allclose(prepared_pos[:n_orig], coords, atol=1e-6)
            else:
                assert np.array_equal(prepared_pos, coords)
            # Caller template must not be mutated
            assert tmpl.GetNumAtoms() == n_orig
            if pose_name.startswith("indole_"):
                n_prepared = next(a for a in prepared_mol.GetAtoms() if a.GetAtomicNum() == 7)
                assert any(nbr.GetAtomicNum() == 1 for nbr in n_prepared.GetNeighbors())

    # Real Meeko integration check when meeko is installed
    if importlib.util.find_spec("meeko") is not None:
        import meeko

        for pose_name, tmpl, coords, _expected_atoms, _expect_add_hs in cases:
            pdbqt_str, parsed_name = _prep_pose_ligand_model(
                tmpl,
                coords,
                pose_name,
                meeko_mod=meeko,
                parse_ligand_pdbqt_fn=_stub_parse,
            )
            assert parsed_name == pose_name
            assert "ROOT" in pdbqt_str and "ENDROOT" in pdbqt_str
            assert any(ln.startswith(("ATOM", "HETATM")) for ln in pdbqt_str.splitlines())


@pytest.mark.slow
def test_so3_and_torus_cache_hardening_corrupt_readonly_and_xdg_home(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Harden so3/torus caches: corrupt files, allow_pickle=False, .npy sync, read-only & XDG/HOME."""
    tracked_so3_tables: list[Path] = []
    tracked_so3_sn: list[Path] = []
    tracked_torus_tables: list[Path] = []
    tracked_torus_sn: list[Path] = []

    def _track_so3(root: Path, table: str = "diffdock_l") -> tuple[Path, Path]:
        spec = so3._resolve_table_spec(table)
        npz_p = root / spec.cache_filename
        npy_p = root / spec.score_norm_cache_filename
        tracked_so3_tables.append(npz_p)
        tracked_so3_sn.append(npy_p)
        return npz_p, npy_p

    def _track_torus(root: Path) -> tuple[Path, Path]:
        npz_p = root / torus._TORUS_CACHE_FILENAME
        npy_p = root / torus._TORUS_SCORE_NORM_FILENAME
        tracked_torus_tables.append(npz_p)
        tracked_torus_sn.append(npy_p)
        return npz_p, npy_p

    try:
        # 1. get_so3_tables populates BOTH .npz and lightweight .npy fast cache & _CACHED_EXP_SCORE_NORMS
        for table_name in ("diffdock_l", "pocket"):
            sync_dir = tmp_path / f"sync_{table_name}"
            npz_p, npy_p = _track_so3(sync_dir, table_name)
            tables = get_so3_tables(cache_dir=sync_dir, table=table_name)
            assert npz_p.is_file()
            assert npy_p.is_file()
            assert npz_p in so3._CACHED_TABLES
            assert npy_p in so3._CACHED_EXP_SCORE_NORMS
            assert np.array_equal(
                np.load(npy_p, allow_pickle=False),
                tables.exp_score_norms,
                equal_nan=True,
            )

            # Removing .npy and popping in-memory caches: get_so3_tables reloads .npz and re-creates .npy
            npy_p.unlink()
            so3._CACHED_TABLES.pop(npz_p, None)
            so3._CACHED_EXP_SCORE_NORMS.pop(npy_p, None)
            with monkeypatch.context() as mp:
                mp.setattr(
                    so3,
                    "_compute_so3_tables",
                    lambda *_a, **_kw: (_ for _ in ()).throw(
                        AssertionError("_compute_so3_tables must not run on valid .npz hit")
                    ),
                )
                reloaded = get_so3_tables(cache_dir=sync_dir, table=table_name)
            assert npy_p.is_file()
            assert npy_p in so3._CACHED_EXP_SCORE_NORMS
            assert np.array_equal(
                reloaded.exp_score_norms, tables.exp_score_norms, equal_nan=True
            )

        # 2. Corrupt SO(3) .npz / .npy caches (EOFError, BadZipFile, pickled object, wrong type, missing key)
        so3_ref = get_so3_tables(cache_dir=tmp_path / "sync_pocket", table="pocket")
        corrupt_payloads: list[tuple[str, object]] = [
            ("empty", b""),
            ("badzip", b"PK\x03\x04truncated-zip-archive"),
            ("garbage", b"not-a-numpy-or-zip-file"),
        ]
        for label, payload in corrupt_payloads:
            cdir = tmp_path / f"corrupt_so3_{label}"
            cdir.mkdir()
            npz_p, npy_p = _track_so3(cdir, "pocket")
            assert isinstance(payload, bytes)
            npz_p.write_bytes(payload)
            npy_p.write_bytes(payload)
            assert so3._load_tables_from_disk(npz_p, spec=so3._POCKET_SPEC) is None
            assert so3._load_exp_score_norm_from_disk(npy_p, spec=so3._POCKET_SPEC) is None
            got = get_so3_tables(cache_dir=cdir, table="pocket")
            assert np.array_equal(got.exp_score_norms, so3_ref.exp_score_norms)
            assert np.array_equal(
                np.load(npy_p, allow_pickle=False), so3_ref.exp_score_norms
            )

        # Pickled object .npy / .npz rejected via allow_pickle=False, plus mismatched file types
        pickle_so3_dir = tmp_path / "pickle_so3"
        pickle_so3_dir.mkdir()
        p_npz, p_npy = _track_so3(pickle_so3_dir, "pocket")
        obj_arr = np.array([{"unsafe": 1}], dtype=object)
        np.save(p_npy, obj_arr)
        np.savez(p_npz, exp_score_norms=obj_arr)
        assert so3._load_exp_score_norm_from_disk(p_npy, spec=so3._POCKET_SPEC) is None
        assert so3._load_tables_from_disk(p_npz, spec=so3._POCKET_SPEC) is None
        sn_recovered = so3.score_norm(0.4, cache_dir=pickle_so3_dir, table="pocket")
        assert np.isfinite(sn_recovered) and float(sn_recovered) > 0.0
        assert np.array_equal(np.load(p_npy, allow_pickle=False), so3_ref.exp_score_norms)

        # .npy content placed at .npz path (TypeError on context manager) recovers cleanly
        swap_so3_dir = tmp_path / "swap_so3"
        swap_so3_dir.mkdir()
        s_npz, _s_npy = _track_so3(swap_so3_dir, "pocket")
        tmp_npy = swap_so3_dir / "raw.npy"
        np.save(tmp_npy, np.ones((so3.POCKET_N_EPS,), dtype=np.float64))
        s_npz.write_bytes(tmp_npy.read_bytes())
        assert so3._load_tables_from_disk(s_npz, spec=so3._POCKET_SPEC) is None
        sn_swapped = so3.score_norm(0.4, cache_dir=swap_so3_dir, table="pocket")
        assert np.array_equal(sn_swapped, sn_recovered)

        # 3. Corrupt Torus .npz / .npy caches + allow_pickle=False on all np.load calls
        tor_ref_dir = tmp_path / "tor_ref"
        _track_torus(tor_ref_dir)
        tor_ref_val = float(torus.score_norm(0.5, cache_dir=tor_ref_dir))
        tor_ref_arr = np.load(tor_ref_dir / torus._TORUS_SCORE_NORM_FILENAME, allow_pickle=False)

        for label, payload in corrupt_payloads:
            tdir = tmp_path / f"corrupt_tor_{label}"
            tdir.mkdir()
            t_npz, t_npy = _track_torus(tdir)
            assert isinstance(payload, bytes)
            t_npz.write_bytes(payload)
            t_npy.write_bytes(payload)
            assert torus._load_tables_from_disk(t_npz) is None
            got_sn = float(torus.score_norm(0.5, cache_dir=tdir))
            assert np.isclose(got_sn, tor_ref_val, rtol=0.0, atol=0.0)
            assert np.array_equal(np.load(t_npy, allow_pickle=False), tor_ref_arr)

        # Pickled object .npy / .npz and zip-in-.npy rejected via allow_pickle=False
        pickle_tor_dir = tmp_path / "pickle_tor"
        pickle_tor_dir.mkdir()
        pt_npz, pt_npy = _track_torus(pickle_tor_dir)
        np.save(pt_npy, obj_arr)
        np.savez(pt_npz, score_norm_table=obj_arr)
        assert torus._load_tables_from_disk(pt_npz) is None
        assert np.isclose(float(torus.score_norm(0.5, cache_dir=pickle_tor_dir)), tor_ref_val)
        assert np.array_equal(np.load(pt_npy, allow_pickle=False), tor_ref_arr)

        # Zip archive placed at torus .npy path is closed & replaced cleanly
        zip_in_npy_dir = tmp_path / "zip_in_npy_tor"
        zip_in_npy_dir.mkdir()
        zn_npz, zn_npy = _track_torus(zip_in_npy_dir)
        tmp_zip = zip_in_npy_dir / "fake.npz"
        np.savez(tmp_zip, dummy=np.ones((4,), dtype=np.float64))
        zn_npy.write_bytes(tmp_zip.read_bytes())
        zn_npz.write_bytes(b"PK\x03\x04corrupt")
        assert np.isclose(float(torus.score_norm(0.5, cache_dir=zip_in_npy_dir)), tor_ref_val)
        assert np.array_equal(np.load(zn_npy, allow_pickle=False), tor_ref_arr)

        # 4. Read-only cache directories degrade gracefully in memory (so3 & torus)
        ro_parent = tmp_path / "ro_parent"
        ro_parent.mkdir()
        ro_existing = ro_parent / "existing"
        ro_existing.mkdir()
        ro_noaccess = tmp_path / "ro_noaccess"
        ro_noaccess.mkdir()
        try:
            os.chmod(ro_existing, 0o555)
            os.chmod(ro_parent, 0o555)
            os.chmod(ro_noaccess, 0o000)

            ro_nested = ro_parent / "cannot_mkdir"
            for ro_dir in (ro_existing, ro_nested, ro_noaccess):
                ro_so3_npz, ro_so3_npy = _track_so3(ro_dir, "pocket")
                val_so3 = so3.score_norm(0.4, cache_dir=ro_dir, table="pocket")
                assert np.array_equal(val_so3, sn_recovered)
                assert ro_so3_npy in so3._CACHED_EXP_SCORE_NORMS

                tbl_so3 = get_so3_tables(cache_dir=ro_dir, table="pocket")
                assert np.array_equal(tbl_so3.exp_score_norms, so3_ref.exp_score_norms)
                assert ro_so3_npz in so3._CACHED_TABLES

                ro_tor_npz, ro_tor_npy = _track_torus(ro_dir)
                val_tor = float(torus.score_norm(0.5, cache_dir=ro_dir))
                assert np.isclose(val_tor, tor_ref_val, rtol=0.0, atol=0.0)
                assert ro_tor_npy in torus._CACHED_SCORE_NORMS
                assert ro_tor_npz not in torus._CACHED_TABLES
        finally:
            os.chmod(ro_parent, 0o700)
            os.chmod(ro_existing, 0o700)
            os.chmod(ro_noaccess, 0o700)

        # 5. XDG_CACHE_HOME & empty/unset HOME default-cache-dir guards (and lazy mlx.core)
        xdg_dir = tmp_path / "xdg_cache"
        with monkeypatch.context() as mp:
            mp.setenv("XDG_CACHE_HOME", str(xdg_dir))
            assert so3._resolve_tables_cache_dir(None) == xdg_dir / "diffdock-mlx" / "tables"
            assert torus._resolve_cache_dir(None) == xdg_dir / "diffdock-mlx" / "tables"

            # Blank / relative XDG_CACHE_HOME falls back to HOME/.cache
            mp.setenv("XDG_CACHE_HOME", "   ")
            mp.setenv("HOME", str(tmp_path / "fake_home"))
            assert so3._resolve_tables_cache_dir(None) == (
                tmp_path / "fake_home" / ".cache" / "diffdock-mlx" / "tables"
            )
            mp.setenv("XDG_CACHE_HOME", "relative/cache")
            assert so3._resolve_tables_cache_dir(None) == (
                tmp_path / "fake_home" / ".cache" / "diffdock-mlx" / "tables"
            )

            # Empty HOME="" falls back to tempdir (never '/.cache')
            mp.delenv("XDG_CACHE_HOME", raising=False)
            mp.setenv("HOME", "")
            expected_tmp_tables = Path(tempfile.gettempdir()) / "diffdock-mlx" / "tables"
            assert so3._resolve_tables_cache_dir(None) == expected_tmp_tables
            assert torus._resolve_cache_dir(None) == expected_tmp_tables

            # Path.home() raising RuntimeError (unset HOME + missing passwd UID) falls back to tempdir
            mp.delenv("HOME", raising=False)
            mp.setattr(
                Path,
                "home",
                classmethod(lambda _cls: (_ for _ in ()).throw(RuntimeError("no home"))),
            )
            assert so3._resolve_tables_cache_dir(None) == expected_tmp_tables
            assert torus._resolve_cache_dir(None) == expected_tmp_tables

        # Fresh subprocess: importing so3/torus with Path.home() failing does not crash or load mlx
        proc = subprocess.run(
            [
                sys.executable,
                "-c",
                (
                    "import os, sys, tempfile; from pathlib import Path; "
                    "os.environ.pop('XDG_CACHE_HOME', None); "
                    "os.environ.pop('HOME', None); "
                    "Path.home = classmethod(lambda cls: (_ for _ in ()).throw(RuntimeError('no home'))); "
                    "import diffdock_mlx.diffusion.so3 as s; "
                    "import diffdock_mlx.diffusion.torus as t; "
                    "expected = Path(tempfile.gettempdir()) / 'diffdock-mlx' / 'tables'; "
                    "assert s.DEFAULT_TABLES_CACHE_DIR == expected; "
                    "assert t.DEFAULT_TABLES_CACHE_DIR == expected; "
                    "assert 'mlx' not in sys.modules and 'mlx.core' not in sys.modules"
                ),
            ],
            check=False,
            capture_output=True,
            text=True,
        )
        assert proc.returncode == 0, f"Subprocess failed:\n{proc.stderr}"
    finally:
        for k in tracked_so3_tables:
            so3._CACHED_TABLES.pop(k, None)
        for k in tracked_so3_sn:
            so3._CACHED_EXP_SCORE_NORMS.pop(k, None)
        for k in tracked_torus_tables:
            torus._CACHED_TABLES.pop(k, None)
        for k in tracked_torus_sn:
            torus._CACHED_SCORE_NORMS.pop(k, None)


def test_so3_and_torus_nonfinite_guards_gibbs_lookup_and_quaternion_norm(
    tmp_path: Path,
) -> None:
    """Guard NaN/Inf index casts (ARM64 vs x86_64), diffdock_l Gibbs NaNs, and zero quaternions."""
    cache_dir = tmp_path / "num_tables"
    npz_path = cache_dir / "so3_tables_v1.npz"
    npy_path = cache_dir / "so3_exp_score_norm_v1.npy"
    tor_sn_path = cache_dir / "torus_score_norm_v1.npy"
    try:
        # 1. Non-finite inputs raise ValueError cleanly with ZERO RuntimeWarning (no NaN->int64 cast)
        with warnings.catch_warnings():
            warnings.simplefilter("error", RuntimeWarning)
            for bad in (float("nan"), float("inf"), float("-inf")):
                with pytest.raises(ValueError, match="eps must be finite"):
                    so3._eps_to_index(bad)
                with pytest.raises(ValueError, match="eps must be finite"):
                    so3._eps_to_index(np.array([0.5, bad], dtype=np.float64))
                with pytest.raises(ValueError, match="eps must be finite"):
                    so3.score_norm(bad, cache_dir=cache_dir)
                with pytest.raises(ValueError, match="eps must be finite"):
                    so3.score_norm(mx.array([0.5, bad], dtype=mx.float32), cache_dir=cache_dir)
                with pytest.raises(ValueError, match="eps must be finite"):
                    so3.sample(bad, cache_dir=cache_dir)
                with pytest.raises(ValueError, match="eps must be finite"):
                    so3.score_vec(bad, np.array([0.1, 0.2, 0.3]), cache_dir=cache_dir)

                with pytest.raises(ValueError, match="sigma must be finite"):
                    torus._sigma_to_index(bad)
                with pytest.raises(ValueError, match="sigma must be finite"):
                    torus._sigma_to_index(np.array([0.5, bad], dtype=np.float64))
                with pytest.raises(ValueError, match="sigma must be finite"):
                    torus.score_norm(bad, cache_dir=cache_dir)
                with pytest.raises(ValueError, match="sigma must be finite"):
                    torus.score_norm(mx.array([0.5, bad], dtype=mx.float32), cache_dir=cache_dir)
                with pytest.raises(ValueError, match="x must be finite"):
                    torus._x_to_index(np.array([0.1, bad], dtype=np.float64))
                with pytest.raises(ValueError, match="x must be finite"):
                    torus.p(bad, 0.5, cache_dir=cache_dir)
                with pytest.raises(ValueError, match="sigma must be finite"):
                    torus.p(0.1, bad, cache_dir=cache_dir)
                with pytest.raises(ValueError, match="x must be finite"):
                    torus.score(bad, 0.5, cache_dir=cache_dir)
                with pytest.raises(ValueError, match="sigma must be finite"):
                    torus.score(0.1, bad, cache_dir=cache_dir)

        # 2. diffdock_l 19 Gibbs-ringing NaNs guarded at lookup while preserving _v1 cache & eps>=0.002 parity
        spec = so3._DIFFDOCK_L_SPEC
        eps_grid = 10.0 ** np.linspace(
            np.log10(spec.min_eps), np.log10(spec.max_eps), spec.n_eps
        )
        tables = get_so3_tables(cache_dir=cache_dir, table="diffdock_l")
        raw_nan_indices = np.where(~np.isfinite(tables.exp_score_norms))[0]
        assert raw_nan_indices.size == 19
        # _v1 disk cache stays compatible (exact raw array preserved on disk)
        assert np.array_equal(
            np.load(npy_path, allow_pickle=False),
            tables.exp_score_norms,
            equal_nan=True,
        )

        # Clear memory caches to also verify lookup guard when reading pre-existing _v1 .npy from disk
        so3._CACHED_TABLES.pop(npz_path, None)
        so3._CACHED_EXP_SCORE_NORMS.pop(npy_path, None)

        all_norms = so3.score_norm(eps_grid, cache_dir=cache_dir, table="diffdock_l")
        assert all_norms.shape == (spec.n_eps,) and all_norms.dtype == np.float32
        assert np.isfinite(all_norms).all() and np.all(all_norms > 0.0)

        # Exact bit parity for every eps >= 0.002 (including default rot_sigma_min = 0.03)
        safe_mask = eps_grid >= 0.002
        safe_idx = so3._eps_to_index(eps_grid[safe_mask], spec=spec)
        expected_safe = np.asarray(tables.exp_score_norms[safe_idx], dtype=np.float32)
        assert np.array_equal(all_norms[safe_mask], expected_safe)

        # The 19 Gibbs-ringing indices match the exact small-angle IGSO(3) asymptotic sqrt(3/pi) / eps
        expected_asymp = np.asarray(
            np.sqrt(3.0 / np.pi) / eps_grid[raw_nan_indices], dtype=np.float32
        )
        assert np.array_equal(all_norms[raw_nan_indices], expected_asymp)

        # Scalar & MLX array queries at Gibbs-ringing eps (e.g. idx 154, 261) also return finite positive float32
        gibbs_eps = float(eps_grid[raw_nan_indices[0]])
        scalar_sn = so3.score_norm(gibbs_eps, cache_dir=cache_dir, table="diffdock_l")
        assert scalar_sn.ndim == 0 and scalar_sn.dtype == np.float32
        assert np.isfinite(scalar_sn) and float(scalar_sn) > 0.0
        mx_sn = so3.score_norm(
            mx.array([gibbs_eps, 0.03, 0.5], dtype=mx.float32),
            cache_dir=cache_dir,
            table="diffdock_l",
        )
        assert isinstance(mx_sn, mx.array) and mx_sn.dtype == mx.float32
        mx_np = np.asarray(mx_sn)
        assert np.isfinite(mx_np).all() and np.all(mx_np > 0.0)
        assert np.array_equal(
            mx_np[1:],
            so3.score_norm(np.array([0.03, 0.5], dtype=np.float32), cache_dir=cache_dir),
        )

        # 3. quaternion_to_matrix zero-norm, non-finite, and shape guards
        with pytest.raises(ValueError, match="zero-norm"):
            quaternion_to_matrix(np.zeros((4,), dtype=np.float64))
        with pytest.raises(ValueError, match="zero-norm"):
            quaternion_to_matrix(np.array([[1.0, 0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 0.0]]))
        with pytest.raises(ValueError, match="zero-norm"):
            quaternion_to_matrix(np.array([1e-200, 0.0, 0.0, 0.0], dtype=np.float64))
        with pytest.raises(ValueError, match="finite"):
            quaternion_to_matrix(np.array([np.nan, 0.0, 0.0, 0.0]))
        with pytest.raises(ValueError, match="finite"):
            quaternion_to_matrix(np.array([np.inf, 0.0, 0.0, 0.0]))
        with pytest.raises(ValueError, match=r"shape \(\.\.\., 4\)"):
            quaternion_to_matrix(np.array([1.0, 0.0, 0.0]))

        # Valid non-unit quaternion still produces an exact proper rotation matrix
        rot = quaternion_to_matrix(np.array([2.0, 0.0, 0.0, 0.0]))
        assert np.allclose(rot, np.eye(3), atol=1e-12)
    finally:
        so3._CACHED_TABLES.pop(npz_path, None)
        so3._CACHED_EXP_SCORE_NORMS.pop(npy_path, None)
        torus._CACHED_SCORE_NORMS.pop(tor_sn_path, None)


def test_sampler_temperature_guards_and_schedules_bounds() -> None:
    """Validate sampler temperature guards and schedules.py beta/sigma/actual_steps bounds."""
    score_cfg = _default_v11_score_cfg()
    sigmas = t_to_sigma(0.5, score_cfg)
    scores = (
        np.array([0.2, -0.3, 0.1], dtype=np.float64),
        np.array([-0.4, 0.1, 0.2], dtype=np.float64),
        np.array([0.5, -0.2], dtype=np.float64),
    )

    # 1. sampler temp_sampling <= 0 and temp_psi < -1 raise explicit ValueError (SDE and ODE)
    for ode_flag in (False, True):
        for bad_ts in (0.0, -0.5, float("nan"), float("inf")):
            bad_cfg = load_inference_config(
                cli_overrides={"ode": ode_flag, "temp_sampling_tr": 2.0}
            )
            bad_cfg.temp_sampling_tr = bad_ts
            with pytest.raises(ValueError, match="temp_sampling"):
                compute_perturbations(scores, sigmas, 0.05, bad_cfg, score_cfg)

        for bad_psi in (-1.01, -2.0, float("nan"), float("-inf"), float("inf")):
            bad_cfg = load_inference_config(
                cli_overrides={"ode": ode_flag, "temp_sampling_tr": 2.0}
            )
            bad_cfg.temp_psi_tr = bad_psi
            with pytest.raises(ValueError, match="temp_psi"):
                compute_perturbations(scores, sigmas, 0.05, bad_cfg, score_cfg)

    # temp_psi == -1.0 is the valid deterministic zero-noise Chroma SDE limit (sqrt(dt * 0) == 0)
    cfg_psi_neg1 = load_inference_config(
        cli_overrides={
            "ode": False,
            "temp_sampling_tr": 2.0,
            "temp_sampling_rot": 1.0,
            "temp_sampling_tor": 1.0,
            "temp_psi_tr": -1.0,
            "temp_psi_rot": 0.0,
            "temp_psi_tor": 0.0,
        }
    )
    tr_z1, _, _ = compute_perturbations(
        scores,
        sigmas,
        0.05,
        cfg_psi_neg1,
        score_cfg,
        noise=(np.array([10.0, -20.0, 30.0]), np.zeros(3), np.zeros(2)),
    )
    tr_z0, _, _ = compute_perturbations(
        scores,
        sigmas,
        0.05,
        cfg_psi_neg1,
        score_cfg,
        noise=(np.zeros(3), np.zeros(3), np.zeros(2)),
    )
    assert np.allclose(tr_z1, tr_z0, rtol=0.0, atol=0.0)

    # 2. schedules.get_t_schedule invalid beta / t_max / inference_steps params
    for bad_steps in (0, -5, True):
        with pytest.raises(ValueError, match="inference_steps"):
            get_t_schedule("expbeta", inference_steps=bad_steps)  # type: ignore[arg-type]
    for bad_alpha in (0.0, -1.0, float("nan"), float("inf"), True):
        with pytest.raises(ValueError, match="inf_sched_alpha"):
            get_t_schedule("expbeta", inference_steps=10, inf_sched_alpha=bad_alpha)
    for bad_beta in (0.0, -0.5, float("nan"), float("inf"), False):
        with pytest.raises(ValueError, match="inf_sched_beta"):
            get_t_schedule("expbeta", inference_steps=10, inf_sched_beta=bad_beta)
    for bad_tmax in (0.0, -0.1, 1.01, float("nan"), float("inf"), True):
        with pytest.raises(ValueError, match="t_max"):
            get_t_schedule("expbeta", inference_steps=10, t_max=bad_tmax)

    # 3. schedules.get_step_dt actual_steps bounds & schedule validation
    sched = get_t_schedule("expbeta", inference_steps=10)
    with pytest.raises(ValueError, match="actual_steps"):
        get_step_dt(sched, 0, actual_steps=0)
    with pytest.raises(ValueError, match="actual_steps"):
        get_step_dt(sched, 0, actual_steps=-1)
    with pytest.raises(ValueError, match="actual_steps"):
        get_step_dt(sched, 0, actual_steps=11)
    with pytest.raises(ValueError, match="actual_steps"):
        get_step_dt(sched, 0, actual_steps=True)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="schedule must be a non-empty 1-D array"):
        get_step_dt(np.array([], dtype=np.float64), 0, actual_steps=1)
    with pytest.raises(IndexError, match="step_idx"):
        get_step_dt(sched, 10, actual_steps=10)

    # 4. schedules._diffusion_g (g_tr/g_tor) and g_rot sigma_min / sigma_max bounds
    for fn in (g_tr, g_tor):
        for s_min, s_max in (
            (0.0, 1.0),
            (-0.1, 1.0),
            (2.0, 1.0),
            (float("nan"), 1.0),
            (0.1, float("inf")),
        ):
            with pytest.raises(ValueError, match="sigma_"):
                fn(0.5, s_min, s_max)
        assert fn(0.5, 1.0, 1.0) == 0.0

    for mode in ("diffdock_l", "rldiff", "diffdock_pocket"):
        for s_min, s_max in (
            (0.0, 1.0),
            (-0.1, 1.0),
            (2.0, 1.0),
            (float("nan"), 1.0),
            (0.1, float("inf")),
        ):
            with pytest.raises(ValueError, match="sigma_"):
                g_rot(0.5, s_min, s_max, rot_g_mode=mode)
        assert g_rot(0.5, 1.0, 1.0, rot_g_mode=mode) == 0.0


def test_modify_conformer_torsion_angles_empty_updates_guard() -> None:
    """Empty torsion_updates with K > 0 must raise ValueError instead of silently no-oping."""
    coords = np.array(
        [
            [-1.5, 0.0, 0.0],
            [0.0, 0.0, 0.0],
            [1.5, 0.0, 0.0],
            [2.5, 1.0, 0.0],
        ],
        dtype=np.float32,
    )
    rot_edges = np.array([[1, 2]], dtype=np.int64)
    mask_rotate = np.array([[False, False, True, True]], dtype=bool)

    with pytest.raises(ValueError, match="torsion_updates length 0 != num_rot_bonds 1"):
        modify_conformer_torsion_angles(
            coords,
            rotatable_edges=rot_edges,
            mask_rotate=mask_rotate,
            torsion_updates=np.zeros((0,), dtype=np.float64),
        )

    # Rigid ligand (K == 0) still early-returns cleanly
    rigid_out = modify_conformer_torsion_angles(
        coords,
        rotatable_edges=np.zeros((0, 2), dtype=np.int64),
        mask_rotate=np.zeros((0, coords.shape[0]), dtype=bool),
        torsion_updates=np.zeros((0,), dtype=np.float64),
    )
    assert np.array_equal(rigid_out, coords)
    assert rigid_out is not coords


def test_config_resolve_lm_config_and_has_lm_embeddings_lazy_import() -> None:
    """resolve_lm_config lives in config.py (re-exported in equivariant.py) and powers has_lm_embeddings."""
    import diffdock_mlx.config as cfg_mod
    import diffdock_mlx.nn.equivariant as eq_mod

    assert "resolve_lm_config" in cfg_mod.__all__
    assert "resolve_lm_config" in eq_mod.__all__
    assert eq_mod.resolve_lm_config is cfg_mod.resolve_lm_config

    assert ModelConfig().has_lm_embeddings is False
    assert ModelConfig.from_dict({"esm_embeddings_path": "dummy.pt"}).has_lm_embeddings is True
    assert (
        ModelConfig.from_dict({"esm_embeddings_model": "esm2_t33_650M_UR50D"}).has_lm_embeddings
        is True
    )
    assert (
        ModelConfig.from_dict(
            {"lm_embedding_type": False, "esm_embeddings_path": "dummy.pt"}
        ).has_lm_embeddings
        is False
    )
    assert (
        ModelConfig.from_dict(
            {"no_aminoacid_identities": True, "esm_embeddings_path": "dummy.pt"}
        ).has_lm_embeddings
        is False
    )
    assert ModelConfig(no_aminoacid_identities=True, lm_embedding_type="esm").has_lm_embeddings is False
    assert ModelConfig(lm_embedding_type=False, esm_embeddings_path="dummy.pt").has_lm_embeddings is False
    assert (
        ModelConfig.from_dict({"lm_embedding_type": "esm", "lm_embedding_dim": 0}).has_lm_embeddings
        is False
    )
    assert ModelConfig.from_dict({"lm_embedding_dim": 8}).has_lm_embeddings is True

    # Lazy-import purity: importing diffdock_mlx.config & resolving LM config loads zero heavy deps
    proc = subprocess.run(
        [
            sys.executable,
            "-c",
            (
                "import sys; "
                "from diffdock_mlx.config import ModelConfig, resolve_lm_config; "
                "assert resolve_lm_config({'lm_embedding_type': False, 'esm_embeddings_path': 'x'}) == (None, 0); "
                "assert ModelConfig.from_dict({'lm_embedding_type': False, 'esm_embeddings_path': 'x'}).has_lm_embeddings is False; "
                "forbidden = ('mlx', 'torch', 'e3nn_mlx', 'rdkit', 'scipy', 'vina_metal', 'meeko', 'pandas', 'posebusters', 'prody'); "
                "loaded = [m for m in sys.modules if any(m == p or m.startswith(p + '.') for p in forbidden)]; "
                "assert not loaded, f'Eagerly imported forbidden modules: {loaded}'"
            ),
        ],
        check=False,
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0, f"Lazy import check failed:\n{proc.stderr}"


def test_config_yaml_rank_by_vina_float_validation_compat_and_extra_warning(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Validate YAML rank_by='vina' auto-enable, finite float guards, compat keys, and extra warnings."""
    import diffdock_mlx.config as cfg_mod

    # 1. Latent Phase C0: bundled vina_score=False + YAML rank_by='vina' auto-enables vina_score=True
    real_bundled = cfg_mod.load_bundled_default_inference_args()
    linux_like_bundled = {**real_bundled, "vina_score": False}
    yaml_rank_vina = tmp_path / "rank_vina.yaml"
    yaml_rank_vina.write_text("rank_by: vina\n", encoding="utf-8")
    yaml_conflict = tmp_path / "rank_vina_conflict.yaml"
    yaml_conflict.write_text("rank_by: vina\nvina_score: false\n", encoding="utf-8")

    with monkeypatch.context() as mp:
        mp.setattr(cfg_mod, "load_bundled_default_inference_args", lambda: dict(linux_like_bundled))
        cfg_auto = load_inference_config(config_path=yaml_rank_vina)
        assert cfg_auto.rank_by == "vina" and cfg_auto.vina_score is True

        # CLI overriding rank_by back to 'confidence' does NOT spuriously flip vina_score=True
        cfg_cli_conf = load_inference_config(
            config_path=yaml_rank_vina,
            cli_overrides={"rank_by": "confidence"},
        )
        assert cfg_cli_conf.rank_by == "confidence" and cfg_cli_conf.vina_score is False

        # Explicit YAML or CLI vina_score=False still fails loudly
        with pytest.raises(ValueError, match="rank_by='vina' requires vina_score=True"):
            load_inference_config(config_path=yaml_conflict)
        with pytest.raises(ValueError, match="rank_by='vina' requires vina_score=True"):
            load_inference_config(config_path=yaml_rank_vina, cli_overrides={"vina_score": False})

    # 2. Reject bool and non-finite NaN/Inf across ALL _FLOAT_INFERENCE_FIELDS; coerce strings/ints
    for float_key in sorted(cfg_mod._FLOAT_INFERENCE_FIELDS):
        with pytest.raises(TypeError, match=f"{float_key} must be a finite float"):
            InferenceConfig(**{float_key: True})
        with pytest.raises(TypeError, match=f"{float_key} must be a finite float"):
            load_inference_config(cli_overrides={float_key: False})
        for bad_val in (float("nan"), float("inf"), float("-inf"), "nan", "inf", "-inf"):
            with pytest.raises(ValueError, match=f"{float_key} must be a finite number"):
                InferenceConfig(**{float_key: bad_val})
            with pytest.raises(ValueError, match=f"{float_key} must be a finite number"):
                load_inference_config(cli_overrides={float_key: bad_val})

    cfg_coerced = InferenceConfig(
        pocket_buffer="7.5",
        temp_sampling_tr="1.25",
        inf_sched_alpha=2,
        temp_psi_rot="0.5",
    )
    assert cfg_coerced.pocket_buffer == 7.5 and isinstance(cfg_coerced.pocket_buffer, float)
    assert cfg_coerced.temp_sampling_tr == 1.25 and isinstance(cfg_coerced.temp_sampling_tr, float)
    assert cfg_coerced.inf_sched_alpha == 2.0 and isinstance(cfg_coerced.inf_sched_alpha, float)
    assert cfg_coerced.temp_psi_rot == 0.5 and isinstance(cfg_coerced.temp_psi_rot, float)

    # 3. Upstream v1.1.3 no-op compat keys stay typed (zero warnings); unknown keys warn into cfg.extra
    with caplog.at_level(logging.WARNING, logger="diffdock_mlx.config"):
        cfg_default = load_inference_config()
    assert cfg_default.extra == {}
    assert caplog.records == []
    assert cfg_default.different_schedules is False
    assert cfg_default.limit_failures == 5
    assert cfg_default.resample_rdkit is False
    assert cfg_default.ckpt == "best_ema_inference_epoch_model.pt"
    assert cfg_default.confidence_ckpt == "best_model_epoch75.pt"

    typo_yaml = tmp_path / "typo.yaml"
    typo_yaml.write_text("poses: 4\nunknown_typo_key: 123\n", encoding="utf-8")
    caplog.clear()
    with caplog.at_level(logging.WARNING, logger="diffdock_mlx.config"):
        cfg_typo = load_inference_config(config_path=typo_yaml)
    assert cfg_typo.extra == {"unknown_typo_key": 123}
    assert any("unknown_typo_key" in rec.getMessage() for rec in caplog.records)

    # Merging known overrides preserves base.extra without re-warning; new unknown keys warn once
    caplog.clear()
    with caplog.at_level(logging.WARNING, logger="diffdock_mlx.config"):
        cfg_merged_known = merge_inference_config(cfg_typo, {"poses": 6})
    assert cfg_merged_known.poses == 6
    assert cfg_merged_known.extra == {"unknown_typo_key": 123}
    assert caplog.records == []

    caplog.clear()
    with caplog.at_level(logging.WARNING, logger="diffdock_mlx.config"):
        cfg_merged_unknown = merge_inference_config(cfg_typo, {"second_typo": "x"})
    assert cfg_merged_unknown.extra == {"unknown_typo_key": 123, "second_typo": "x"}
    assert any("second_typo" in rec.getMessage() for rec in caplog.records)


def test_validate_complex_name_control_chars_and_outer_whitespace(tmp_path: Path) -> None:
    """Reject control characters, outer whitespace, and dot variants in validate_complex_name."""
    assert validate_complex_name("lig_01-a.v2") == "lig_01-a.v2"
    assert validate_complex_name("my ligand") == "my ligand"

    for bad in (
        " foo",
        "foo ",
        "\tfoo",
        "foo\n",
        " . ",
        " .. ",
        "foo\nbar",
        "foo\rbar",
        "foo\tbar",
        "foo\x1fbar",
        "foo\x7fbar",
        "foo\x00bar",
    ):
        with pytest.raises(ValueError, match="Invalid complex_name"):
            validate_complex_name(bad)

    newline_csv = tmp_path / "newline_name.csv"
    newline_csv.write_text('name,smiles,protein_path\n"molA\ninject",CCO,/tmp/p.pdb\n', encoding="utf-8")
    with pytest.raises(ValueError, match="Invalid complex_name"):
        load_batch_csv(newline_csv)


def test_csv_writer_case_insensitive_column_collision_and_pose_filter(tmp_path: Path) -> None:
    """Disambiguate colliding user columns as input_<col> while preserving pose_filter lockstep."""
    from diffdock_mlx.io.sdf import pose_filter

    in_cols = [
        "name",
        "smiles",
        "Pose_Rank",
        "Status",
        "status",
        "input_status",
        "INPUT_STATUS_1",
    ]
    out_csv = tmp_path / "results.csv"
    mol = Chem.AddHs(Chem.MolFromSmiles("CCO"))
    assert AllChem.EmbedMolecule(mol, AllChem.ETKDGv3()) == 0
    heavy_coords = Chem.RemoveAllHs(mol).GetConformer().GetPositions().astype(np.float32)

    sdf_path = tmp_path / "molA.sdf"
    pose_results = write_poses_sdf(
        rdkit_mol=mol,
        poses=[heavy_coords, heavy_coords + 1.0],
        confidences=[0.8, -0.5],
        original_center=np.zeros(3, dtype=np.float32),
        sdf_path=sdf_path,
        mol_name="molA",
        pb_results=[PoseBustersResult(True, ""), PoseBustersResult(False, "clash")],
    )

    row_a = {
        "name": "molA",
        "smiles": "CCO",
        "Pose_Rank": "user_rank_99",
        "Status": "approved",
        "status": "active",
        "input_status": "tier1",
        "INPUT_STATUS_1": "tier2",
    }
    row_err = {
        "name": "molBad",
        "smiles": "bad",
        "Pose_Rank": "user_rank_err",
        "Status": "pending",
        "status": "draft",
        "input_status": "tier0",
        "INPUT_STATUS_1": "tierX",
    }
    # Simple collision case: Pose_Rank -> input_Pose_Rank, Status -> input_Status
    simple_csv = tmp_path / "simple_results.csv"
    with BatchResultsCSVWriter(simple_csv, ["name", "smiles", "Pose_Rank", "Status"]) as sw:
        assert sw.fieldnames == [
            "name",
            "smiles",
            "input_Pose_Rank",
            "input_Status",
            *RESULTS_SCORE_COLUMNS,
        ]
        sw.write_poses(
            {"name": "molA", "smiles": "CCO", "Pose_Rank": "r0", "Status": "approved"},
            pose_results,
        )
    with simple_csv.open("r", encoding="utf-8", newline="") as fh:
        simple_rows = list(csv.DictReader(fh))
    assert simple_rows[0]["input_Pose_Rank"] == "r0"
    assert simple_rows[0]["input_Status"] == "approved"
    assert simple_rows[0]["pose_rank"] == "1"
    assert simple_rows[0]["status"] == "ok"

    # Case-insensitive collision chain: existing input_status & INPUT_STATUS_1 force _2 / _3 suffixes
    with BatchResultsCSVWriter(out_csv, in_cols) as writer:
        assert writer.fieldnames == [
            "name",
            "smiles",
            "input_Pose_Rank",
            "input_Status_2",
            "input_status_3",
            "input_status",
            "INPUT_STATUS_1",
            *RESULTS_SCORE_COLUMNS,
        ]
        # Every output column name is unique case-insensitively
        lowered = [c.strip().lower() for c in writer.fieldnames]
        assert len(lowered) == len(set(lowered))
        writer.write_poses(row_a, pose_results)
        writer.write_error(row_err, ValueError("bad smiles"))

    with out_csv.open("r", encoding="utf-8", newline="") as fh:
        rows = list(csv.DictReader(fh))
    assert len(rows) == 3
    assert rows[0]["input_Pose_Rank"] == "user_rank_99"
    assert rows[0]["input_Status_2"] == "approved"
    assert rows[0]["input_status_3"] == "active"
    assert rows[0]["input_status"] == "tier1"
    assert rows[0]["INPUT_STATUS_1"] == "tier2"
    assert rows[0]["pose_rank"] == "1"
    assert rows[0]["status"] == "ok"
    assert rows[2]["input_Status_2"] == "pending"
    assert rows[2]["input_status_3"] == "draft"
    assert rows[2]["status"] == "error: ValueError: bad smiles"

    # pose_filter(in_csv=...) locks onto canonical pose_rank and keeps all user data verbatim
    filtered_csv = tmp_path / "filtered.csv"
    pose_filter(
        sdf_path,
        pb_valid=True,
        in_csv=out_csv,
        out_csv=filtered_csv,
    )
    with filtered_csv.open("r", encoding="utf-8", newline="") as fh:
        f_rows = list(csv.DictReader(fh))
    assert len(f_rows) == 1
    assert f_rows[0]["name"] == "molA"
    assert f_rows[0]["pose_rank"] == "1"
    assert f_rows[0]["input_Pose_Rank"] == "user_rank_99"
    assert f_rows[0]["input_Status_2"] == "approved"
    assert f_rows[0]["input_status_3"] == "active"


def test_write_poses_sdf_preopen_validation_no_partial_or_clobbered_file(tmp_path: Path) -> None:
    """Bad pose k > 0 must raise before opening/truncating SDF or writing to a shared writer."""
    mol = Chem.AddHs(Chem.MolFromSmiles("CCO"))
    assert AllChem.EmbedMolecule(mol, AllChem.ETKDGv3()) == 0
    heavy_coords = Chem.RemoveAllHs(mol).GetConformer().GetPositions().astype(np.float32)
    nan_coords = heavy_coords.copy()
    nan_coords[0, 0] = np.nan
    bad_shape_coords = np.zeros((heavy_coords.shape[0] + 1, 3), dtype=np.float32)
    center = np.zeros(3, dtype=np.float32)

    # 1. Nonexistent target file is NOT created when pose 1 has NaN or wrong shape
    missing_sdf = tmp_path / "never_created" / "bad.sdf"
    with pytest.raises(ValueError, match="Non-finite coordinates"):
        write_poses_sdf(mol, [heavy_coords, nan_coords], [1.0, 0.5], center, missing_sdf)
    assert not missing_sdf.exists()
    assert not missing_sdf.parent.exists()

    with pytest.raises(ValueError, match="does not match molecule atom count"):
        write_poses_sdf(mol, [heavy_coords, bad_shape_coords], [1.0, 0.5], center, missing_sdf)
    assert not missing_sdf.exists()

    # 2. Existing target file is NOT truncated/clobbered when pose 1 fails validation
    existing_sdf = tmp_path / "existing.sdf"
    existing_sdf.write_text("SENTINEL_CONTENT\n", encoding="utf-8")
    with pytest.raises(ValueError, match="Non-finite coordinates"):
        write_poses_sdf(mol, [heavy_coords, nan_coords], [1.0, 0.5], center, existing_sdf)
    assert existing_sdf.read_text(encoding="utf-8") == "SENTINEL_CONTENT\n"

    # 3. Shared writer receives ZERO partial records when pose 1 fails validation
    shared_sdf = tmp_path / "shared.sdf"
    shared_writer = Chem.SDWriter(str(shared_sdf))
    try:
        write_poses_sdf(
            mol, [heavy_coords], [0.9], center, shared_sdf, mol_name="good", writer=shared_writer
        )
        with pytest.raises(ValueError, match="Non-finite coordinates"):
            write_poses_sdf(
                mol,
                [heavy_coords, nan_coords],
                [1.0, 0.5],
                center,
                shared_sdf,
                mol_name="bad",
                writer=shared_writer,
            )
    finally:
        shared_writer.close()
    written = [m for m in Chem.SDMolSupplier(str(shared_sdf), removeHs=False) if m is not None]
    assert [m.GetProp("_Name") for m in written] == ["good_rank1"]


def test_posebusters_hardening_true_ligand_empty_poses_and_fallback_clones(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Validate true_ligand checks (.mol preserved), skip receptor on empty valid poses, and fresh fallback clones."""
    import diffdock_mlx.io.posebusters as pb_mod

    mol = Chem.MolFromSmiles("CCO")
    assert AllChem.EmbedMolecule(mol, AllChem.ETKDGv3()) == 0
    no_conf_mol = Chem.MolFromSmiles("CCO")

    # 1. _resolve_true_ligand preserves .mol, rejects bad extensions/types, raises FileNotFoundError
    mol_file = tmp_path / "ref.mol"
    mol_file.write_text(Chem.MolToMolBlock(mol), encoding="utf-8")
    assert pb_mod._resolve_true_ligand(mol_file) == mol_file

    bad_txt = tmp_path / "ref.txt"
    bad_txt.write_text("not a ligand", encoding="utf-8")
    with pytest.raises(ValueError, match="Unsupported reference ligand file format"):
        pb_mod._resolve_true_ligand(bad_txt)
    with pytest.raises(ValueError, match="Unsupported reference ligand file format"):
        pb_mod._resolve_true_ligand("C" * 300)
    with pytest.raises(TypeError, match="true_ligand must be a file path"):
        pb_mod._resolve_true_ligand(12345)
    with pytest.raises(FileNotFoundError, match="does not exist"):
        pb_mod._resolve_true_ligand(tmp_path / "missing.mol")

    # 2. Empty valid_copies skips load_receptor_mol and _import_posebusters completely
    load_calls = 0

    def _fail_load_rec(_path: Path | str) -> object:
        nonlocal load_calls
        load_calls += 1
        raise AssertionError("load_receptor_mol should not be called when valid_copies is empty")

    with monkeypatch.context() as mp:
        mp.setattr(pb_mod, "load_receptor_mol", _fail_load_rec)
        mp.setattr(
            pb_mod,
            "_import_posebusters",
            lambda: (_ for _ in ()).throw(AssertionError("_import_posebusters should not be called")),
        )
        empty_res = evaluate_poses_posebusters(
            [None, no_conf_mol],
            tmp_path / "nonexistent_rec.pdb",
            mode="dock",
        )
    assert load_calls == 0
    assert empty_res == [
        PoseBustersResult(pb_valid=False, pb_failed="mol_pred_loaded"),
        PoseBustersResult(pb_valid=False, pb_failed="mol_pred_loaded"),
    ]

    # 3. Per-pose fallback clones fresh Chem.Mol copies instead of reusing mutated batch copies
    class _FakeRow(dict):
        pass

    class _FakeDF:
        def __init__(self, rows: list[dict[str, bool]]) -> None:
            self._rows = rows

        def __len__(self) -> int:
            return len(self._rows)

        @property
        def iloc(self) -> list[dict[str, bool]]:
            return self._rows

    class _FakePD:
        @staticmethod
        def isna(_v: object) -> bool:
            return False

    seen_pred_ids: list[int] = []
    seen_mutated_flags: list[bool] = []
    seen_true_mutated_flags: list[bool] = []

    class _FakePB:
        def __init__(self, *, config: str, max_workers: int) -> None:
            self.config = config
            self.max_workers = max_workers

        def bust(
            self,
            *,
            mol_pred: list[Chem.Mol],
            mol_true: Chem.Mol | None = None,
            mol_cond: object = None,
            full_report: bool = False,
        ) -> _FakeDF:
            del mol_cond, full_report
            if len(mol_pred) > 1:
                for m in mol_pred:
                    seen_pred_ids.append(id(m))
                    m.SetProp("BATCH_MUTATED", "1")
                if isinstance(mol_true, Chem.Mol):
                    mol_true.SetProp("TRUE_MUTATED", "1")
                raise RuntimeError("synthetic batch failure")
            m0 = mol_pred[0]
            seen_mutated_flags.append(m0.HasProp("BATCH_MUTATED"))
            if isinstance(mol_true, Chem.Mol):
                seen_true_mutated_flags.append(mol_true.HasProp("TRUE_MUTATED"))
            return _FakeDF([{"check_ok": True}])

    mol_true_in = Chem.Mol(mol)
    pose_in = [Chem.Mol(mol), Chem.Mol(mol)]
    with monkeypatch.context() as mp:
        mp.setattr(pb_mod, "_import_posebusters", lambda: (_FakePB, _FakePD))
        res = evaluate_poses_posebusters(
            pose_in,
            tmp_path / "dummy.pdb",
            mode="redock",
            receptor_mol=object(),
            true_ligand=mol_true_in,
        )
    assert res == [PoseBustersResult(True, ""), PoseBustersResult(True, "")]
    assert len(seen_pred_ids) == 2
    assert seen_mutated_flags == [False, False]
    assert seen_true_mutated_flags == [False, False]
    assert all(not m.HasProp("BATCH_MUTATED") for m in pose_in)
    assert not mol_true_in.HasProp("TRUE_MUTATED")


def test_cli_receptor_cache_key_single_drop_log_and_expanduser(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Verify receptor_cache key isolation, single-complex zero-pose drop logging, and ~ expansion."""
    import diffdock_mlx.io.posebusters as pb_mod
    from diffdock_mlx.io.sdf import pose_filter

    # 1. receptor_cache key includes no_model (blind + pocket) and score_cfg.pocket_cutoff (pocket)
    prep_calls: list[tuple[bool, float]] = []

    def _fake_prepare(
        _pdb: Path | str,
        *,
        eff_cfg: InferenceConfig,
        score_model: object,
        score_cfg: ModelConfig,
        conf_cfg: ModelConfig | None,
        **_kwargs: object,
    ) -> cli_mod._PreparedReceptor:
        del score_model, conf_cfg
        prep_calls.append((bool(eff_cfg.no_model), float(score_cfg.pocket_cutoff)))
        return cli_mod._PreparedReceptor(
            receptor=None,
            full_rec_x=None,
            rec_graph=None,
            conf_rec_graph=None,
            rec_emb_cache=None,
        )

    fake_pdb = tmp_path / "rec.pdb"
    fake_pdb.write_text("END\n", encoding="utf-8")
    ref_sdf = tmp_path / "ref.sdf"
    ref_sdf.write_text("dummy\n", encoding="utf-8")

    with monkeypatch.context() as mp:
        mp.setattr(cli_mod, "_prepare_receptor_context", _fake_prepare)
        cache: dict[object, object] = {}
        sc_5 = ModelConfig(pocket_cutoff=5.0)
        sc_8 = ModelConfig(pocket_cutoff=8.0)

        # Blind mode: no_model=False vs True must not share a cache entry
        cfg_b_false = InferenceConfig(type="blind", no_model=False, posebusters=False)
        cfg_b_true = InferenceConfig(type="blind", no_model=True, posebusters=False)
        cli_mod._get_or_prepare_receptor_context(
            fake_pdb, eff_cfg=cfg_b_false, score_model=None, score_cfg=sc_5, conf_cfg=None, receptor_cache=cache
        )
        cli_mod._get_or_prepare_receptor_context(
            fake_pdb, eff_cfg=cfg_b_false, score_model=None, score_cfg=sc_5, conf_cfg=None, receptor_cache=cache
        )
        cli_mod._get_or_prepare_receptor_context(
            fake_pdb, eff_cfg=cfg_b_true, score_model=None, score_cfg=sc_5, conf_cfg=None, receptor_cache=cache
        )
        assert prep_calls == [(False, 5.0), (True, 5.0)]

        # Pocket mode: pocket_cutoff and no_model must both isolate cache entries
        prep_calls.clear()
        cfg_p_false = InferenceConfig(
            type="pocket", ref_ligand=str(ref_sdf), no_model=False, posebusters=False
        )
        cfg_p_true = InferenceConfig(
            type="pocket", ref_ligand=str(ref_sdf), no_model=True, posebusters=False
        )
        cli_mod._get_or_prepare_receptor_context(
            fake_pdb, eff_cfg=cfg_p_false, score_model=None, score_cfg=sc_5, conf_cfg=None, receptor_cache=cache
        )
        cli_mod._get_or_prepare_receptor_context(
            fake_pdb, eff_cfg=cfg_p_false, score_model=None, score_cfg=sc_5, conf_cfg=None, receptor_cache=cache
        )
        cli_mod._get_or_prepare_receptor_context(
            fake_pdb, eff_cfg=cfg_p_false, score_model=None, score_cfg=sc_8, conf_cfg=None, receptor_cache=cache
        )
        cli_mod._get_or_prepare_receptor_context(
            fake_pdb, eff_cfg=cfg_p_true, score_model=None, score_cfg=sc_8, conf_cfg=None, receptor_cache=cache
        )
        assert prep_calls == [(False, 5.0), (False, 8.0), (True, 8.0)]

    # 2. Single-complex run_inference logs INFO when pb_filter="drop" drops all poses
    cfg_drop = InferenceConfig(
        protein_path=str(fake_pdb),
        ligand="CCO",
        complex_name="drop_test",
        out_dir=str(tmp_path / "drop_out"),
        poses=4,
        posebusters=True,
        pb_mode="dock_fast",
        pb_filter="drop",
    )
    caplog.clear()
    with monkeypatch.context() as mp, caplog.at_level(logging.INFO, logger="diffdock_mlx.cli"):
        mp.setattr(cli_mod, "_ensure_models", lambda *_a, **_kw: (object(), ModelConfig(), None, None))
        mp.setattr(cli_mod, "_dock_complex_detailed", lambda *_a, **_kw: [])
        out = cli_mod.run_inference(cfg_drop)
    assert out == {"drop_test": []}
    assert any(
        "Docked drop_test: 0/4 poses passed PoseBusters (dock_fast); no SDF records written"
        in rec.getMessage()
        for rec in caplog.records
    )

    # 3. Consistent .expanduser() across config, cli, sdf, posebusters, and vina
    fake_home = tmp_path / "fake_home"
    fake_home.mkdir()
    (fake_home / "inf.yaml").write_text("poses: 3\n", encoding="utf-8")
    (fake_home / "model_parameters.yml").write_text("ns: 16\nnv: 4\n", encoding="utf-8")
    mol = Chem.AddHs(Chem.MolFromSmiles("CCO"))
    assert AllChem.EmbedMolecule(mol, AllChem.ETKDGv3()) == 0
    heavy = Chem.RemoveAllHs(mol)
    heavy_coords = heavy.GetConformer().GetPositions().astype(np.float32)
    (fake_home / "lig.mol").write_text(Chem.MolToMolBlock(heavy), encoding="utf-8")
    w = Chem.SDWriter(str(fake_home / "lig.sdf"))
    w.write(heavy)
    w.close()
    (fake_home / "rec.pdb").write_text(Chem.MolToPDBBlock(heavy), encoding="utf-8")
    (fake_home / "batch.csv").write_text("name,smiles\nmol1,CCO\n", encoding="utf-8")

    with monkeypatch.context() as mp:
        mp.setenv("HOME", str(fake_home))

        assert load_inference_config(config_path="~/inf.yaml").poses == 3
        assert load_model_config("~/model_parameters.yml").ns == 16
        assert ModelConfig.from_yaml("~/model_parameters.yml").nv == 4
        assert load_model_config("~").ns == 16

        entries, cols = load_batch_csv("~/batch.csv", default_protein_path="~/rec.pdb")
        assert len(entries) == 1 and cols == ["name", "smiles"]

        sdf_res = write_poses_sdf(
            mol,
            [heavy_coords],
            [0.5],
            np.zeros(3, dtype=np.float32),
            "~/out/mol1.sdf",
            mol_name="mol1",
            pb_results=[PoseBustersResult(True, "")],
        )
        assert (fake_home / "out" / "mol1.sdf").is_file()
        assert sdf_res[0].sdf_path == fake_home / "out" / "mol1.sdf"

        with BatchResultsCSVWriter("~/out/results.csv", ["name", "smiles"]) as cw:
            cw.write_poses({"name": "mol1", "smiles": "CCO"}, sdf_res)
        assert (fake_home / "out" / "results.csv").is_file()

        pose_filter(
            "~/out",
            out_sdf="~/out/filtered.sdf",
            pb_valid=True,
            in_csv="~/out/results.csv",
            out_csv="~/out/filtered.csv",
        )
        assert (fake_home / "out" / "filtered.sdf").is_file()
        assert (fake_home / "out" / "filtered.csv").is_file()

        assert cli_mod._resolve_redock_ligand_file("~/lig.sdf") == fake_home / "lig.sdf"
        assert pb_mod._resolve_true_ligand("~/lig.mol") == fake_home / "lig.mol"
        rec_mol = load_receptor_mol("~/rec.pdb")
        assert rec_mol.GetProp("_Path") == str(fake_home / "rec.pdb")

        # VinaMetal expands ~ before receptor preparation (verified via warning path without GPU)
        import diffdock_mlx.io.vina as vina_mod

        mp.setattr(
            vina_mod,
            "_import_vina_metal",
            lambda: (object, object, object, object, object, object),
        )
        with pytest.warns(RuntimeWarning, match=str(fake_home / "missing_rec.pdb")):
            assert score_poses_vinametal(
                "~/missing_rec.pdb",
                mol,
                [heavy_coords],
                np.zeros(3, dtype=np.float32),
            ) == [None]


def test_unified_override_score_norm_and_torus_rename(tmp_path: Path) -> None:
    """Verify strict unified override_score_norm across sampler & pocket_score_model plus torus rename."""
    from diffdock_mlx.diffusion import sampler as sampler_mod
    from diffdock_mlx.nn import pocket_score_model as pocket_mod

    parse_fn = sampler_mod.parse_score_norm_override
    assert pocket_mod.ScoreNormOverride == sampler_mod.ScoreNormOverride
    assert pocket_mod._parse_score_norm_override is parse_fn

    # 1. torus.ScoreNormOverride renamed cleanly to TorusScoreNormOverride; context manager intact
    assert "TorusScoreNormOverride" in torus.__all__
    assert "ScoreNormOverride" not in torus.__all__
    assert not hasattr(torus, "ScoreNormOverride")
    tor_dir = tmp_path / "torus_override_ctx"
    base_tor = float(torus.score_norm(0.5, cache_dir=tor_dir))
    with torus.override_score_norm(42.5):
        assert np.isclose(float(torus.score_norm(0.5, cache_dir=tor_dir)), 42.5)
    assert np.isclose(float(torus.score_norm(0.5, cache_dir=tor_dir)), base_tor)

    # 2. None, Mapping aliases, 0-D and 1-D np.ndarray in single-step (pocket_score_model) & multi-step
    assert parse_fn(None) == (None, None)
    assert parse_fn({"so3": 2.5, "torus": 3.5}) == (2.5, 3.5)
    assert parse_fn({"rot": np.int64(4), "tor": np.float32(1.5)}) == (4.0, 1.5)
    assert parse_fn({"so3_score_norm": np.array(2.25), "torus_score_norm": np.array([3.25])}) == (
        2.25,
        3.25,
    )
    assert parse_fn({"so3": None, "torus": np.array([5.5])}) == (None, 5.5)

    # pocket_score_model._resolve_pocket_score_norms accepts 0-D / length-1 1-D ndarray and callable
    assert pocket_mod._resolve_pocket_score_norms(
        0.5,
        0.4,
        so3_score_norm=1.0,
        torus_score_norm=2.0,
        override_score_norm={"so3": np.array(7.5), "torus": np.array([8.5])},
    ) == (7.5, 8.5)
    assert pocket_mod._resolve_pocket_score_norms(
        0.5,
        0.4,
        so3_score_norm=1.0,
        torus_score_norm=2.0,
        override_score_norm=lambda step_idx, rot_s, tor_s: {
            "so3": float(rot_s or 0.0) * 10.0 + step_idx,
            "torus": float(tor_s or 0.0) * 20.0,
        },
    ) == (5.0, 8.0)

    # Multi-step Mapping with 1-D array (matches test_pocket_docking.py {"torus": arr}) & 0-D scalar
    tor_arr = np.array([11.0, 22.0], dtype=np.float64)
    assert parse_fn(
        {"so3": np.array(1.5), "torus": tor_arr}, step_idx=0, actual_steps=2
    ) == (1.5, 11.0)
    assert parse_fn(
        {"so3": np.array(1.5), "torus": tor_arr}, step_idx=1, actual_steps=2
    ) == (1.5, 22.0)
    assert parse_fn({"so3": [1.0, None]}, step_idx=1, actual_steps=2) == (None, None)

    # 3. Eliminate actual_steps == 2 ambiguity: per-step Mapping sequence (list & tuple) works cleanly,
    #    while bare positional 2-sequences / bare scalars / bare arrays are rejected with TypeError
    per_step_list = [{"so3": 1.25, "torus": 2.25}, {"torus": np.array(3.25)}]
    assert parse_fn(per_step_list, step_idx=0, actual_steps=2) == (1.25, 2.25)
    assert parse_fn(per_step_list, step_idx=1, actual_steps=2) == (None, 3.25)
    per_step_tuple = ({"rot": np.array([4.0])}, None)
    assert parse_fn(per_step_tuple, step_idx=0, actual_steps=2) == (4.0, None)
    assert parse_fn(per_step_tuple, step_idx=1, actual_steps=2) == (None, None)

    for ambiguous in ((1.0, 2.0), [1.0, 2.0], 1.5, np.array(1.5), np.array([1.0, 2.0]), True):
        with pytest.raises(TypeError):
            parse_fn(ambiguous, step_idx=0, actual_steps=2)  # type: ignore[arg-type]
        with pytest.raises(TypeError):
            parse_fn(ambiguous)  # type: ignore[arg-type]

    # Callable returning None or Mapping works; returning bare tuple/scalar/bool is rejected
    assert parse_fn(lambda _i, _r, _t: None, step_idx=0, actual_steps=2) == (None, None)
    assert parse_fn(
        lambda i, r, t: {"so3": (r or 0.0) + i, "torus": (t or 0.0) * 2.0},
        step_idx=1,
        actual_steps=2,
        rot_sigma=0.5,
        tor_sigma=0.25,
    ) == (1.5, 0.5)
    with pytest.raises(TypeError, match="Mapping or None"):
        parse_fn(lambda _i, _r, _t: (1.0, 2.0), step_idx=0, actual_steps=2)  # type: ignore[arg-type,return-value]

    # 4. Nested bool values rejected everywhere (Mapping, ndarray, Sequence, per-step Sequence, callable)
    for bad_bool in (
        {"so3": True},
        {"torus": False},
        {"so3": np.bool_(True)},
        {"so3": np.array(True)},
        {"so3": np.array([True])},
        {"so3": [True]},
        {"so3": [np.array(False)]},
        lambda _i, _r, _t: {"torus": True},
    ):
        with pytest.raises(TypeError, match="bool"):
            parse_fn(bad_bool)  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="bool"):
        parse_fn({"so3": [1.0, True]}, step_idx=0, actual_steps=2)  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="bool"):
        parse_fn([{"so3": True}, {"so3": 2.0}], step_idx=0, actual_steps=2)  # type: ignore[arg-type]

    # 5. Unknown/conflicting keys, length/shape mismatches, non-finite values, bad dtypes, step bounds
    with pytest.raises(ValueError, match="Unknown keys"):
        parse_fn({"unknown_key": 1.0})
    with pytest.raises(ValueError, match="Conflicting"):
        parse_fn({"so3": 1.0, "rot": 2.0})
    with pytest.raises(ValueError, match="length"):
        parse_fn({"so3": np.array([1.0, 2.0])})
    with pytest.raises(ValueError, match="length"):
        parse_fn({"so3": np.array([1.0, 2.0, 3.0])}, step_idx=0, actual_steps=2)
    with pytest.raises(ValueError, match="length"):
        parse_fn([{"so3": 1.0}], step_idx=0, actual_steps=2)
    with pytest.raises(ValueError, match="0-D or 1-D"):
        parse_fn({"so3": np.ones((1, 1))})
    with pytest.raises(ValueError, match="finite"):
        parse_fn({"so3": float("nan")})
    with pytest.raises(ValueError, match="finite"):
        parse_fn({"torus": float("inf")})
    with pytest.raises(TypeError, match="dtype"):
        parse_fn({"so3": np.array([1.0 + 2.0j])})
    with pytest.raises(ValueError, match="step_idx and actual_steps"):
        parse_fn({"so3": 1.0}, step_idx=0)
    with pytest.raises(IndexError, match="step_idx"):
        parse_fn({"so3": 1.0}, step_idx=2, actual_steps=2)


def test_sample_poses_blind_and_pocket_single_batch_parity_and_low_temp() -> None:
    """Verify sample_poses blind & pocket single/batch parity, RNG validation, and low-temp scaling."""
    from diffdock_mlx.diffusion.sampler import _compute_component_update, sample_poses
    from diffdock_mlx.featurization.graph import build_receptor_graph
    from diffdock_mlx.featurization.ligand import prepare_ligand_conformer
    from diffdock_mlx.featurization.protein import ReceptorData
    from diffdock_mlx.nn.pocket_score_model import DiffDockAllAtomScoreModel
    from diffdock_mlx.nn.score_model import DiffDockScoreModel

    # Small flexible ligand (n-butane has 1 rotatable bond) + tiny synthetic all-atom receptor
    ligand = prepare_ligand_conformer("CCCC", seed=7)
    n_rec = 6
    n_atom = 12
    rec_rng = np.random.default_rng(123)
    ca_coords = (rec_rng.standard_normal((n_rec, 3)) * 3.0).astype(np.float32)
    ca_coords -= ca_coords.mean(axis=0, keepdims=True)
    atom_to_res = np.repeat(np.arange(n_rec, dtype=np.int64), 2)
    atom_coords = ca_coords[atom_to_res] + (rec_rng.standard_normal((n_atom, 3)) * 0.8).astype(
        np.float32
    )
    res_feats = np.arange(n_rec, dtype=np.int64).reshape(n_rec, 1) % 20
    atom_feats = np.zeros((n_atom, 4), dtype=np.int64)
    esm_dim = 4
    esm_emb = (rec_rng.standard_normal((n_rec, esm_dim)) * 0.25).astype(np.float32)
    full_rec_x = np.concatenate([res_feats.astype(np.float32), esm_emb], axis=1)

    receptor_blind = ReceptorData(
        ca_coords=ca_coords,
        original_center=np.zeros((1, 3), dtype=np.float32),
        residue_features=res_feats,
        sequence="A" * n_rec,
        chain_names=["A"],
        chain_sequences=["A" * n_rec],
        chain_ids=np.zeros((n_rec,), dtype=np.int64),
        atom_coords=atom_coords,
        atom_features=atom_feats,
        atom_to_res_index=atom_to_res,
        is_pocket_cropped=False,
    )
    receptor_pocket = ReceptorData(
        ca_coords=ca_coords,
        original_center=np.zeros((1, 3), dtype=np.float32),
        residue_features=res_feats,
        sequence="A" * n_rec,
        chain_names=["A"],
        chain_sequences=["A" * n_rec],
        chain_ids=np.zeros((n_rec,), dtype=np.int64),
        atom_coords=atom_coords,
        atom_features=atom_feats,
        atom_to_res_index=atom_to_res,
        is_pocket_cropped=True,
    )

    score_cfg = ModelConfig(
        ns=8,
        nv=2,
        num_conv_layers=1,
        num_prot_emb_layers=0,
        sh_lmax=1,
        sigma_embed_dim=8,
        distance_embed_dim=8,
        cross_distance_embed_dim=8,
        max_radius=5.0,
        receptor_radius=15.0,
        c_alpha_max_neighbors=4,
        atom_radius=5.0,
        atom_max_neighbors=4,
        cross_max_distance=30.0,
        dynamic_max_cross=True,
        cross_cutoff_weight=3.0,
        cross_cutoff_bias=20.0,
        crop_beyond=25.0,
        tr_sigma_min=0.1,
        tr_sigma_max=5.0,
        rot_sigma_min=0.03,
        rot_sigma_max=1.55,
        tor_sigma_min=0.0314,
        tor_sigma_max=3.14,
        lm_embedding_type="esm",
        no_torsion=False,
    )
    rec_graph_blind = build_receptor_graph(
        receptor_blind,
        receptor_radius=score_cfg.receptor_radius,
        c_alpha_max_neighbors=score_cfg.c_alpha_max_neighbors,
        atom_radius=score_cfg.atom_radius,
        atom_max_neighbors=score_cfg.atom_max_neighbors,
    )
    rec_graph_pocket = build_receptor_graph(
        receptor_pocket,
        receptor_radius=score_cfg.receptor_radius,
        c_alpha_max_neighbors=score_cfg.c_alpha_max_neighbors,
        atom_radius=score_cfg.atom_radius,
        atom_max_neighbors=score_cfg.atom_max_neighbors,
    )

    mx.random.seed(11)
    blind_model = DiffDockScoreModel(
        ns=8,
        nv=2,
        num_conv_layers=1,
        num_prot_emb_layers=0,
        sh_lmax=1,
        sigma_embed_dim=8,
        distance_embed_dim=8,
        cross_distance_embed_dim=8,
        lig_max_radius=5.0,
        rec_max_radius=15.0,
        cross_max_distance=30.0,
        lm_embedding_dim=esm_dim,
        dropout=0.0,
    )
    blind_model.eval()
    rec_cache = blind_model.maybe_precompute_receptor(
        full_rec_x, receptor_blind.ca_coords, rec_graph_blind.rec_edge_index
    )

    mx.random.seed(19)
    pocket_model = DiffDockAllAtomScoreModel(
        ns=8,
        nv=2,
        num_conv_layers=1,
        sh_lmax=1,
        sigma_embed_dim=8,
        distance_embed_dim=8,
        cross_distance_embed_dim=8,
        lig_max_radius=5.0,
        rec_max_radius=15.0,
        cross_max_distance=30.0,
        lm_embedding_type="esm",
        lm_embedding_dim=esm_dim,
        dropout=0.0,
        use_old_atom_encoder=False,
    )
    pocket_model.eval()

    init_poses = [
        (ligand.pos + np.array([[0.3 * i, -0.2 * i, 0.1 * i]], dtype=np.float32))
        for i in range(3)
    ]
    per_step_ov = [{"so3": 2.0, "torus": 3.0}, {"so3": 4.0, "torus": 5.0}]

    # 1. Blind single (batch_size=1) vs batched (batch_size=2) parity, both with and without rec_cache
    for cache_obj in (None, rec_cache):
        cfg_b1 = InferenceConfig(
            type="blind", poses=3, batch_size=1, inference_steps=2, actual_steps=2, ode=True
        )
        cfg_b2 = InferenceConfig(
            type="blind", poses=3, batch_size=2, inference_steps=2, actual_steps=2, ode=True
        )
        poses_b1, traj_b1 = sample_poses(
            blind_model,
            score_cfg,
            ligand,
            receptor_blind,
            rec_graph_blind,
            full_rec_x=full_rec_x,
            cfg=cfg_b1,
            seed=99,
            rec_emb_cache=cache_obj,
            initial_poses=init_poses,
            override_score_norm=per_step_ov,
            use_compiled=False,
            return_trajectory=True,
        )
        poses_b2, traj_b2 = sample_poses(
            blind_model,
            score_cfg,
            ligand,
            receptor_blind,
            rec_graph_blind,
            full_rec_x=full_rec_x,
            cfg=cfg_b2,
            seed=99,
            rec_emb_cache=cache_obj,
            initial_poses=init_poses,
            override_score_norm=per_step_ov,
            use_compiled=False,
            return_trajectory=True,
        )
        assert len(poses_b1) == len(poses_b2) == 3
        assert len(traj_b1) == len(traj_b2) == 3
        for p1, p2 in zip(poses_b1, poses_b2, strict=True):
            assert np.allclose(p1, p2, atol=1e-4, rtol=1e-4)

    # 2. Pocket single (batch_size=1) vs batched (batch_size=2) parity (also tests callable override)
    cfg_p1 = InferenceConfig(
        type="pocket", poses=3, batch_size=1, inference_steps=2, actual_steps=2, ode=True
    )
    cfg_p2 = InferenceConfig(
        type="pocket", poses=3, batch_size=2, inference_steps=2, actual_steps=2, ode=True
    )
    def _callable_ov(
        step_idx: int, _rot_s: float | None, _tor_s: float | None
    ) -> dict[str, float]:
        return {"so3": 2.0 + step_idx, "torus": 3.0 + step_idx}

    poses_p1, traj_p1 = sample_poses(
        pocket_model,
        score_cfg,
        ligand,
        receptor_pocket,
        rec_graph_pocket,
        full_rec_x=full_rec_x,
        cfg=cfg_p1,
        seed=99,
        initial_poses=init_poses,
        override_score_norm=_callable_ov,
        use_compiled=False,
        return_trajectory=True,
    )
    poses_p2, traj_p2 = sample_poses(
        pocket_model,
        score_cfg,
        ligand,
        receptor_pocket,
        rec_graph_pocket,
        full_rec_x=full_rec_x,
        cfg=cfg_p2,
        seed=99,
        initial_poses=init_poses,
        override_score_norm=_callable_ov,
        use_compiled=False,
        return_trajectory=True,
    )
    assert len(poses_p1) == len(poses_p2) == 3
    assert len(traj_p1) == len(traj_p2) == 3
    for p1, p2 in zip(poses_p1, poses_p2, strict=True):
        assert np.allclose(p1, p2, atol=1e-4, rtol=1e-4)

    # 2b. pocket_score_model forward & compiled_forward accept 0-D / 1-D ndarray & callable overrides
    from diffdock_mlx.featurization.graph import build_all_atom_score_graph
    from diffdock_mlx.nn.pocket_score_model import prepare_all_atom_score_inputs_from_graph

    g_p = build_all_atom_score_graph(
        ligand=ligand,
        receptor=receptor_pocket,
        receptor_graph=rec_graph_pocket,
        lig_pos=init_poses[0],
        tr_sigma=1.0,
        lig_max_radius=5.0,
    )
    inp_p = prepare_all_atom_score_inputs_from_graph(
        g_p,
        ligand,
        t_tr=0.5,
        tr_sigma=1.0,
        rot_sigma=0.5,
        tor_sigma=0.4,
        override_score_norm={"so3": np.array(2.5), "torus": np.array([3.5])},
        full_rec_x=full_rec_x,
    )
    assert inp_p.so3_score_norm == 2.5 and inp_p.torus_score_norm == 3.5
    out_arr = pocket_model(
        inp_p, override_score_norm={"so3": np.array([4.0]), "torus": np.array(5.0)}
    )
    out_cb = pocket_model.compiled_forward(
        inp_p, override_score_norm=lambda _i, _r, _t: {"so3": 4.0, "torus": 5.0}
    )
    mx.eval(*out_arr, *out_cb)
    for a, b in zip(out_arr, out_cb, strict=True):
        assert np.allclose(np.asarray(a), np.asarray(b), atol=1e-5)

    # 3. Unified RNG length validation both with and without initial_poses
    with pytest.raises(ValueError, match="initial_poses length"):
        sample_poses(
            pocket_model,
            score_cfg,
            ligand,
            receptor_pocket,
            rec_graph_pocket,
            full_rec_x=full_rec_x,
            cfg=cfg_p1,
            initial_poses=init_poses,
            sample_rngs=[make_sample_rng(1, "x", 0)],
        )
    with pytest.raises(ValueError, match="poses"):
        sample_poses(
            pocket_model,
            score_cfg,
            ligand,
            receptor_pocket,
            rec_graph_pocket,
            full_rec_x=full_rec_x,
            cfg=cfg_p1,
            sample_rngs=[make_sample_rng(1, "x", 0)],
        )

    # 4. Hoisted sigma_data / lam low-temperature scaling matches analytical ODE & SDE formulas
    sc = np.array([0.4, -0.3, 0.2], dtype=np.float64)
    z = np.array([0.5, -0.1, 0.8], dtype=np.float64)
    sigma, s_min, s_max, g_val, dt = 1.2, 0.1, 10.0, 2.5, 0.05
    ts, tpsi, tsd = 2.5, 0.4, 0.6
    sigma_data = math.exp(tsd * math.log(s_max) + (1.0 - tsd) * math.log(s_min))
    lam = (sigma_data + sigma) / (sigma_data + sigma / ts)
    rng = make_sample_rng(5, "lt", 0)

    ode_low = _compute_component_update(
        sc,
        sigma,
        s_min,
        s_max,
        g_val,
        dt,
        ode=True,
        no_noise=True,
        temp_sampling=ts,
        temp_psi=tpsi,
        temp_sigma_data=tsd,
        rng=rng,
    )
    assert np.allclose(ode_low, 0.5 * (g_val ** 2) * dt * lam * sc, atol=1e-12, rtol=0.0)

    sde_low = _compute_component_update(
        sc,
        sigma,
        s_min,
        s_max,
        g_val,
        dt,
        ode=False,
        no_noise=False,
        temp_sampling=ts,
        temp_psi=tpsi,
        temp_sigma_data=tsd,
        rng=rng,
        z_override=z,
    )
    expected_sde = (g_val ** 2) * dt * (lam + ts * tpsi / 2.0) * sc + g_val * math.sqrt(
        dt * (1.0 + tpsi)
    ) * z
    assert np.allclose(sde_low, expected_sde, atol=1e-12, rtol=0.0)


def test_shared_diffusion_cache_helper_and_hooks(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Verify shared diffusion._cache helpers, read-only/corrupt handling, and so3/torus hooks."""
    from diffdock_mlx.diffusion import _cache

    # 1. Atomic .npy and .npz save/load + selective single-key .npz read + corrupt/shape guards
    npy_path = tmp_path / "vec.npy"
    npz_path = tmp_path / "bundle.npz"
    arr_a = np.linspace(1.0, 5.0, 5, dtype=np.float64)
    arr_b = np.arange(6, dtype=np.float64).reshape(2, 3)

    assert _cache.save_npy_atomic(npy_path, arr_a) is True
    assert _cache.save_npz_atomic(npz_path, a=arr_a, b=arr_b) is True
    loaded_npy = _cache.load_npy_1d(npy_path, 5)
    assert loaded_npy is not None and np.array_equal(loaded_npy, arr_a)
    assert _cache.load_npy_1d(npy_path, 4) is None

    loaded_partial = _cache.load_npz_arrays(npz_path, {"a": (5,)})
    assert loaded_partial is not None and list(loaded_partial.keys()) == ["a"]
    assert np.array_equal(loaded_partial["a"], arr_a)
    assert _cache.load_npz_arrays(npz_path, {"a": (5,), "b": (3, 2)}) is None
    assert _cache.load_npz_arrays(npz_path, {"missing": (5,)}) is None

    # Writer raising non-OSError cleans up temp file and propagates exception
    fail_path = tmp_path / "fail.npy"
    with pytest.raises(RuntimeError, match="boom"):
        _cache.atomic_write(
            fail_path,
            lambda _tmp: (_ for _ in ()).throw(RuntimeError("boom")),
            suffix=".npy",
        )
    assert not fail_path.exists()
    assert not list(tmp_path.glob(".fail.*.npy"))

    # 2. Patched so3.DEFAULT_TABLES_CACHE_DIR is honored by both so3 and torus resolvers
    custom_dir = tmp_path / "patched_default"
    with monkeypatch.context() as mp:
        mp.setattr(so3, "DEFAULT_TABLES_CACHE_DIR", custom_dir)
        assert so3._resolve_tables_cache_dir(None) == custom_dir
        assert torus._resolve_cache_dir(None) == custom_dir

    # 3. Module constants & test hooks preserved intact on so3 and torus
    assert so3.N_EPS == 2000 and so3.POCKET_N_EPS == 1000 and so3.POCKET_X_N == 2000
    assert torus.SIGMA_N == 5000
    assert isinstance(so3._CACHED_TABLES, dict)
    assert isinstance(so3._CACHED_EXP_SCORE_NORMS, dict)
    assert callable(so3._compute_so3_tables)


def test_diffusion_lazy_import_zero_scipy_mlx_torch_and_all_exports() -> None:
    """PEP 562 diffusion/__init__.py & so3/torus/_cache load zero scipy/mlx/torch and export all."""
    import diffdock_mlx.diffusion as diff_pkg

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

    # 1. import diffdock_mlx.diffusion loads zero scipy, mlx, torch, or diffusion submodules
    _run_py(
        "import sys; "
        "import diffdock_mlx.diffusion as d; "
        "prefixes = ('scipy', 'mlx', 'torch'); "
        "bad = [m for m in sys.modules if any(m == p or m.startswith(p + '.') for p in prefixes)]; "
        "bad_sub = [m for m in ('diffdock_mlx.diffusion.sampler', 'diffdock_mlx.diffusion.schedules', "
        "'diffdock_mlx.diffusion.so3', 'diffdock_mlx.diffusion.torus', "
        "'diffdock_mlx.diffusion._cache') if m in sys.modules]; "
        "assert not bad and not bad_sub, f'Unexpected eager imports: {bad + bad_sub}'; "
        "assert 'sample_poses' in d.__all__ and 'VALID_ROT_G_MODES' in d.__all__; "
        "assert set(d.__all__) == set(d._LAZY_EXPORTS.keys())"
    )

    # 2. import diffdock_mlx.diffusion.so3 / torus / _cache loads zero scipy, mlx, or torch
    _run_py(
        "import sys; "
        "import diffdock_mlx.diffusion.so3; "
        "import diffdock_mlx.diffusion.torus; "
        "import diffdock_mlx.diffusion._cache; "
        "prefixes = ('scipy', 'scipy.stats', 'scipy.spatial', 'mlx', 'torch'); "
        "bad = [m for m in sys.modules if any(m == p or m.startswith(p + '.') for p in prefixes)]; "
        "assert not bad, f'Unexpected eager imports on so3/torus/_cache: {bad}'"
    )

    # 3. Every symbol in diffusion.__all__ resolves cleanly (including sample_poses & VALID_ROT_G_MODES)
    assert set(diff_pkg.__all__) == set(diff_pkg._LAZY_EXPORTS.keys())
    assert set(diff_pkg.__all__).issubset(set(dir(diff_pkg)))
    assert "sample_poses" in diff_pkg.__all__
    assert "VALID_ROT_G_MODES" in diff_pkg.__all__
    for sym in diff_pkg.__all__:
        assert getattr(diff_pkg, sym) is not None
    assert diff_pkg.VALID_ROT_G_MODES == ("diffdock_l", "rldiff", "diffdock_pocket")
    assert callable(diff_pkg.sample_poses)

    # Submodule `from diffdock_mlx.diffusion import so3, torus` works and unknown raises AttributeError
    _run_py(
        "from diffdock_mlx.diffusion import sample_poses, VALID_ROT_G_MODES, so3, torus; "
        "assert callable(sample_poses) and len(VALID_ROT_G_MODES) == 3; "
        "assert hasattr(so3, 'score_norm') and hasattr(torus, 'override_score_norm')"
    )
    with pytest.raises(AttributeError):
        _ = diff_pkg.__nonexistent_diffusion_symbol__


def test_pose_filter_detailed_lazy_allocation_and_verbatim_outputs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """_pose_filter_detailed lazily allocates kept_mols/keys/rows while preserving verbatim outputs."""
    import gc
    import weakref

    import diffdock_mlx.io.sdf as sdf_mod
    from diffdock_mlx.io.sdf import (
        POSE_FILTER_COLUMNS,
        _build_col_map,
        _pose_filter_detailed,
        _validate_optional_finite_float,
    )

    # 1. Build multi-pose SDF with intentionally non-canonical raw float strings to verify verbatim CSV
    m_a1 = _make_tagged_sdf_mol(
        "CCO",
        1.0,
        "molA_rank1",
        {
            "MOL_NAME": "molA",
            "POSE_RANK": "1",
            "DIFFDOCK_CONFIDENCE": "1.2",
            "VINA_AFFINITY": "-7.12345",
            "VINA_INTER": "-7.50000",
            "VINA_INTRA": "0.37655",
            "PB_VALID": "true",
            "PB_FAILED": "",
        },
    )
    m_a2 = _make_tagged_sdf_mol(
        "CCO",
        2.0,
        "molA_rank2",
        {
            "MOL_NAME": "molA",
            "POSE_RANK": "2",
            "DIFFDOCK_CONFIDENCE": "0.500000",
            "VINA_AFFINITY": "-6.5",
            "VINA_INTER": "-6.8",
            "VINA_INTRA": "0.3",
            "PB_VALID": "True",
            "PB_FAILED": "",
        },
    )
    m_a3_drop = _make_tagged_sdf_mol(
        "CCO",
        3.0,
        "molA_rank3",
        {
            "MOL_NAME": "molA",
            "POSE_RANK": "3",
            "DIFFDOCK_CONFIDENCE": "2.0",
            "VINA_AFFINITY": "-9.0",
            "PB_VALID": "False",
            "PB_FAILED": "internal_energy",
        },
    )
    m_b1 = _make_tagged_sdf_mol(
        "CC(=O)O",
        4.0,
        "molB_rank1",
        {
            "MOL_NAME": "molB",
            "POSE_RANK": "1",
            "DIFFDOCK_CONFIDENCE": "-0.25",
            "VINA_AFFINITY": "-8.01",
            "VINA_INTER": "-8.21",
            "VINA_INTRA": "0.20",
            "PB_VALID": "True",
            "PB_FAILED": "",
        },
    )
    m_c1 = _make_tagged_sdf_mol(
        "CCC",
        5.0,
        "molC_rank1",
        {
            "MOL_NAME": "molC",
            "POSE_RANK": "1",
            "DIFFDOCK_CONFIDENCE": "0.75",
            "VINA_AFFINITY": "-7.7",
            "VINA_INTER": "-7.9",
            "VINA_INTRA": "0.2",
            "PB_VALID": "True",
            "PB_FAILED": "",
        },
    )
    in_sdf = tmp_path / "poses.sdf"
    writer = Chem.SDWriter(str(in_sdf))
    for m in (m_a1, m_a2, m_a3_drop, m_b1, m_c1):
        writer.write(m)
    writer.close()

    in_csv = tmp_path / "results.csv"
    in_csv.write_text(
        "Name,Series,pose_rank,diffdock_confidence,status\n"
        "molA,S1,1,1.2,ok\n"
        "molA,S1,2,0.500000,ok\n"
        "molA,S1,3,2.0,ok\n"
        "molB,S2,1,-0.25,ok\n"
        "molC,S3,1,0.75,ok\n",
        encoding="utf-8",
    )

    # 2. Verify out_sdf=None, in_csv=None, out_csv=None, _build_table=False does NOT retain mols
    #    in kept_mols and skips unused rank/float tag parsing.
    class _TrackedMolProxy:
        def __init__(self, inner: Chem.Mol) -> None:
            self._inner = inner

        def HasProp(self, key: str) -> bool:
            return bool(self._inner.HasProp(key))

        def GetProp(self, key: str) -> str:
            return str(self._inner.GetProp(key))

    orig_supplier = sdf_mod.Chem.SDMolSupplier
    orig_rank = sdf_mod._extract_pose_rank
    orig_float = sdf_mod._parse_finite_float_prop
    orig_norm_rank = sdf_mod._normalize_rank_key

    refs: list[weakref.ref[_TrackedMolProxy]] = []
    peak_live = 0

    def _tracking_supplier(path: str, **kwargs: object) -> object:
        nonlocal peak_live
        for real_mol in orig_supplier(path, **kwargs):
            if real_mol is None:
                continue
            proxy = _TrackedMolProxy(real_mol)
            refs.append(weakref.ref(proxy))
            live_now = sum(1 for r in refs if r() is not None)
            peak_live = max(peak_live, live_now)
            yield proxy

    rank_calls = 0
    float_calls = 0
    norm_calls = 0

    def _spy_rank(mol: Chem.Mol) -> tuple[int | None, str]:
        nonlocal rank_calls
        rank_calls += 1
        return orig_rank(mol)

    def _spy_float(mol: Chem.Mol, prop: str) -> tuple[float | None, str]:
        nonlocal float_calls
        float_calls += 1
        return orig_float(mol, prop)

    def _spy_norm(raw: str | None) -> int | str | None:
        nonlocal norm_calls
        norm_calls += 1
        return orig_norm_rank(raw)

    with monkeypatch.context() as mp:
        mp.setattr(sdf_mod.Chem, "SDMolSupplier", _tracking_supplier)
        mp.setattr(sdf_mod, "_extract_pose_rank", _spy_rank)
        mp.setattr(sdf_mod, "_parse_finite_float_prop", _spy_float)
        mp.setattr(sdf_mod, "_normalize_rank_key", _spy_norm)
        table, kept, total, n_mols = _pose_filter_detailed(
            in_sdf,
            out_sdf=None,
            pb_valid=True,
            in_csv=None,
            out_csv=None,
            _build_table=False,
        )
    gc.collect()
    assert (table, kept, total, n_mols) == (None, 4, 5, 3)
    # 4 poses survived, yet peak live proxies stay <= 2 (previous loop binding + newly yielded),
    # proving kept_mols did not accumulate surviving RDKit molecules.
    assert peak_live <= 2
    assert all(r() is None for r in refs)
    assert rank_calls == 0
    assert float_calls == 0
    assert norm_calls == 0

    # 3. CLI dry-run with in_csv but out_csv=None & _build_table=False validates headers yet skips keys
    with monkeypatch.context() as mp:
        mp.setattr(sdf_mod, "_extract_pose_rank", _spy_rank)
        mp.setattr(sdf_mod, "_normalize_rank_key", _spy_norm)
        table_dry, kept_dry, total_dry, n_mols_dry = _pose_filter_detailed(
            in_sdf,
            out_sdf=None,
            pb_valid=True,
            in_csv=in_csv,
            out_csv=None,
            _build_table=False,
        )
    assert (table_dry, kept_dry, total_dry, n_mols_dry) == (None, 4, 5, 3)
    assert rank_calls == 0 and norm_calls == 0

    # 4. out_sdf + out_csv without in_csv preserves exact verbatim raw SDF tag strings & DataFrame
    out_sdf = tmp_path / "kept.sdf"
    out_summary_csv = tmp_path / "summary.csv"
    df_sum, kept_s, total_s, n_mols_s = _pose_filter_detailed(
        in_sdf,
        out_sdf=out_sdf,
        pb_valid=True,
        out_csv=out_summary_csv,
        _build_table=True,
    )
    assert (kept_s, total_s, n_mols_s) == (4, 5, 3)
    written = [
        m for m in Chem.SDMolSupplier(str(out_sdf), removeHs=False, sanitize=False) if m is not None
    ]
    assert [m.GetProp("_Name") for m in written] == [
        "molA_rank1",
        "molA_rank2",
        "molB_rank1",
        "molC_rank1",
    ]
    with out_summary_csv.open("r", encoding="utf-8", newline="") as fh:
        sum_rows = list(csv.DictReader(fh))
    assert sum_rows[0]["diffdock_confidence"] == "1.2"
    assert sum_rows[0]["vina_affinity"] == "-7.12345"
    assert sum_rows[0]["vina_inter"] == "-7.50000"
    assert sum_rows[0]["vina_intra"] == "0.37655"
    assert sum_rows[1]["diffdock_confidence"] == "0.500000"
    assert sum_rows[1]["vina_affinity"] == "-6.5"
    if hasattr(df_sum, "columns"):
        assert list(df_sum.columns) == list(POSE_FILTER_COLUMNS)
        assert np.isclose(float(df_sum["diffdock_confidence"].iloc[0]), 1.2)
        assert np.isclose(float(df_sum["vina_affinity"].iloc[0]), -7.12345)

    # 5. Lockstep in_csv with StringIO DataFrame path AND pandas-absent list[dict] fallback
    df_in_mem, kept_m, total_m, n_mols_m = _pose_filter_detailed(
        in_sdf,
        pb_valid=True,
        in_csv=in_csv,
        out_csv=None,
        _build_table=True,
    )
    assert (kept_m, total_m, n_mols_m) == (4, 5, 3)
    if hasattr(df_in_mem, "columns"):
        assert list(df_in_mem.columns) == ["Name", "Series", "pose_rank", "diffdock_confidence", "status"]
        assert list(df_in_mem["Series"]) == ["S1", "S1", "S2", "S3"]

    with monkeypatch.context() as mp:
        mp.setitem(sys.modules, "pandas", None)
        no_pd_records, kept_np, _, _ = _pose_filter_detailed(
            in_sdf, pb_valid=True, in_csv=None, _build_table=True
        )
        no_pd_in_rows, kept_np_in, _, _ = _pose_filter_detailed(
            in_sdf, pb_valid=True, in_csv=in_csv, _build_table=True
        )
    assert kept_np == 4 and isinstance(no_pd_records, list)
    assert no_pd_records[0]["diffdock_confidence"] == pytest.approx(1.2)
    assert kept_np_in == 4 and isinstance(no_pd_in_rows, list)
    assert [r["Series"] for r in no_pd_in_rows] == ["S1", "S1", "S2", "S3"]

    # 6. Helper edge cases (_validate_optional_finite_float & _build_col_map)
    assert _validate_optional_finite_float(None, "x") is None
    assert _validate_optional_finite_float(-1.5, "x") == -1.5
    with pytest.raises(TypeError, match="conf_cutoff.*bool"):
        _validate_optional_finite_float(True, "conf_cutoff")
    with pytest.raises(ValueError, match="vina_cutoff must be finite"):
        _validate_optional_finite_float(float("inf"), "vina_cutoff")
    assert _build_col_map([" Name ", "NAME", "Pose_Rank"]) == {
        "name": " Name ",
        "pose_rank": "Pose_Rank",
    }


def test_shared_rdkit_sdf_vina_helpers_and_prep_pose_ligand_pdbqt_str(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Shared RDKit SDF->Vina helpers stay consistent and _prep_pose_ligand_pdbqt_str avoids vina_metal."""
    from types import SimpleNamespace

    import diffdock_mlx.io.sdf as sdf_mod
    import diffdock_mlx.io.vina as vina_mod

    # 1. Shared single-source-of-truth imports (io/sdf.py -> io/vina.py) & critical hooks preserved
    assert vina_mod._build_mol_with_coords is sdf_mod._build_mol_with_coords
    assert vina_mod._prepare_pose_template_and_center is sdf_mod._prepare_pose_template_and_center
    for sym in (
        "_MAX_BATCH_BOX_EXTENT_A",
        "_import_vina_metal",
        "_prepare_receptor_pdbqt",
        "_score_batch_metal_non_cache",
        "_prep_pose_ligand_model",
        "_prep_pose_ligand_pdbqt_str",
        "_clean_receptor_pdb",
        "_ligand_active_coords",
    ):
        assert hasattr(vina_mod, sym), f"Missing compatibility hook {sym} on diffdock_mlx.io.vina"
    assert hasattr(vina_mod.Chem, "AddHs")

    # Guardrail #5: io/sdf.py must NEVER import io/vina.py at runtime (only under TYPE_CHECKING),
    # and importing diffdock_mlx.io.sdf loads zero heavy/optional runtime deps.
    import ast

    assert sdf_mod.__file__ is not None
    sdf_tree = ast.parse(
        Path(sdf_mod.__file__).read_text(encoding="utf-8"),
        filename=str(sdf_mod.__file__),
    )
    runtime_imports: list[str] = []

    def _collect_runtime_imports(node: ast.AST) -> None:
        if (
            isinstance(node, ast.If)
            and isinstance(node.test, ast.Name)
            and node.test.id == "TYPE_CHECKING"
        ):
            return
        if isinstance(node, ast.Import):
            runtime_imports.extend(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            runtime_imports.append(node.module or "")
        for child in ast.iter_child_nodes(node):
            _collect_runtime_imports(child)

    _collect_runtime_imports(sdf_tree)
    assert not any(
        mod == "diffdock_mlx.io.vina" or mod.startswith(("vina_metal", "meeko", "posebusters", "mlx", "torch"))
        for mod in runtime_imports
    ), f"Forbidden runtime import in io/sdf.py: {runtime_imports}"

    sdf_only_probe = subprocess.run(
        [
            sys.executable,
            "-c",
            (
                "import sys\n"
                "import diffdock_mlx.io.sdf\n"
                "for mod in ('vina_metal', 'meeko', 'pandas', 'posebusters', 'mlx', 'torch'):\n"
                "    assert mod not in sys.modules, f'{mod} unexpectedly imported by io.sdf'\n"
            ),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert sdf_only_probe.returncode == 0, sdf_only_probe.stderr

    # 2. _prepare_pose_template_and_center & _build_mol_with_coords parity with build_uncentered_pose_mols
    mol_with_hs = Chem.AddHs(Chem.MolFromSmiles("CCO"))
    params = AllChem.ETKDGv3()
    params.randomSeed = 42
    assert AllChem.EmbedMolecule(mol_with_hs, params) == 0
    orig_atom_count = mol_with_hs.GetNumAtoms()

    center_1d = np.array([10.0, -5.0, 2.5], dtype=np.float32)
    tmpl_noh, center_norm = sdf_mod._prepare_pose_template_and_center(
        mol_with_hs, center_1d, remove_hs=True
    )
    tmpl_with_h, _ = sdf_mod._prepare_pose_template_and_center(
        mol_with_hs, center_1d.reshape(1, 3), remove_hs=False
    )
    assert mol_with_hs.GetNumAtoms() == orig_atom_count
    assert tmpl_noh.GetNumAtoms() == 3
    assert tmpl_with_h.GetNumAtoms() == orig_atom_count
    assert center_norm.shape == (1, 3) and center_norm.dtype == np.float64

    heavy_base = np.asarray(tmpl_noh.GetConformer().GetPositions(), dtype=np.float64)
    uncentered_expected = heavy_base + center_norm
    built_direct = sdf_mod._build_mol_with_coords(
        tmpl_noh, uncentered_expected, target_label="unit_pose"
    )
    built_list = build_uncentered_pose_mols(mol_with_hs, [heavy_base], center_1d, remove_hs=True)
    np.testing.assert_allclose(
        np.asarray(built_direct.GetConformer().GetPositions(), dtype=np.float64),
        np.asarray(built_list[0].GetConformer().GetPositions(), dtype=np.float64),
        atol=1e-7,
    )
    with pytest.raises(ValueError, match="does not match molecule atom count"):
        sdf_mod._build_mol_with_coords(tmpl_noh, np.zeros((2, 3)), target_label="bad_shape")
    with pytest.raises(ValueError, match="Non-finite coordinates"):
        sdf_mod._build_mol_with_coords(
            tmpl_noh, np.full((3, 3), np.nan), target_label="bad_nan"
        )

    # 3. Unified float-formatting parity between write_poses_sdf SDF tags & BatchResultsCSVWriter CSV
    sdf_out = tmp_path / "formatted.sdf"
    csv_out = tmp_path / "formatted.csv"
    vscore = VinaScore(affinity=-7.25, inter=-7.75, intra=0.5)
    pb_res = PoseBustersResult(pb_valid=True, pb_failed="")
    pose_results = write_poses_sdf(
        mol_with_hs,
        [heavy_base],
        [0.123456],
        center_1d,
        sdf_out,
        mol_name="ligA",
        vina_scores=[vscore],
        pb_results=[pb_res],
    )
    with BatchResultsCSVWriter(csv_out, ["name"]) as csv_w:
        csv_w.write_poses({"name": "ligA"}, pose_results)
        csv_w.write_status_row({"name": "ligB"}, "skipped")
    sdf_mol = next(Chem.SDMolSupplier(str(sdf_out), removeHs=False, sanitize=False))
    with csv_out.open("r", encoding="utf-8", newline="") as fh:
        rows = list(csv.DictReader(fh))
    assert len(rows) == 2
    for key in (
        "pose_rank",
        "diffdock_confidence",
        "vina_affinity",
        "vina_inter",
        "vina_intra",
        "pb_valid",
        "pb_failed",
    ):
        assert sdf_mol.GetProp(key.upper()) == rows[0][key]
    assert rows[1]["status"] == "skipped"
    assert all(rows[1][col] == "" for col in RESULTS_SCORE_COLUMNS if col != "status")

    # 4. _prep_pose_ligand_pdbqt_str produces valid PDBQT strings without touching vina_metal
    stub_calls: list[str] = []

    class _StubPrep:
        def __init__(self, *, rigid_macrocycles: bool = True) -> None:
            assert rigid_macrocycles is True

        def prepare(self, mol_pose: Chem.Mol) -> list[Chem.Mol]:
            return [mol_pose]

    class _StubWriter:
        @staticmethod
        def write_string(_setup: Chem.Mol) -> tuple[str, bool, str]:
            return "ROOT\nATOM      1  C   UNL     1       0.000   0.000   0.000  0.00  0.00     0.000 C \nENDROOT\n", True, ""

    stub_meeko = SimpleNamespace(MoleculePreparation=_StubPrep, PDBQTWriterLegacy=_StubWriter)

    def _stub_parse(pdbqt_str: str, *, is_string: bool, name: str) -> tuple[str, str]:
        assert is_string is True
        stub_calls.append(pdbqt_str)
        return pdbqt_str, name

    with monkeypatch.context() as mp:
        mp.setitem(sys.modules, "vina_metal", None)
        pdbqt_stub = vina_mod._prep_pose_ligand_pdbqt_str(
            tmpl_noh, uncentered_expected, "pose_stub", meeko_mod=stub_meeko
        )
        parsed = vina_mod._prep_pose_ligand_model(
            tmpl_noh,
            uncentered_expected,
            "pose_stub",
            meeko_mod=stub_meeko,
            parse_ligand_pdbqt_fn=_stub_parse,
        )
    assert parsed == (pdbqt_stub, "pose_stub")
    assert stub_calls == [pdbqt_stub]

    with monkeypatch.context() as mp:
        mp.setitem(sys.modules, "meeko", None)
        with pytest.raises(RuntimeError, match="meeko is required"):
            vina_mod._prep_pose_ligand_pdbqt_str(tmpl_noh, uncentered_expected, "no_meeko")

    # Real Meeko subprocess check confirming _prep_pose_ligand_pdbqt_str works with zero vina_metal/mlx/torch
    if importlib.util.find_spec("meeko") is not None:
        real_probe = subprocess.run(
            [
                sys.executable,
                "-c",
                (
                    "import sys\n"
                    "import numpy as np\n"
                    "from rdkit import Chem\n"
                    "from rdkit.Chem import AllChem\n"
                    "from diffdock_mlx.io.vina import _prep_pose_ligand_pdbqt_str\n"
                    "for mod in ('vina_metal', 'meeko', 'pandas', 'mlx', 'torch', 'posebusters'):\n"
                    "    assert mod not in sys.modules, f'{mod} imported before _prep_pose_ligand_pdbqt_str'\n"
                    "mol = Chem.AddHs(Chem.MolFromSmiles('CCO'))\n"
                    "params = AllChem.ETKDGv3(); params.randomSeed = 42\n"
                    "assert AllChem.EmbedMolecule(mol, params) == 0\n"
                    "tmpl = Chem.RemoveAllHs(mol)\n"
                    "coords = np.asarray(tmpl.GetConformer().GetPositions(), dtype=np.float64) + np.array([5.0, -3.0, 2.0])\n"
                    "pdbqt = _prep_pose_ligand_pdbqt_str(tmpl, coords, 'pose_real')\n"
                    "assert 'ROOT' in pdbqt and 'ENDROOT' in pdbqt\n"
                    "atom_lines = [ln for ln in pdbqt.splitlines() if ln.startswith(('ATOM', 'HETATM'))]\n"
                    "assert len(atom_lines) >= 3\n"
                    "for mod in ('vina_metal', 'mlx', 'torch', 'posebusters'):\n"
                    "    assert mod not in sys.modules, f'{mod} imported by _prep_pose_ligand_pdbqt_str'\n"
                ),
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        assert real_probe.returncode == 0, real_probe.stderr


def test_config_fallback_default_inference_args_33_key_parity(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """_FALLBACK_DEFAULT_INFERENCE_ARGS matches default_inference_args.yaml (33 keys, no vina_score)."""
    import diffdock_mlx.config as cfg_mod

    yaml_path = REPO_ROOT / "diffdock_mlx" / "default_inference_args.yaml"
    yaml_defaults = yaml.safe_load(yaml_path.read_text(encoding="utf-8"))
    fallback = cfg_mod._FALLBACK_DEFAULT_INFERENCE_ARGS

    assert len(cfg_mod._DEFAULT_INFERENCE_YAML_KEYS) == 33
    assert len(fallback) == 33
    assert set(fallback.keys()) == set(yaml_defaults.keys())
    assert "vina_score" not in cfg_mod._DEFAULT_INFERENCE_YAML_KEYS
    assert "vina_score" not in fallback
    assert "vina_score" not in yaml_defaults

    for key, expected in yaml_defaults.items():
        assert fallback[key] == expected, f"Mismatch for {key}: {fallback[key]!r} != {expected!r}"

    # Verify fallback path when package resources are unavailable returns an isolated copy
    def _raise_missing(_pkg: str) -> object:
        raise FileNotFoundError("simulated missing package resource")

    with monkeypatch.context() as mp:
        mp.setattr(cfg_mod.resources, "files", _raise_missing)
        loaded_fb = load_bundled_default_inference_args()
    assert loaded_fb == fallback
    assert loaded_fb is not fallback
    loaded_fb["poses"] = 999
    assert fallback["poses"] == 10

    # Lazy import purity: config, cli, and --help load zero heavy deps
    forbidden = ("torch", "mlx", "e3nn_mlx", "vina_metal", "meeko", "pandas", "posebusters")
    for snippet in (
        "import diffdock_mlx.config",
        "import diffdock_mlx.cli",
        "import diffdock_mlx.cli as c; c.build_arg_parser().format_help()",
    ):
        probe = subprocess.run(
            [
                sys.executable,
                "-c",
                (
                    f"import sys; {snippet}; "
                    f"bad = [m for m in sys.modules if any(m == p or m.startswith(p + '.') for p in {forbidden!r})]; "
                    "assert not bad, f'Unexpected eager imports: {bad}'"
                ),
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        assert probe.returncode == 0, f"{snippet} failed:\n{probe.stderr}"


def test_cli_parser_adapter_empty_pocket_center_and_resolve_pocket_spec() -> None:
    """_parse_cli_pocket_center rejects '' with ArgumentTypeError and _resolve_pocket_spec preserves paired fields."""
    import argparse

    # 1. _parse_cli_pocket_center MUST reject empty/whitespace strings (never return None)
    for bad_center in ("", "   ", "1,2", "1,,3", "1,2,3,4", "a,b,c", "1,nan,3", "1,inf,3"):
        with pytest.raises(argparse.ArgumentTypeError):
            cli_mod._parse_cli_pocket_center(bad_center)

    assert cli_mod._parse_cli_pocket_center("-1.5, 2.25, 3") == (-1.5, 2.25, 3.0)

    parser = cli_mod.build_arg_parser()
    for argv in (["--pocket_center", ""], ["--pocket_center=   "]):
        with pytest.raises(SystemExit) as exc_info:
            parser.parse_args(argv)
        assert exc_info.value.code == 2

    # 2. _parse_cli_bool adapter delegates to config._parse_bool
    assert cli_mod._parse_cli_bool("true") is True
    assert cli_mod._parse_cli_bool("1") is True
    assert cli_mod._parse_cli_bool("yes") is True
    assert cli_mod._parse_cli_bool("FALSE") is False
    assert cli_mod._parse_cli_bool("0") is False
    assert cli_mod._parse_cli_bool("no") is False
    for bad_bool in ("", "   ", "maybe", "2"):
        with pytest.raises(argparse.ArgumentTypeError):
            cli_mod._parse_cli_bool(bad_bool)

    # 3. _resolve_pocket_spec: blank "" overrides must NOT wipe the paired shared field
    cfg_with_center = load_inference_config(
        cli_overrides={"type": "pocket", "pocket_center": "10.0,20.0,30.0"}
    )
    assert cli_mod._resolve_pocket_spec(cfg_with_center, ref_ligand="") == (
        None,
        (10.0, 20.0, 30.0),
    )
    assert cli_mod._resolve_pocket_spec(cfg_with_center, ref_ligand="   ", pocket_center="") == (
        None,
        (10.0, 20.0, 30.0),
    )
    assert cli_mod._resolve_pocket_spec(cfg_with_center, ref_ligand="row.sdf", pocket_center="") == (
        "row.sdf",
        None,
    )

    cfg_with_ref = load_inference_config(
        cli_overrides={"type": "pocket", "ref_ligand": "shared.sdf"}
    )
    assert cli_mod._resolve_pocket_spec(cfg_with_ref, pocket_center="") == ("shared.sdf", None)
    assert cli_mod._resolve_pocket_spec(cfg_with_ref, ref_ligand="", pocket_center="  ") == (
        "shared.sdf",
        None,
    )
    assert cli_mod._resolve_pocket_spec(
        cfg_with_ref, ref_ligand="", pocket_center="1.0,2.0,3.0"
    ) == (None, (1.0, 2.0, 3.0))
    assert cli_mod._resolve_pocket_spec(
        cfg_with_ref, ref_ligand="row.sdf", pocket_center=(4.0, 5.0, 6.0)
    ) == ("row.sdf", (4.0, 5.0, 6.0))
    with pytest.raises(ValueError, match="pocket_center"):
        cli_mod._resolve_pocket_spec(cfg_with_ref, pocket_center="not-a-coord")


@pytest.mark.parametrize("pb_mode", ("redock", "redock_fast"))
def test_cli_redock_preload_validation_single_and_batch_mixed_isolation(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    pb_mode: str,
) -> None:
    """Single-complex and all-bad batch redock fail fast before _ensure_models; mixed CSV isolates bad rows."""
    from diffdock_mlx.io.sdf import ComplexInput

    def _forbid_model_load(*_args: object, **_kwargs: object) -> object:
        raise AssertionError("_ensure_models must not be called when redock pre-load fails")

    # 1. Single-complex run_inference fails fast BEFORE _ensure_models on SMILES in redock modes
    cfg_single_smi = load_inference_config(
        cli_overrides={
            "protein_path": str(PDB_6MOA),
            "ligand": "CCO",
            "out_dir": str(tmp_path / f"single_{pb_mode}"),
            "posebusters": True,
            "pb_mode": pb_mode,
        }
    )
    with monkeypatch.context() as mp:
        mp.setattr(cli_mod, "_ensure_models", _forbid_model_load)
        with pytest.raises(ValueError, match="redock"):
            cli_mod.run_inference(cfg_single_smi)

    # 2. Batch _run_batch_entries fails fast BEFORE _ensure_models (and before CSV creation)
    #    when ALL rows fail redock validation
    all_bad_entries = [
        ComplexInput(
            complex_name="smi1",
            ligand="CCO",
            protein_path=str(PDB_6MOA),
            row_data={"name": "smi1", "smiles": "CCO"},
        ),
        ComplexInput(
            complex_name="smi2",
            ligand="c1ccccc1",
            protein_path=str(PDB_6MOA),
            row_data={"name": "smi2", "smiles": "c1ccccc1"},
        ),
    ]
    all_bad_csv = tmp_path / f"all_bad_{pb_mode}" / "results.csv"
    cfg_batch = load_inference_config(
        cli_overrides={
            "posebusters": True,
            "pb_mode": pb_mode,
            "out_dir": str(tmp_path / f"all_bad_{pb_mode}"),
        }
    )
    with monkeypatch.context() as mp:
        mp.setattr(cli_mod, "_ensure_models", _forbid_model_load)
        with pytest.raises(ValueError, match="redock"):
            cli_mod._run_batch_entries(
                all_bad_entries,
                ["name", "smiles"],
                cfg_batch,
                out_root=tmp_path / f"all_bad_{pb_mode}",
                csv_out_path=all_bad_csv,
            )
    assert not all_bad_csv.exists()

    # 3. Empty batch succeeds cleanly without calling _ensure_models
    empty_csv = tmp_path / f"empty_{pb_mode}" / "results.csv"
    with monkeypatch.context() as mp:
        mp.setattr(cli_mod, "_ensure_models", _forbid_model_load)
        empty_res = cli_mod._run_batch_entries(
            [],
            ["name", "smiles"],
            cfg_batch,
            out_root=tmp_path / f"empty_{pb_mode}",
            csv_out_path=empty_csv,
        )
    assert empty_res == {}
    assert empty_csv.is_file()

    # 4. Mixed CSV (valid 3D .sdf + bad SMILES) preserves per-row error isolation in BOTH orders
    valid_entry = ComplexInput(
        complex_name="valid_3d",
        ligand=str(LIG_6MOA),
        protein_path=str(PDB_6MOA),
        row_data={"name": "valid_3d", "smiles": str(LIG_6MOA)},
    )
    bad_entry = ComplexInput(
        complex_name="bad_smi",
        ligand="CCO",
        protein_path=str(PDB_6MOA),
        row_data={"name": "bad_smi", "smiles": "CCO"},
    )
    ensure_calls: list[int] = []

    def _fake_ensure(*_args: object, **_kwargs: object) -> tuple[object, ModelConfig, None, None]:
        ensure_calls.append(1)
        return object(), ModelConfig(), None, None

    def _fake_dock_detailed(
        *,
        ligand_input: str | Path,
        sdf_path: Path | str,
        **_kwargs: object,
    ) -> list[PoseResult]:
        # Enforce the same per-row redock guard as real _dock_complex_detailed
        cli_mod._resolve_redock_ligand_file(ligand_input)
        return [
            PoseResult(
                rank=1,
                confidence=0.75,
                vina_affinity=None,
                vina_inter=None,
                vina_intra=None,
                sdf_path=Path(sdf_path),
            )
        ]

    for label, ordered_entries in (
        ("bad_first", [bad_entry, valid_entry]),
        ("good_first", [valid_entry, bad_entry]),
    ):
        out_dir = tmp_path / f"mixed_{pb_mode}_{label}"
        csv_path = out_dir / "results.csv"
        ensure_calls.clear()

        with monkeypatch.context() as mp:
            mp.setattr(cli_mod, "_ensure_models", _fake_ensure)
            mp.setattr(cli_mod, "_dock_complex_detailed", _fake_dock_detailed)
            res = cli_mod._run_batch_entries(
                ordered_entries,
                ["name", "smiles"],
                cfg_batch,
                out_root=out_dir,
                csv_out_path=csv_path,
            )

        assert len(ensure_calls) == 1
        assert res["bad_smi"] == []
        assert len(res["valid_3d"]) == 1
        assert res["valid_3d"][0][0] == pytest.approx(0.75)

        with csv_path.open("r", encoding="utf-8", newline="") as fh:
            rows = list(csv.DictReader(fh))
        by_name = {row["name"]: row for row in rows}
        assert by_name["valid_3d"]["status"] == "ok"
        assert by_name["bad_smi"]["status"].startswith("error:")


def test_cli_execute_batch_score_only_pocket_no_conf_retry_and_dock_name(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Score-only pocket DiffDock.batch_dock skips confidence retry via _execute_batch; dock() avoids replace()."""
    from diffdock_mlx.nn import weights as weights_mod

    dummy_score = object()
    dummy_score_cfg = ModelConfig(all_atoms=True, pocket_reduction=True)

    # 1. Initialize DiffDock in pocket mode against a simulated score-only bundle
    #    (skip_confidence=False on cfg, but conf_model/conf_cfg resolved to None)
    with monkeypatch.context() as mp:
        mp.setattr(
            cli_mod,
            "_ensure_models",
            lambda *_a, **_kw: (dummy_score, dummy_score_cfg, None, None),
        )
        dd = cli_mod.DiffDock(
            protein_pdb=PDB_6MOA,
            type="pocket",
            ref_ligand=LIG_6MOA,
            skip_confidence=False,
            posebusters=False,
            vina_score=False,
        )

    assert dd.skip_confidence is False
    assert dd.conf_model is None
    assert dd.conf_cfg is None

    batch_csv = tmp_path / "pocket_batch.csv"
    batch_csv.write_text("name,smiles\nmol_a,CCO\n", encoding="utf-8")

    seen_skip_conf: list[bool] = []
    seen_dock_calls: list[tuple[str, bool]] = []

    def _forbid_resolve_dirs(*_args: object, **_kwargs: object) -> object:
        raise AssertionError("Score-only pocket batch_dock must never retry resolve_model_dirs")

    orig_ensure = cli_mod._ensure_models

    def _spy_ensure(
        cfg: InferenceConfig,
        score_model: object = None,
        score_cfg: ModelConfig | None = None,
        conf_model: object = None,
        conf_cfg: ModelConfig | None = None,
        *,
        skip_confidence: bool = False,
    ) -> tuple[object, ModelConfig, object | None, ModelConfig | None]:
        seen_skip_conf.append(skip_confidence)
        return orig_ensure(
            cfg,
            score_model,
            score_cfg,
            conf_model,
            conf_cfg,
            skip_confidence=skip_confidence,
        )

    def _fake_dock_detailed(
        *,
        sdf_path: Path | str,
        complex_id: str,
        skip_confidence: bool = False,
        **_kwargs: object,
    ) -> list[PoseResult]:
        seen_dock_calls.append((complex_id, skip_confidence))
        return [
            PoseResult(
                rank=1,
                confidence=None,
                vina_affinity=None,
                vina_inter=None,
                vina_intra=None,
                sdf_path=Path(sdf_path),
            )
        ]

    with monkeypatch.context() as mp:
        mp.setattr(weights_mod, "resolve_model_dirs", _forbid_resolve_dirs)
        mp.setattr(cli_mod, "_ensure_models", _spy_ensure)
        mp.setattr(cli_mod, "_dock_complex_detailed", _fake_dock_detailed)
        out_dir = tmp_path / "score_only_batch"
        dd.batch_dock(out_dir=out_dir, ligands=batch_csv)

    assert seen_skip_conf == [True]
    assert seen_dock_calls == [("mol_a", True)]
    assert (out_dir / "results.csv").is_file()
    with (out_dir / "results.csv").open("r", encoding="utf-8", newline="") as fh:
        batch_rows = list(csv.DictReader(fh))
    assert len(batch_rows) == 1 and batch_rows[0]["status"] == "ok"

    # 2. DiffDock.dock() resolves default complex name without re-running InferenceConfig.__post_init__
    #    via replace(), and _to_ranked_tuples converts confidence=None -> NaN.
    post_init_calls: list[int] = []
    orig_post_init = InferenceConfig.__post_init__

    def _counting_post_init(self: InferenceConfig) -> None:
        post_init_calls.append(1)
        orig_post_init(self)

    with monkeypatch.context() as mp:
        mp.setattr(InferenceConfig, "__post_init__", _counting_post_init)
        mp.setattr(cli_mod, "_dock_complex_detailed", _fake_dock_detailed)

        # (a) SMILES input -> falls back to receptor PDB stem
        post_init_calls.clear()
        seen_dock_calls.clear()
        ranked_smi = dd.dock(tmp_path / "dock_smi", ligand="CCO")
        assert len(post_init_calls) == 1  # only _apply_runtime_overrides, zero extra replace()
        assert seen_dock_calls == [(PDB_6MOA.stem, True)]
        assert len(ranked_smi) == 1 and math.isnan(ranked_smi[0][0])

        # (b) 3D ligand file -> falls back to ligand file stem
        post_init_calls.clear()
        seen_dock_calls.clear()
        dd.dock(tmp_path / "dock_sdf", ligand=LIG_6MOA)
        assert len(post_init_calls) == 1
        assert seen_dock_calls == [(LIG_6MOA.stem, True)]

        # (c) cfg.complex_name honored when dock(complex_name=None)
        dd.cfg = load_inference_config(
            cli_overrides={
                "type": "pocket",
                "ref_ligand": str(LIG_6MOA),
                "complex_name": "from_cfg_name",
                "posebusters": False,
                "vina_score": False,
            }
        )
        post_init_calls.clear()
        seen_dock_calls.clear()
        dd.dock(tmp_path / "dock_cfg_name", ligand="CCO")
        assert len(post_init_calls) == 1
        assert seen_dock_calls == [("from_cfg_name", True)]


def test_diffdock_init_score_and_confidence_model_dir_overrides(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """DiffDock.__init__ forwards score_model_dir/confidence_model_dir through merge_inference_config."""
    import diffdock_mlx.nn.weights as weights_mod
    from diffdock_mlx import DiffDock

    seen_cfgs: list[InferenceConfig] = []

    def _stub_load_models(
        cfg: InferenceConfig,
        *,
        load_confidence: bool = True,
    ) -> tuple[object, ModelConfig, object | None, ModelConfig | None]:
        seen_cfgs.append(cfg)
        return (
            object(),
            ModelConfig(),
            object() if load_confidence else None,
            ModelConfig() if load_confidence else None,
        )

    monkeypatch.setattr(weights_mod, "load_score_and_confidence_models", _stub_load_models)

    # 1. Keyword-only signature with None defaults
    init_params = inspect.signature(DiffDock.__init__).parameters
    for kw in ("score_model_dir", "confidence_model_dir"):
        assert kw in init_params
        assert init_params[kw].kind is inspect.Parameter.KEYWORD_ONLY
        assert init_params[kw].default is None

    # 2. Default (omitted / None) leaves bundled defaults untouched
    dd_default = DiffDock()
    assert dd_default.cfg.score_model_dir is None
    assert dd_default.cfg.confidence_model_dir == "./workdir/v1.1/confidence_model"
    assert seen_cfgs[-1].score_model_dir is None
    assert seen_cfgs[-1].confidence_model_dir == "./workdir/v1.1/confidence_model"

    # 3. Standalone Path and str overrides (e.g. Track 2 RL4 custom pocket checkpoint evaluation)
    score_dir = tmp_path / "rl4_score"
    conf_dir = tmp_path / "rl4_conf"
    dd_standalone = DiffDock(
        type="pocket",
        score_model_dir=score_dir,
        confidence_model_dir=conf_dir,
    )
    assert dd_standalone.cfg.type == "pocket"
    assert dd_standalone.cfg.score_model_dir == str(score_dir)
    assert dd_standalone.cfg.confidence_model_dir == str(conf_dir)
    assert seen_cfgs[-1].score_model_dir == str(score_dir)
    assert seen_cfgs[-1].confidence_model_dir == str(conf_dir)

    # 4. Base cfg preservation when omitted and selective/full override when provided
    base_score = str(tmp_path / "base_score")
    base_conf = str(tmp_path / "base_conf")
    override_score = tmp_path / "override_score"
    override_conf = tmp_path / "override_conf"
    base_cfg = load_inference_config(
        cli_overrides={
            "type": "pocket",
            "poses": 4,
            "score_model_dir": base_score,
            "confidence_model_dir": base_conf,
        }
    )

    dd_preserve = DiffDock(cfg=base_cfg)
    assert dd_preserve.cfg.score_model_dir == base_score
    assert dd_preserve.cfg.confidence_model_dir == base_conf
    assert dd_preserve.cfg.poses == 4

    dd_partial = DiffDock(cfg=base_cfg, score_model_dir=override_score)
    assert dd_partial.cfg.score_model_dir == str(override_score)
    assert dd_partial.cfg.confidence_model_dir == base_conf
    assert dd_partial.cfg.poses == 4
    assert seen_cfgs[-1].score_model_dir == str(override_score)
    assert seen_cfgs[-1].confidence_model_dir == base_conf

    dd_both = DiffDock(
        cfg=base_cfg,
        score_model_dir=str(override_score),
        confidence_model_dir=override_conf,
    )
    assert dd_both.cfg.score_model_dir == str(override_score)
    assert dd_both.cfg.confidence_model_dir == str(override_conf)
    assert dd_both.cfg.type == "pocket"
    assert seen_cfgs[-1].score_model_dir == str(override_score)
    assert seen_cfgs[-1].confidence_model_dir == str(override_conf)

    # 5. CLI help text stays synced with .pdbqt, DIFFDOCK_MLX_DOWNLOAD_DIR, and pocket 20 steps
    help_text = cli_mod.build_arg_parser().format_help()
    assert ".pdbqt" in help_text
    assert "DIFFDOCK_MLX_DOWNLOAD_DIR" in help_text
    assert "20 for pocket" in help_text

