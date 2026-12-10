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
import math
import subprocess
import sys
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
    assert VALID_VINA_SCORING_FUNCTIONS == expected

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
    assert init_params["posebusters"].default is True
    assert init_params["pb_mode"].default == "dock"
    assert init_params["pb_filter"].default == "rank"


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
