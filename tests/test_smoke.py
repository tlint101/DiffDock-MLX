"""Fast end-to-end smoke test suite for DiffDock-MLX (zero PyTorch, offline local weights).

Covers lazy CLI/package import isolation and end-to-end Metal GPU blind + rigid pocket
docking (with VinaMetal in-place rescoring and PoseBusters validation) using the bundled
``tutorial/data/6moa_*`` inputs and local ``./models/`` weights with ``HF_HUB_OFFLINE=1``.
"""

from __future__ import annotations

import json
import math
import os
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
from rdkit import Chem

from diffdock_mlx.nn.weights import is_esm2_model_dir

REPO_ROOT = Path(__file__).resolve().parents[1]
MODELS_DIR = REPO_ROOT / "models"
PDB_6MOA = REPO_ROOT / "tutorial" / "data" / "6moa_protein_processed.pdb"
LIG_6MOA = REPO_ROOT / "tutorial" / "data" / "6moa_ligand.sdf"

_FORBIDDEN_LAZY_MODULES: tuple[str, ...] = (
    "torch",
    "mlx",
    "e3nn_mlx",
    "vina_metal",
    "meeko",
    "pandas",
    "posebusters",
)

_REQUIRED_NUMERIC_SDF_PROPS: tuple[str, ...] = (
    "DIFFDOCK_CONFIDENCE",
    "VINA_AFFINITY",
    "VINA_INTER",
    "VINA_INTRA",
)


def _has_complete_model_dir(model_dir: Path) -> bool:
    """
    Return ``True`` when ``model_dir`` contains both safetensors weights and YAML config.

    :param model_dir: Candidate model leaf directory.
    :return: ``True`` if ``model.safetensors`` and ``model_parameters.yml`` both exist.
    """
    return (model_dir / "model.safetensors").is_file() and (
        model_dir / "model_parameters.yml"
    ).is_file()


def _has_local_blind_weights() -> bool:
    """
    Return ``True`` when local blind score, confidence, and ESM-2 weights exist under ``models/``.

    :return: ``True`` if all required blind docking checkpoints are present on disk.
    """
    return (
        _has_complete_model_dir(MODELS_DIR / "score_model")
        and _has_complete_model_dir(MODELS_DIR / "confidence_model")
        and is_esm2_model_dir(MODELS_DIR / "esm2")
    )


def _has_local_pocket_weights() -> bool:
    """
    Return ``True`` when local pocket score, confidence, and ESM-2 weights exist under ``models/``.

    :return: ``True`` if all required pocket docking checkpoints are present on disk.
    """
    return (
        _has_complete_model_dir(MODELS_DIR / "pocket" / "score_model")
        and _has_complete_model_dir(MODELS_DIR / "pocket" / "confidence_model")
        and is_esm2_model_dir(MODELS_DIR / "esm2")
    )


def _offline_subprocess_env() -> dict[str, str]:
    """
    Build a subprocess environment with ``HF_HUB_OFFLINE=1`` enforced.

    :return: Environment dictionary copied from ``os.environ`` with offline mode enabled.
    """
    env = os.environ.copy()
    env["HF_HUB_OFFLINE"] = "1"
    return env


def _resolve_console_script(script_name: str) -> str:
    """
    Locate an installed console script in the active Python environment or ``PATH``.

    :param script_name: Console entry-point executable name (e.g. ``"diffdock-mlx"``).
    :return: Resolved executable path string.
    :raises AssertionError: If the console script cannot be located.
    """
    sibling = Path(sys.executable).parent / script_name
    if sibling.is_file():
        return str(sibling)
    found = shutil.which(script_name)
    assert found is not None, f"Console script {script_name!r} not found in environment or PATH"
    return found


def _assert_clean_lazy_subprocess(
    code: str,
    *,
    expected_stdout_substrings: tuple[str, ...] = (),
) -> None:
    """
    Execute ``code`` in a fresh Python subprocess and assert zero forbidden eager imports.

    :param code: Python snippet to run in an isolated interpreter before inspecting ``sys.modules``.
    :param expected_stdout_substrings: Optional substrings that must appear in captured stdout.
    :raises AssertionError: If the subprocess fails, output is missing, or any forbidden module loads.
    """
    sentinel = "__LAZY_IMPORT_CHECK__="
    probe = (
        "import json, sys\n"
        f"FORBIDDEN = {list(_FORBIDDEN_LAZY_MODULES)!r}\n"
        f"{code}\n"
        "loaded = sorted({\n"
        "    pkg for pkg in FORBIDDEN\n"
        "    if any(m == pkg or m.startswith(pkg + '.') for m in sys.modules)\n"
        "})\n"
        f"print({sentinel!r} + json.dumps(loaded))\n"
    )
    proc = subprocess.run(
        [sys.executable, "-c", probe],
        capture_output=True,
        text=True,
        env=_offline_subprocess_env(),
        check=False,
    )
    assert proc.returncode == 0, (
        f"Subprocess failed with exit code {proc.returncode}.\n"
        f"stdout:\n{proc.stdout}\nstderr:\n{proc.stderr}"
    )
    for expected in expected_stdout_substrings:
        assert expected in proc.stdout, (
            f"Expected {expected!r} in subprocess stdout, got:\n{proc.stdout}"
        )

    sentinel_lines = [line for line in proc.stdout.splitlines() if line.startswith(sentinel)]
    assert sentinel_lines, f"Missing lazy-import sentinel in stdout:\n{proc.stdout}"
    leaked = json.loads(sentinel_lines[-1][len(sentinel) :])
    assert leaked == [], f"Unexpected eager imports detected: {leaked}"


def _expected_heavy_atom_count(sdf_path: Path) -> int:
    """
    Return the hydrogen-stripped heavy atom count of the first molecule in ``sdf_path``.

    :param sdf_path: Path to an input 3D ligand ``.sdf`` file.
    :return: Number of heavy atoms after ``Chem.RemoveAllHs``.
    """
    suppl = Chem.SDMolSupplier(str(sdf_path), removeHs=True)
    mol = next((m for m in suppl if m is not None), None)
    assert mol is not None, f"Failed to parse reference ligand SDF: {sdf_path}"
    return int(Chem.RemoveAllHs(mol).GetNumAtoms())


def _assert_valid_docked_sdf(
    results: list[tuple[float, Path]],
    *,
    expected_poses: int,
    expected_heavy_atoms: int,
) -> None:
    """
    Validate ranked docking outputs, RDKit sanitization, 3D coordinates, and SDF metadata tags.

    :param results: Ranked ``(confidence, sdf_path)`` list returned by ``DiffDock.dock``.
    :param expected_poses: Expected number of ranked pose records in the output SDF.
    :param expected_heavy_atoms: Expected heavy atom count for each docked pose.
    :raises AssertionError: If pose count, sanitization, coordinates, or required SDF tags fail.
    """
    assert len(results) == expected_poses
    sdf_paths = {Path(path) for _, path in results}
    assert len(sdf_paths) == 1
    sdf_path = next(iter(sdf_paths))
    assert sdf_path.is_file(), f"Expected docked SDF file at {sdf_path}"

    for conf, _ in results:
        assert math.isfinite(conf), f"Expected finite confidence score, got {conf!r}"

    suppl = Chem.SDMolSupplier(str(sdf_path), sanitize=False, removeHs=False)
    mols = [m for m in suppl if m is not None]
    assert len(mols) == expected_poses, f"Expected {expected_poses} SDF poses, found {len(mols)}"

    for rank_idx, mol in enumerate(mols, start=1):
        sanitize_result = Chem.SanitizeMol(mol)
        assert sanitize_result == Chem.SanitizeFlags.SANITIZE_NONE
        assert mol.GetNumAtoms() == expected_heavy_atoms
        assert mol.GetNumConformers() == 1

        coords = np.asarray(mol.GetConformer().GetPositions(), dtype=np.float64)
        assert coords.shape == (expected_heavy_atoms, 3)
        assert np.isfinite(coords).all(), f"Pose rank {rank_idx} contains non-finite coordinates"

        assert mol.HasProp("MOL_NAME")
        assert mol.HasProp("POSE_RANK")
        assert mol.GetProp("POSE_RANK") == str(rank_idx)

        for prop in _REQUIRED_NUMERIC_SDF_PROPS:
            assert mol.HasProp(prop), f"Pose rank {rank_idx} missing SDF property {prop!r}"
            val = float(mol.GetProp(prop))
            assert math.isfinite(val), f"Pose rank {rank_idx} has non-finite {prop}={val!r}"

        assert mol.HasProp("PB_VALID"), f"Pose rank {rank_idx} missing SDF property 'PB_VALID'"
        assert mol.GetProp("PB_VALID") in {"True", "False"}, (
            f"Pose rank {rank_idx} has unexpected PB_VALID={mol.GetProp('PB_VALID')!r}"
        )
        assert mol.HasProp("PB_FAILED"), f"Pose rank {rank_idx} missing SDF property 'PB_FAILED'"


@pytest.mark.smoke
def test_smoke_cli_and_lazy_imports() -> None:
    """
    Verify top-level import and CLI ``--help`` commands succeed with zero heavy eager imports.

    Checks ``import diffdock_mlx``, ``diffdock-mlx --help``, ``diffdock-mlx pose_filter --help``,
    and ``diffdock-mlx-convert --help`` in isolated subprocesses, asserting that none of
    ``torch``, ``mlx``, ``e3nn_mlx``, ``vina_metal``, ``meeko``, ``pandas``, or ``posebusters``
    are eagerly imported.
    """
    _assert_clean_lazy_subprocess(
        "import diffdock_mlx\nassert diffdock_mlx.__version__",
    )
    _assert_clean_lazy_subprocess(
        "from diffdock_mlx.cli import main\n"
        "try:\n"
        "    main(['--help'])\n"
        "except SystemExit as exc:\n"
        "    assert exc.code == 0, f'Expected exit 0, got {exc.code}'\n",
        expected_stdout_substrings=("--protein_path", "--type"),
    )
    _assert_clean_lazy_subprocess(
        "from diffdock_mlx.cli import main\n"
        "try:\n"
        "    main(['pose_filter', '--help'])\n"
        "except SystemExit as exc:\n"
        "    assert exc.code == 0, f'Expected exit 0, got {exc.code}'\n",
        expected_stdout_substrings=("--sdf", "--pb_valid"),
    )
    _assert_clean_lazy_subprocess(
        "from diffdock_mlx.convert import main\n"
        "try:\n"
        "    main(['--help'])\n"
        "except SystemExit as exc:\n"
        "    assert exc.code == 0, f'Expected exit 0, got {exc.code}'\n",
        expected_stdout_substrings=("--workdir", "--ckpt"),
    )

    env = _offline_subprocess_env()
    cli_bin = _resolve_console_script("diffdock-mlx")
    convert_bin = _resolve_console_script("diffdock-mlx-convert")
    for cmd, expected in (
        ([cli_bin, "--help"], "--protein_path"),
        ([cli_bin, "pose_filter", "--help"], "--pb_valid"),
        ([convert_bin, "--help"], "--workdir"),
    ):
        proc = subprocess.run(cmd, capture_output=True, text=True, env=env, check=False)
        assert proc.returncode == 0, (
            f"Command {cmd!r} failed ({proc.returncode}):\nstdout:\n{proc.stdout}\n"
            f"stderr:\n{proc.stderr}"
        )
        assert expected in proc.stdout


@pytest.mark.smoke
@pytest.mark.slow
@pytest.mark.skipif(
    not _has_local_blind_weights(),
    reason="Local blind model weights under ./models/ are not present on disk.",
)
def test_smoke_blind_docking(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """
    Run a fast 5-step offline blind docking smoke test on ``6moa`` with VinaMetal and PoseBusters.

    :param tmp_path: Pytest temporary directory for output SDF files.
    :param monkeypatch: Pytest monkeypatch fixture enforcing ``HF_HUB_OFFLINE=1``.
    """
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    assert PDB_6MOA.is_file(), f"Missing bundled receptor fixture: {PDB_6MOA}"
    assert LIG_6MOA.is_file(), f"Missing bundled ligand fixture: {LIG_6MOA}"

    from diffdock_mlx import DiffDock

    dd = DiffDock(
        type="blind",
        model_dir=str(MODELS_DIR),
        poses=2,
        batch_size=2,
        inference_steps=5,
        actual_steps=5,
        vina_score=True,
        posebusters=True,
        seed=42,
    )
    results = dd.dock(
        tmp_path,
        ligand=str(LIG_6MOA),
        protein_pdb=str(PDB_6MOA),
        complex_name="smoke_blind_6moa",
    )

    _assert_valid_docked_sdf(
        results,
        expected_poses=2,
        expected_heavy_atoms=_expected_heavy_atom_count(LIG_6MOA),
    )
    assert "torch" not in sys.modules


@pytest.mark.smoke
@pytest.mark.slow
@pytest.mark.skipif(
    not _has_local_pocket_weights(),
    reason="Local pocket model weights under ./models/pocket/ are not present on disk.",
)
def test_smoke_pocket_docking(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """
    Run a fast 5-step offline pocket docking smoke test on ``6moa`` with VinaMetal and PoseBusters.

    :param tmp_path: Pytest temporary directory for output SDF files.
    :param monkeypatch: Pytest monkeypatch fixture enforcing ``HF_HUB_OFFLINE=1``.
    """
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    assert PDB_6MOA.is_file(), f"Missing bundled receptor fixture: {PDB_6MOA}"
    assert LIG_6MOA.is_file(), f"Missing bundled ligand fixture: {LIG_6MOA}"

    from diffdock_mlx import DiffDock

    dd = DiffDock(
        type="pocket",
        model_dir=str(MODELS_DIR),
        ref_ligand=str(LIG_6MOA),
        poses=2,
        batch_size=2,
        inference_steps=5,
        actual_steps=5,
        vina_score=True,
        posebusters=True,
        seed=42,
    )
    results = dd.dock(
        tmp_path,
        ligand=str(LIG_6MOA),
        protein_pdb=str(PDB_6MOA),
        complex_name="smoke_pocket_6moa",
    )

    _assert_valid_docked_sdf(
        results,
        expected_poses=2,
        expected_heavy_atoms=_expected_heavy_atom_count(LIG_6MOA),
    )
    assert "torch" not in sys.modules
