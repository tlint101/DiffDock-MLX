# Test Suite

Pure-MLX regression and smoke test suite for `diffdock-mlx` on Apple Silicon (**zero PyTorch** required). `tests/` is excluded from the built PyPI wheel (`pyproject.toml` packages only `diffdock_mlx/`). Heavy PyTorch-vs-MLX parity and benchmark scripts live under the gitignored `scripts/` directory.

## How to Run

Install development test dependencies (pure MLX, zero PyTorch):

```bash
uv sync --extra test
# or: pip install -e ".[test]"
```

Run tests on Apple Silicon Metal GPU using the three standard commands:

1. **Quick end-to-end docking smoke test (~8–10 s, 3 tests):**
   ```bash
   .venv/bin/pytest -m smoke -v
   ```
   Verifies lazy CLI/package imports and runs fast 5-step offline blind + rigid pocket docking on `6moa` with RDKit sanitization, VinaMetal rescoring, and PoseBusters SDF metadata tags.

2. **Fast unit test suite (~20–25 s, 154 tests):**
   ```bash
   .venv/bin/pytest -m "not slow" -v
   ```
   Runs all pure-MLX math, featurization, ESM-2, architecture, config, diffusion, I/O, and CLI lazy-import unit tests while excluding slower Metal GPU integration tests (25 deselected, 0 skipped).

3. **Full test suite (~2.5 min, 179 tests, 0 skipped, zero PyTorch):**
   ```bash
   .venv/bin/pytest tests/ -v
   ```
   Runs every test across all 6 test files (unit + full-length blind & pocket Metal GPU integration + smoke checks).

Run the linter across the repository:

```bash
.venv/bin/ruff check diffdock_mlx scripts tests
```

## Pytest Markers

Defined in `pyproject.toml` under `[tool.pytest.ini_options]`:

- `smoke`: fast end-to-end import, weight load, and blind + pocket docking smoke checks (`tests/test_smoke.py`).
- `slow`: full-length and live Metal GPU docking integration tests (excluded by `-m "not slow"`). The two GPU docking checks in `tests/test_smoke.py` carry both `smoke` and `slow` so `-m smoke` stays ~8–10 s while `-m "not slow"` remains a fast (~20–25 s) unit suite.

## Test Files

All **6 test files** (**162** pure-MLX test functions / **179** collected test items; zero PyTorch). Live weight and docking tests run offline (`HF_HUB_OFFLINE=1`) using the bundled `tutorial/data/6moa_*` inputs and local `models/{score_model,confidence_model,esm2,pocket}/` weights; if local `models/` weights are absent on disk, live-weight tests skip cleanly without failing.

| File | Coverage |
| :--- | :--- |
| [`test_smoke.py`](test_smoke.py) | Fast offline end-to-end smoke suite (`@pytest.mark.smoke`): clean-subprocess lazy-import isolation for `import diffdock_mlx`, `diffdock-mlx --help`, `diffdock-mlx pose_filter --help`, and `diffdock-mlx-convert --help`, plus 5-step blind and rigid pocket Metal GPU docking on `6moa` validating RDKit sanitization and `DIFFDOCK_CONFIDENCE`, `VINA_*`, and `PB_VALID` SDF tags. |
| [`test_e3nn_parity.py`](test_e3nn_parity.py) | Low-level equivariant math (`e3nn-mlx` spherical harmonics, `EquivariantBatchNorm` O(3) equivariance, bucket-padded scatter ops, `mx.compile` across bucket sizes) and zero-`torch` runtime import isolation. |
| [`test_featurization_and_esm2.py`](test_featurization_and_esm2.py) | RDKit ligand preparation (flexible + rigid + `v1.1.2` hydrogen stripping), BioPython receptor parsing, score/confidence graphs & cropping, native MLX ESM-2 (`6moa`, SHA-256 disk cache hit, homodimer dedup, long-sequence RoPE, local `models/esm2/` offline loading), and edge-padding invariants. |
| [`test_model_parity.py`](test_model_parity.py) | `DiffDockScoreModel` & `DiffDockConfidenceModel` architecture/parameter counts, SO(3) equivariance/invariance, `mx.compile` vs. eager parity, batched score & confidence parity vs. `B=1`, unsupported-flag guards, LRU compile-cache cap, strict loading of local `models/` safetensors + `manifest.json` SHA-256 verification, weight resolution (`models/` / `--download_dir` / `HF_HUB_OFFLINE`), and `diffdock-mlx-convert` pure-MLX helpers & missing-`torch` hints. |
| [`test_diffusion_and_e2e.py`](test_diffusion_and_e2e.py) | Diffusion schedules, SO(3)/torus lookup tables, Kabsch torsion updates, ODE mode & `v1.1.3` NaN/Inf clamping, 3-tier YAML/CLI config precedence, batch CSV & duck-typed DataFrame I/O (`load_batch_csv`, `load_batch_dataframe`), multi-record SDF writing (`--sdf_mode single\|multiple`), `pose_filter` CLI & Python API, `results.csv` + per-ligand error isolation, shared receptor caching, `DiffDock` OOP class & `dock_complex`/`dock_batch` E2E blind docking, and live `vina-metal` Metal GPU scoring + `posebusters` validation. |
| [`test_pocket_docking.py`](test_pocket_docking.py) | Rigid pocket-targeted DiffDock-Pocket / `oxpig/RLDiff` config & converter helpers, pocket receptor cropping & center resolution (`ref_ligand`, explicit `pocket_center`, `include_hetatm`, `pocket_buffer`), all-atom pocket score graph & `DiffDockAllAtomScoreModel` architecture/SO(3) equivariance/batch parity, pocket weight resolution & blind/pocket mismatch guards, per-row batch pocket specs, and live Metal GPU E2E pocket docking. |
