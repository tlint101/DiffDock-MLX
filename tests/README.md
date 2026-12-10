# Test Suite

Pure-MLX regression test suite for `diffdock-mlx` on Apple Silicon (zero PyTorch required at runtime). `tests/` is excluded from the built PyPI wheel (`pyproject.toml` packages only `diffdock_mlx/`).

## Test Files

**57 collected tests** total (**56 pure-MLX** + **1 optional `[convert]`** PyTorch test):

| File | Collected Tests | Coverage |
| :--- | :---: | :--- |
| [`test_e3nn_parity.py`](test_e3nn_parity.py) | 8 pure-MLX | Low-level equivariant math (`e3nn-mlx` spherical harmonics, `EquivariantBatchNorm` O(3) equivariance, bucket-padded scatter ops, `mx.compile` across 4 bucket sizes) and zero-`torch` import isolation. |
| [`test_featurization_and_esm2.py`](test_featurization_and_esm2.py) | 7 pure-MLX | RDKit ligand preparation (flexible + rigid + `v1.1.2` hydrogen stripping), BioPython receptor parsing, score/confidence graphs & cropping, native MLX ESM-2 (`6moa`, SHA-256 disk cache hit, homodimer dedup, `L=1200` RoPE, local `models/esm2/` offline loading), and edge-padding invariants. |
| [`test_model_parity.py`](test_model_parity.py) | 17 pure-MLX + 1 `[convert]` | `DiffDockScoreModel` & `DiffDockConfidenceModel` architecture/parameter counts, SO(3) equivariance/invariance, `mx.compile` vs. eager parity, batched score & confidence parity vs. `B=1` (`< 1e-5`, uncropped/cropped/rigid/confidence), unsupported-flag guards, LRU compile-cache cap, strict loading of local `models/` safetensors + `manifest.json` SHA-256 verification, `models/` / `--download_dir` / `HF_HUB_OFFLINE` weight resolution, and `diffdock-mlx-convert` (missing-`torch` hint + 1 `@pytest.mark.pytorch` synthetic conversion test). |
| [`test_diffusion_and_e2e.py`](test_diffusion_and_e2e.py) | 24 pure-MLX | Diffusion schedules, SO(3)/torus lookup tables, Kabsch torsion updates, ODE mode & `v1.1.3` NaN/Inf clamping, 3-tier YAML/CLI config precedence (`--poses`, `--batch_size`, `--sdf_mode`, `--out_csv`, `--vina_score`), case-insensitive `name,smiles` batch CSV & duck-typed DataFrame loaders (`load_batch_csv`, `load_batch_dataframe`: extra-column pass-through, `NaN` handling, duplicate/path-traversal safety), multi-record SDF writer (`--sdf_mode single|multiple`), `results.csv` + per-ligand error isolation, shared-protein receptor caching, `scripts/upload_to_hf.py` staging guards, live CLI & Python API (`DiffDock` class with `dd.dock()` / `dd.batch_dock()`, default `seed=42`, shared receptor caching; `dock_complex`, `dock_batch` for `pd.DataFrame` + `.csv`) end-to-end docking (including `--batch_size` E2E parity), and live `vina-metal` Metal GPU in-place scoring (`0.0 Å` shift + SDF metadata tags). |

## How to Run

Install development test dependencies (pure MLX, zero PyTorch):

```bash
uv sync --extra test
# or: pip install -e ".[test]"
```

Run the test suite on Apple Silicon Metal GPU:

```bash
.venv/bin/pytest tests/ -v
```

- All **56 pure-MLX tests** run on the Metal GPU; the **1** `@pytest.mark.pytorch` checkpoint-conversion test skips automatically unless the optional `[convert]` extra (`torch>=2.2`) is installed.
- Live safetensors and end-to-end docking tests use the self-contained `tutorial/data/6moa_*` inputs and local `models/{score_model,confidence_model,esm2}/` weights. If `models/` is not present locally, those live-weight tests skip cleanly without failing.

Run the linter across the repository:

```bash
.venv/bin/ruff check diffdock_mlx scripts tests
```
