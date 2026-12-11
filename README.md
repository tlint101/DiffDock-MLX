# DiffDock-MLX

[![PyPI](https://img.shields.io/pypi/v/diffdock-mlx?label=diffdock-mlx)](https://pypi.org/project/diffdock-mlx/)
[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/downloads/)
[![MLX](https://img.shields.io/badge/MLX-0.31.0+-black?logo=apple&labelColor=gray)](https://github.com/ml-explore/mlx)

An implementation of [DiffDock-L](https://github.com/gcorso/DiffDock) blind and [RLDiff](https://github.com/oxpig/RLDiff) / [DiffDock-Pocket](https://github.com/plainerman/diffdock-pocket) pocket-targeted docking for Apple Silicon Metal GPUs.

## Highlights
Generate blind or pocket-targeted docking and in-place rescoring of output docking poses.
-  [MLX](https://github.com/ml-explore/mlx) + [e3nn-mlx](https://github.com/lamalab-org/e3nn_mlx) + [vina-metal](https://github.com/tlint101/VinaMetal) + [RDKit](https://github.com/rdkit/rdkit) + [SciPy](https://github.com/scipy/scipy) + [Biopython](https://github.com/biopython/biopython) + [PoseBusters](https://github.com/maabuu/posebusters).

Docking poses in DiffDock-MLX are assessed by using [VinaMetal](https://github.com/tlint101/VinaMetal.git) to generate an in-place score and [PoseBusters]([PoseBusters](https://github.com/maabuu/posebusters)) for pose assessment. 

---

## Installation

Requires **Python ≥ 3.11** on macOS Apple Silicon.

From PyPI
```bash
uv add diffdock-mlx
```

Clone directory
```bash
uv venv --python 3.11 .venv
uv pip install --python .venv/bin/python -e .

# Or with pip
pip install -e .
```
---

## DiffDock PyTorch vs DiffDock-MLX

Measured on **M4 Mac Mini(32gb RAM)**, DiffDock PyTorch CPU adn MPS implementation speeds vs DiffDock-MLX on pure MLX.

![DiffDock Docking on Apple M4 (32 GB RAM): PyTorch (CPU) vs. PyTorch (MPS GPU) vs. MLX (Metal GPU)](https://raw.githubusercontent.com/tlint101/DiffDock-MLX/main/img/benchmark.png)
*Left: Blind docking speed on Apple M4 (10 poses for one molecule). Right: Confidence parity for top confidence pose across 298 random molecules docked to 6moa. Teh shaded band highlights variance between two random seeds (n = 50).*

**Blind docking on M4 Mac Mini (`10 poses × 19 steps`, `batch_size=10`, warm ESM-2 cache, `--vina_score false`):**

| Complex | Residues / Chains | PyTorch (CPU) | PyTorch (MPS GPU) | **MLX (Metal GPU)** | MLX Peak Mem | MLX vs. CPU | MLX vs. MPS |
| :--- | :---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `6moa` | 109 / `A` | `89.97 s` | `47.90 s` *(17/19 NaN-clamped)* | **`28.60 s`** | `2.20 GiB` | **`3.15×`** | **`1.67×`** |
| `4Y4D` (rigid) | 330 / `A` | `139.37 s` | `80.97 s` | **`43.33 s`** | `3.97 GiB` | **`3.22×`** | **`1.87×`** |
| `1a0q` | 416 / `L, H` | `183.81 s` | `133.17 s` | **`58.80 s`** | `5.80 GiB` | **`3.13×`** | **`2.26×`** |

*PyTorch (MPS GPU) uses the patched + `PYTORCH_ENABLE_MPS_FALLBACK=1`. Enabling default VinaMetal in-place scoring to DiffDock-MLX adds only `~1.3–1.6 s` (`29.86 s` on `6moa`, `44.97 s` on `4Y4D`).*

---

## Example Usage

Example of Python scripts can be found under [tutorial](tutorial/diffdock_mlx_tutorial.ipynb)

### Command Line (CLI)

`--ligand` accepts a SMILES string or a `.sdf`, `.mol2`, or `.pdb` file:

```bash
diffdock-mlx \
  --protein_path protein.pdb \
  --ligand ligand.sdf \
  --poses 10 \
  --out_dir results/
```

Useful sampling flags: `--poses 10`, `--batch_size 10`, `--inference_steps 20`, `--actual_steps 19`, `--ode` (deterministic probability-flow ODE), `--seed 42`, `--complex_name my_complex`.

All `poses` ranked conformers are written into a single multi-pose `<out_dir>/<name>.sdf` file, with each record titled `<name>_rank<r>` and embedding `MOL_NAME`, `POSE_RANK`, `DIFFDOCK_CONFIDENCE`, `VINA_AFFINITY`, `VINA_INTER`, `VINA_INTRA`, `PB_VALID`, and `PB_FAILED`.

### Batch Docking

Screen multiple ligands against a shared receptor (or per-row receptors) using a minimal `name,smiles` CSV (headers are matched case-insensitively, e.g., `Name`, `SMILES`):

| Column | Required | Description |
| :--- | :---: | :--- |
| `name` | Yes | Unique molecule identifier (single safe name, no `/` or `..`). |
| `smiles` | Yes | SMILES string, or path to a `.sdf`, `.mol2`, `.pdb`, or `.pdbqt` file. |
| `protein_path` | Optional | Per-row receptor `.pdb` override (omit when passing a shared `--protein_path`). |
| `ref_ligand` | Optional | Per-row 3D reference ligand override for `--type pocket` (omit when passing a shared `--ref_ligand`). |
| `pocket_center_x`, `pocket_center_y`, `pocket_center_z` | Optional | Explicit 3D pocket center XYZ fallback for `--type pocket` when no `ref_ligand` is provided. |
| *(extra columns)* | Optional | Any additional user columns (e.g., `catalog_id`, `mw`) are preserved verbatim in `results.csv`. |

Example `ligands.csv`:

```csv
name,smiles,catalog_id
aspirin,CC(=O)Oc1ccccc1C(=O)O,MOL-001
caffeine,CN1C=NC2=C1C(=O)N(C(=O)N2C)C,MOL-002
```

Run batch docking with `--ligand_csv`:

```bash
diffdock-mlx \
  --protein_path receptor.pdb \
  --ligand_csv ligands.csv \
  --poses 10 \
  --out_dir results/
```

- **SDF output modes (`--sdf_mode`):** `single` *(default)* writes one multi-pose `<out_dir>/<name>.sdf` per molecule; `multiple` writes one combined `<out_dir>/docked_poses.sdf` in input CSV row order then pose rank order (`1..K`).
- **Results CSV (`<out_dir>/results.csv`, override with `--out_csv`):** Preserves all original input CSV columns in input order followed by `pose_rank`, `diffdock_confidence`, `vina_affinity`, `vina_inter`, `vina_intra`, `pb_valid`, `pb_failed`, and `status` — 1 row per output pose matching the `.sdf` records 1-to-1. Per-ligand failures are logged as `status="error: ..."` without aborting the batch, and rows sharing a receptor reuse parsed PDB/ESM-2/graph caches automatically.

### Pocket-Targeted Docking

When the binding site is known, set `--type pocket` and supply a reference ligand with 3D coordinates via `--ref_ligand` to define the pocket (or `--pocket_center X,Y,Z` as an explicit fallback). Pocket mode runs OPIG's RL-fine-tuned `RLDiff` all-atom score model paired with `DiffDock-Pocket`'s confidence model. Output poses are evaluated using VinaMetal and PoseBusters:

```bash
diffdock-mlx \
  --type pocket \
  --protein_path protein.pdb \
  --ref_ligand ref.sdf \
  --ligand ligand.sdf \
  --poses 10 \
  --out_dir results/
```

Useful pocket flags: `--pocket_buffer 10.0` (cropping buffer in Å), `--include_hetatm true` (retain nearby non-water cofactors/HETATMs), `--skip_confidence` (score-only with VinaMetal/PoseBusters ranking), or combine `--type pocket --ref_ligand ref.sdf --ligand_csv ligands.csv` for batch pocket screening.

### Confidence Score & Ranking

DiffDock's confidence score (`DIFFDOCK_CONFIDENCE`) is an **unbounded logit where higher (more positive) is better**:
- **`> 0`**: high confidence
- **`-1.5` to `0`**: moderate confidence
- **`< -1.5`**: low confidence

Poses are ranked by DiffDock confidence by default (`--rank_by confidence`), while VinaMetal computes exact in-place `VINA_AFFINITY`, `VINA_INTER`, and `VINA_INTRA` (kcal/mol) alongside (`0.0 Å` coordinate movement). Pass `--rank_by vina` to rank by Vina affinity, `--vina_sf vinardo` to change scoring function, or `--vina_score false` to skip VinaMetal (leaving `vina_*` blank in `results.csv`). PoseBusters validates poses by default (`--posebusters true`, `--pb_mode dock|dock_fast`, `--pb_filter rank|none|drop`), promoting valid poses ahead of invalid ones while preserving `rank_by` order within each group.

### YAML Config & Precedence (`--config`)

```bash
# Standalone YAML invocation
diffdock-mlx --config config.yaml

# Override specific keys via CLI without clobbering other YAML settings
diffdock-mlx --config config.yaml --poses 20 --ode
```

### Model Weights & Caching

Both blind (DiffDock-L) and pocket (DiffDock-Pocket and RLDiff) model weights have been converted into MLX .safetensors format and can be found on HuggingFace [here](https://huggingface.co/Tlint101/DiffDock-MLX). On first run, DiffDock-MLX will download required model weights into a **`models/`** folder inside the current working directory:
```text
models/
├── score_model/            # DiffDock-L blind score model (~115 MB)
├── confidence_model/       # DiffDock-L blind confidence model (~18 MB)
├── pocket/                 # Fetched on demand only for --type pocket
│   ├── score_model/        # RLDiff / DiffDock-Pocket RL score model (~289 MB)
│   └── confidence_model/   # DiffDock-Pocket confidence model (~18 MB)
└── esm2/                   # Meta ESM-2 650M protein encoder (~2.5 GB, shared)
```

Subsequent runs automatically reuse the weights in `models/` offline with no re-downloading.

To save (or reuse) weights in a custom directory instead, use `--download_dir`:

```bash
# Download to (or reuse from) a custom directory
diffdock-mlx \
  --download_dir /path/to/my_models \
  --protein_path protein.pdb \
  --ligand ligand.sdf \
  --out_dir results/
```
---

## Attribution

- **DiffDock / DiffDock-L (`v1.1.3`):** [gcorso/DiffDock](https://github.com/gcorso/DiffDock) — Gabriele Corso, Hannes Stärk, Bowen Jing, Regina Barzilay, Tommi Jaakkola (MIT License).
- **DiffDock-Pocket (`v1.0.0`):** [plainerman/diffdock-pocket](https://github.com/plainerman/diffdock-pocket) — Plainer et al., 2023 (MIT License).
- **DiffDock-Pocket RL / RLDiff (`v1.0.0`):** [oxpig/RLDiff](https://github.com/oxpig/RLDiff) — Broster et al., *Chem. Sci.* 2026 (MIT License).
- **ESM-2 (`esm2_t33_650M_UR50D`):** [facebook/esm2_t33_650M_UR50D](https://huggingface.co/facebook/esm2_t33_650M_UR50D) — Meta AI Research (MIT License).
- **Equivariant MLX Primitives:** [e3nn-mlx](https://github.com/lamalab-org/e3nn_mlx) and [Apple MLX](https://github.com/ml-explore/mlx).
- **Metal Vina / Vinardo Scoring:** [tlint101/VinaMetal](https://github.com/tlint101/VinaMetal) (`vina-metal`, Apache-2.0 License).
- **Pose Validation:** [maabuu/posebusters](https://github.com/maabuu/posebusters) (`posebusters`, MIT License).
