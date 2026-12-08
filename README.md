# DiffDock-MLX

An implementation of [DiffDock-L](https://github.com/tlint101/DiffDock-MLX.git) for Apple Silicon Metal GPUs. 

## Highlights
Generate a blind docking and in-place rescoring of output docking poses. 
- Pure Python + MLX + `e3nn-mlx` + `vina-metal` + RDKit + SciPy + Biopython.

Docking poses are also scored using [VinaMetal](https://github.com/tlint101/VinaMetal.git) to generate an in-place score for pose assessment.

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

![DiffDock Docking on Apple M4 (32 GB RAM): PyTorch (CPU) vs. PyTorch (MPS GPU) vs. MLX (Metal GPU)](assets/benchmark_mac.png)

**End-to-end blind docking on M4 Mac Mini (`10 samples × 19 steps`, warm ESM-2 cache, `--no_vina_score`):**

| Complex | Residues / Chains | PyTorch (CPU) | PyTorch (MPS GPU) | **MLX (Metal GPU)** | MLX Peak Mem | MLX vs. CPU | MLX vs. MPS |
| :--- | :---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `6moa` | 109 / `A` | `89.97 s` | `47.90 s` *(17/19 NaN-clamped)* | **`40.85 s`** | `748.6 MiB` | **`2.20×`** | **`1.17×`** |
| `4Y4D` (rigid) | 330 / `A` | `139.37 s` | `80.97 s` | **`70.53 s`** | `1,175.3 MiB` | **`1.98×`** | **`1.15×`** |
| `1a0q` | 416 / `L, H` | `183.81 s` | `133.17 s` | **`77.83 s`** | `1,180.2 MiB` | **`2.36×`** | **`1.71×`** |

*PyTorch (MPS GPU) uses the patched + `PYTORCH_ENABLE_MPS_FALLBACK=1`. Enabling default VinaMetal in-place scoring to DiffDock-MLX adds only `~0.7–1.5 s` (`41.85 s` on `6moa`, `78.57 s` on `1a0q`).*

---

## Example Usage

### Command LIne (CLI)

`--ligand` (alias `--ligand_description`) accepts a SMILES string or a `.sdf`, `.mol2`, or `.pdb` file:

```bash
diffdock-mlx \
  --protein_path protein.pdb \
  --ligand ligand.sdf \
  --model_dir ./converted_models/v1.1 \
  --out_dir results/
```

Useful sampling flags: `--samples_per_complex 10`, `--inference_steps 20`, `--actual_steps 19`, `--ode` (deterministic probability-flow ODE), `--seed 42`, `--complex_name my_complex`.

Outputs are written to `out_dir` (or `out_dir/<complex_name>` when `--complex_name` / batch CSV is used) as a .sdf file

### Batch Docking

Dock multiple protein–ligand pairs in one run using a `.csv` file containing the following columns:
| Column | Required | Description |
| :--- | :---: | :--- |
| `complex_name` | Optional | Name of the complex or molecule used as the output. |
| `protein_path` | Yes | Path to the receptor `.pdb` file. |
| `ligand_description` | Yes | SMILES string or path to a `.sdf`, `.mol2`, `.pdb`, or `.pdbqt` file. |
| `protein_sequence` | Optional | Leave empty or omit the column (kept for upstream DiffDock CSV compatibility). |

Example `batch.csv`

```bash
diffdock-mlx \
  --protein_ligand_csv batch.csv \
  --model_dir ./converted_models/v1.1 \
  --out_dir results/
```

### YAML Config & Precedence (`--config`)

```bash
# Standalone YAML invocation
diffdock-mlx --config config.yaml

# Override specific keys via CLI without clobbering other YAML settings
diffdock-mlx --config config.yaml --samples_per_complex 20 --ode
```

### Model Weights & Caching

The DiffDock-L model weights have been converted into MLX format and can be found on HuggingFace [here](Tlint101/DiffDock-MLX). On first run, DiffDock-MLX downloads all required model weights into a **`models/`** folder inside the current working directory:

```text
models/
├── score_model/        # DiffDock-MLX score model (~115 MB)
├── confidence_model/   # DiffDock-MLX confidence model (~18 MB)
└── esm2/               # Meta ESM-2 650M protein encoder (~2.5 GB)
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

## License & Attribution

Released under the [MIT License](LICENSE), preserving upstream DiffDock copyright notices.

- **DiffDock / DiffDock-L (`v1.1.3`):** [gcorso/DiffDock](https://github.com/gcorso/DiffDock) — Gabriele Corso, Hannes Stärk, Bowen Jing, Regina Barzilay, Tommi Jaakkola (MIT License).
- **ESM-2 (`esm2_t33_650M_UR50D`):** [facebook/esm2_t33_650M_UR50D](https://huggingface.co/facebook/esm2_t33_650M_UR50D) — Meta AI Research (MIT License).
- **Equivariant MLX Primitives:** [e3nn-mlx](https://github.com/e3nn/e3nn-mlx) and [Apple MLX](https://github.com/ml-explore/mlx).
- **Metal Vina / Vinardo Scoring:** [tlint101/VinaMetal](https://github.com/tlint101/VinaMetal) (`vina-metal`, Apache-2.0 License).
