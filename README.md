<div align="center">

<h1>TensorFit</h1>

<p><em>Why are smaller neural networks sometimes slower?</em></p>

<p>
  <a href="LICENSE"><img alt="License: MIT" src="https://img.shields.io/badge/license-MIT-867070?style=flat-square" /></a>
  <img alt="Python 3.11+" src="https://img.shields.io/badge/python-3.11%2B-D5B4B4?style=flat-square&labelColor=867070" />
  <img alt="PyTorch" src="https://img.shields.io/badge/pytorch-2.2%2B-E4D0D0?style=flat-square&labelColor=867070" />
  <img alt="CPU & CUDA" src="https://img.shields.io/badge/hardware-CPU%20%7C%20CUDA-F5EBEB?style=flat-square&labelColor=867070" />
</p>

<p>
  A local workbench for measuring tensor alignment cliffs, profiling layer timings,<br />
  fitting leak-free latency predictors, and comparing candidate architectures on your own hardware.
</p>

<br />

<img src="docs/screenshots/overview.png" alt="TensorFit Overview" width="100%" />

</div>

<br />

## What it does

Parameter counts and FLOPs rarely tell the full story about inference speed. Vector lane widths, cache lines, strides, batch sizes, and BLAS/cuBLAS dispatch heuristics can make a strictly larger layer finish faster than a smaller neighbor.

TensorFit runs isolated, randomized sweeps with warm-up iterations, stores every raw timing sample in SQLite (or PostgreSQL), computes bootstrap 95% confidence intervals, and surfaces those measurements in both a CLI and a web interface.

---

## Screenshots

<table>
  <tr>
    <td width="50%" valign="top">
      <img src="docs/screenshots/alignment.png" alt="Alignment Explorer" width="100%" />
      <p align="center"><sub><strong>Alignment Explorer</strong> — measured latency curves and batch × dimension heatmap</sub></p>
    </td>
    <td width="50%" valign="top">
      <img src="docs/screenshots/predictor.png" alt="Prediction Lab" width="100%" />
      <p align="center"><sub><strong>Prediction Lab</strong> — grouped splits, parity plot, and residuals</sub></p>
    </td>
  </tr>
</table>

---

## Findings from this machine

Measured on **13th Gen Intel Core i5-13420H** (8C/12T, MKL/oneDNN) and **NVIDIA GeForce RTX 4050 Laptop GPU** (6 GiB, CUDA 13.2, cuDNN 9.28) with PyTorch `2.16.0+cu132`. Raw CSVs live in [`results/`](results/).

### Performance inversions (`inversions` preset, 176 configs per device)

| Device | Observed inversions | CI-separated (95%) | Largest example (`linear`) | Params Δ | Speedup |
|---|---:|---:|---|---:|---:|
| CPU (4 threads, FP32) | 160 | 122 | `B=64`: 1023 (`3.1433 ms`) → 1024 (`0.4017 ms`) | +0.2% | **7.825×** |
| CPU (4 threads, FP32) | — | — | `B=8`: 497 (`0.1324 ms`) → 512 (`0.0274 ms`) | +6.1% | **4.835×** |
| RTX 4050 CUDA (FP32) | 358 | 276 | `B=8`: 504 (`0.1850 ms`) → 512 (`0.0267 ms`) | +3.2% | **6.938×** |
| RTX 4050 CUDA (FP32) | — | — | `B=64`: 768 (`0.2295 ms`) → 769 (`0.0408 ms`) | +0.3% | **5.623×** |

Divisibility alone is not a universal rule — `769` beat `768` on both devices at larger batches, which is why TensorFit benchmarks nearby candidates directly rather than guessing from alignment rules.

<table>
  <tr>
    <td width="52%" valign="top">
      <img src="results/figures/cpu/latency_vs_dimension.png" alt="CPU latency vs dimension" width="100%" />
      <p align="center"><sub>CPU `linear` latency with 95% bootstrap CIs</sub></p>
    </td>
    <td width="48%" valign="top">
      <img src="results/figures/cuda/batch_dim_heatmap.png" alt="CUDA batch dimension heatmap" width="100%" />
      <p align="center"><sub>RTX 4050 log₁₀ latency across batch sizes and widths</sub></p>
    </td>
  </tr>
</table>

### Latency predictor (`hist_gradient_boosting`, 352 combined rows)

| Split | MAE (ms) | MdAPE | R² | Spearman ρ |
|---|---:|---:|---:|---:|
| `grouped_random` | 1.7816 | 40.1% | 0.897 | 0.864 |
| `unseen_dimensions` | 8.8763 | 35.0% | 0.642 | 0.947 |
| `unseen_family` | 0.1132 | 70.6% | 0.366 | 0.362 |
| `cross_hardware` (CPU → GPU) | 15.9452 | 195.5% | −123.105 | 0.811 |

Rank order transferred from CPU to GPU (ρ = 0.811), while absolute scale broke completely without target-device calibration.

### Other baselines

- **Runtime comparison (CPU MLP, `B=16`):** ONNX Runtime `0.1261 ms` vs. PyTorch eager `0.2384 ms` (**1.89×** faster after `90.4 ms` export/init; max abs error `9.31e-08`).
- **Native C++ matmul (`256×256×256`, `-O3 -march=native`):** `naive_ijk` `10.19 ms` (`3.29 GFLOPS`) → `ikj` `1.14 ms` (`29.54 GFLOPS`) → `blocked_openmp` `0.79 ms` (`42.51 GFLOPS`); Arch Netlib `cblas_sgemm` `6.42 ms` (`5.23 GFLOPS`).

---

## Quick start

### Install

```bash
uv venv --python 3.12 .venv

# CPU-only
uv pip install --python .venv/bin/python --extra-index-url https://download.pytorch.org/whl/cpu -e ".[api,dev]"

# Or with CUDA support
uv pip install --python .venv/bin/python -e ".[api,dev]"
```

### Run the web app

```bash
# Backend + isolated benchmark worker
.venv/bin/uvicorn backend.app.main:app --reload --port 8000

# Frontend (second terminal)
cd frontend && npm install && npm run dev
```

Or with Docker:

```bash
docker compose up --build
```

### Optional C++ benchmark

```bash
make build-cpp
./native/cpp/build/matmul_bench 256 256 256 8
```

---

## CLI

```bash
tensorfit hardware
tensorfit benchmark --device cpu --preset alignment
tensorfit benchmark --device cuda --preset inversions
tensorfit analyze --model resnet18
tensorfit profile --model mobilenet_v3_small --device cpu
tensorfit align --dim 497 --batch-size 16 --device cpu
tensorfit optimize --model mlp --objective latency
tensorfit predictor train --algorithm hist_gradient_boosting
tensorfit runtimes --model mlp --device cpu
tensorfit pruning --dataset fashion_mnist --epochs 3
tensorfit export --experiment-id 2 --format csv --out results/exp2.csv
```

Reproduce the static PNG/SVG plots from any exported CSV:

```bash
python experiments/scripts/generate_figures.py --input results/exp2_cpu_inversions.csv --out-dir results/figures/cpu
```

---

## Layout

```text
tensorfit/      Scientific library & standalone CLI (no web deps)
backend/        FastAPI gateway, WebSocket stream, isolated worker subprocess
frontend/       React + TypeScript + Vite + Recharts UI
native/         Optional C++ (OpenMP/CBLAS) and CUDA reference kernels
experiments/    YAML experiment presets and figure reproduction scripts
research/       Methodology, hypotheses, verified references, paper outline
results/        Exported CSVs, generated figures, local DB (gitignored)
docs/           Architecture notes and screenshots
```

---

## Notes & limitations

- Results reflect the active machine and can shift with CPU/GPU clock scaling, background OS load, and thermal state.
- `native/cuda/matmul_cuda.cu` is included but uncompiled on hosts without `nvcc` / CUDA Toolkit.
- Power/energy consumption is not measured.
- Structurally reshaped models require retraining before any accuracy claims apply.
- Only `.onnx` uploads are accepted (no pickle deserialization or arbitrary code execution).

See [`research/methodology.md`](research/methodology.md), [`research/limitations.md`](research/limitations.md), and [`PROJECT_STATUS.md`](PROJECT_STATUS.md) for details.

## License

MIT — see [`LICENSE`](LICENSE).
