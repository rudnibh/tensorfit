# TensorFit

**Hardware-Aware Neural Network Optimization and Empirical Latency Prediction**

TensorFit is a reproducible ML systems research platform investigating a counterintuitive question:

> **Why are smaller neural networks sometimes slower than larger neural networks?**

Neural network latency depends on more than parameter counts and FLOPs. Tensor dimensions, memory alignment, SIMD vectorization, cache hierarchy, kernel selection heuristics, layouts/strides, batch sizes, and numerical precision all shape real execution time.

---

## Architecture

```mermaid
flowchart LR
    UI["React + TS + Vite Frontend"] --> API["FastAPI REST + WebSocket Gateway"]
    CLI["Standalone CLI (tensorfit)"] --> CORE
    API --> WORKER["Isolated Benchmark Worker"]
    WORKER --> CORE["Scientific Core"]
    CORE --> HW["Hardware & Env Detector"]
    CORE --> BENCH["PyTorch Benchmark Engine"]
    CORE --> ANALYZE["Model Analyzer & Profiler"]
    CORE --> ALIGN["Alignment Explorer"]
    CORE --> PRED["Latency Predictor"]
    CORE --> OPT["Architecture Optimizer"]
    CORE --> DB[("SQLite / PostgreSQL + Artifacts")]
    NATIVE["Optional C++ / CUDA Kernels"] --> CORE
```

## Key Features

- **Hardware & Software Detection:** CPU model, cores, SIMD/ISA flags (AVX2, AVX-VNNI, AVX-512, NEON), RAM, L1/L2/L3 caches, BLAS backend, PyTorch threads, GPU specs via PyTorch CUDA and `nvidia-smi` fallback (CPU-only machines work seamlessly).
- **Isolated Benchmarking Engine:** Sequential worker subprocess, warmup, randomized sweep ordering, fixed thread count, raw timing sample capture, bootstrap 95% CIs, Mann–Whitney *U*, Cohen's *d*, numerical verification against FP64/FP32 references, and explicit skip reasons for unsupported precision/operator pairs.
- **Model Analyzer & Layer Profiler:** Built-in PyTorch models (`mlp`, `cnn`, `transformer_encoder`, `attention_net`, `resnet18`, `mobilenet_v3_small`), forward-hook tensor shapes/strides, optional `torch.fx` tracing, safe `.onnx` graph inspection (no pickle execution), PyTorch Profiler operator summaries, and Chrome trace export.
- **Alignment & Performance Inversion Detection:** Sweeps around powers-of-two and multiples of 8/16/32/64/128, live neighbor benchmarking (e.g., 497 vs 480/496/504/512/520), and formal inversion flagging (`params_larger > params_smaller` AND `flops_larger > flops_smaller` AND `latency_larger < latency_smaller`).
- **Leak-Free Latency Prediction (Exp F & H):** Linear, Ridge, Random Forest, and HistGradientBoosting regressors compared against parameter, FLOP, model-size, and linear roofline baselines across config-grouped, unseen-dimension, unseen-family, and cross-hardware splits, plus feature-group ablation.
- **Hardware-Aware Architecture Optimizer (Exp G):** Dependency-preserving candidate search (residual channels, attention heads), Pareto frontier extraction, predicted vs. empirically validated tracking, and pruning comparison.
- **Native C++ & Optional CUDA Extensions:** Standalone C++ benchmark (`naive_ijk`, `cache_friendly_ikj`, `cache_blocked_32`, `blocked_openmp`, `cblas_sgemm`) compiled with `-O3 -march=native`, plus optional CUDA kernels (`naive`, tiled shared-memory, `cublasSgemm`).
- **Research Reproducibility:** Every experiment stores hardware/software snapshots, git commit, seed, config hash, and raw timing samples; exports to CSV, JSON, YAML, and Markdown; includes figure reproduction script (`experiments/scripts/generate_figures.py`).

## Quick Start

### CPU-Only Install

```bash
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python --extra-index-url https://download.pytorch.org/whl/cpu -e ".[api,dev]"
```

### GPU (CUDA) Install

```bash
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -e ".[api,dev]"
```

### Launch Backend + Frontend

```bash
# Terminal 1: FastAPI backend + isolated benchmark worker
.venv/bin/uvicorn backend.app.main:app --reload --port 8000

# Terminal 2: React dashboard
cd frontend && npm install && npm run dev
```

Or via Docker Compose:

```bash
docker compose up --build
```

### Build Optional Native C++ Benchmark

```bash
make build-cpp
./native/cpp/build/matmul_bench 256 256 256 8
```

## CLI Examples

```bash
.venv/bin/tensorfit hardware
.venv/bin/tensorfit benchmark --device cpu --preset alignment
.venv/bin/tensorfit benchmark --device cuda --preset alignment
.venv/bin/tensorfit analyze --model resnet18
.venv/bin/tensorfit profile --model mobilenet_v3_small --device cpu
.venv/bin/tensorfit align --dim 497 --batch-size 16 --device cpu
.venv/bin/tensorfit experiment run --config experiments/configs/alignment.yaml
.venv/bin/tensorfit predictor train --algorithm hist_gradient_boosting
.venv/bin/tensorfit optimize --model mlp --objective latency
.venv/bin/tensorfit runtimes --model mlp --device cpu
.venv/bin/tensorfit pruning --dataset fashion_mnist --epochs 3
.venv/bin/tensorfit export --experiment-id 1 --format csv --out results/exp1.csv
```

## Research Documentation

- [Methodology](research/methodology.md)
- [Hypotheses](research/hypotheses.md)
- [Related Work (Verified References)](research/related_work.md)
- [Limitations & Threats to Validity](research/limitations.md)
- [Paper Outline](research/paper_outline.md)
- [Project Status](PROJECT_STATUS.md)

## Limitations

See [research/limitations.md](research/limitations.md) for thermal throttling, DVFS, opaque BLAS/cuBLAS kernel heuristics, hook overhead, energy-measurement exclusion, and single-device evaluation caveats.

## License

MIT — see [LICENSE](LICENSE).
