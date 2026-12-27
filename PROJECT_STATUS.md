# TensorFit Project Status

Last updated: 2026-12-27

## Completed Features

- **Phase 1 — Scientific Foundation:**
  - Hardware & software environment detector (CPU model, cores, SIMD flags, RAM, L1/L2/L3 caches, BLAS backend, PyTorch CUDA + `nvidia-smi` telemetry, ONNX Runtime providers, git commit, SHA-256 fingerprint).
  - Benchmarking engine supporting `matmul`, `bmm`, `linear`, `conv2d`, `attention`, and dynamic INT8 `quantized_linear` across CPU and CUDA with warmup, randomized ordering, CUDA event vs wall-clock timing, H2D transfer separation, numerical verification against FP64/FP32 references, and explicit skip reasons.
  - Statistical suite: mean, median, min, max, P95, P99, std, IQR, 95% bootstrap CIs, Cohen's *d*, Mann–Whitney *U*, Spearman correlation, formal performance-inversion detection.
  - SQLAlchemy 2.0 ORM (all 13 entities) with SQLite WAL / optional PostgreSQL support and CSV/JSON/YAML/Markdown exporters.
  - Standalone `tensorfit` CLI (Typer + Rich).
- **Phase 2 — Model Analysis, Profiling & Alignment:**
  - 6 built-in architectures (`mlp`, `cnn`, `transformer_encoder`, `attention_net`, `resnet18`, `mobilenet_v3_small`).
  - Forward hooks + optional `torch.fx` tracing + safe `.onnx` protobuf graph inspection (rejects pickle/code uploads).
  - Layer-wise profiler using PyTorch Profiler + timed hooks + Chrome trace export + non-additivity caveat.
  - Alignment neighbor analyzer (`497` vs `480/488/496/504/512/520`) with empirical hardware measurement.
- **Phase 3 — Full-Stack Web Application:**
  - FastAPI REST + WebSocket (`/ws/experiments/{id}`) backend with isolated sequential subprocess worker (`BenchmarkWorkerManager`).
  - React 19 + TypeScript + Vite + Tailwind CSS v4 pastel research dashboard (light + dark modes, 8 pages, Recharts + interactive heatmap, SVG/PNG chart export, honest empty states).
- **Phase 4 — Latency Prediction Engine:**
  - Linear, Ridge, Random Forest, HistGradientBoosting regressors with optional log-latency transform.
  - Baselines: parameter-count, FLOPs, model-size, and linear FLOP roofline regressions.
  - Leak-free evaluation splits (`grouped_random`, `unseen_dimensions`, `unseen_family`, `cross_hardware`) + Experiment H feature ablation + versioned joblib/JSON artifacts.
- **Phase 5 — Hardware-Aware Architecture Optimization:**
  - Dependency-preserving candidate search (`local_search`, `grid_search`, `random_search`) across MLP, CNN, Transformer, and Attention models.
  - Pareto frontier extraction, predicted vs empirically validated status, retraining notice.
  - Experiment G pruning vs aligned reshaping comparison (honestly labeled offline synthetic fallback when Fashion-MNIST is not cached).
- **Phase 6 — Native C++ & Optional CUDA Extensions:**
  - Native C++17 matrix multiplication benchmark compiled with GCC 16.1.1, `-O3 -march=native`, OpenMP 5.2, and CBLAS.
  - Optional CUDA kernel source (`matmul_cuda.cu`: naive, tiled shared-memory, `cublasSgemm`) provided in `native/cuda/`.
- **Phase 7 — Documentation, CI, Docker & Reproducibility:**
  - `README.md`, `docs/architecture.md`, `CONTRIBUTING.md`, `LICENSE` (MIT), `CITATION.cff`, `Dockerfile`, `docker-compose.yml`, `.github/workflows/ci.yml`, `.pre-commit-config.yaml`, `Makefile`.
  - Research docs: `methodology.md`, `hypotheses.md`, `related_work.md`, `limitations.md`, `paper_outline.md`.
  - Reproducible figure generator (`experiments/scripts/generate_figures.py`) producing PNG/SVG plots from exported CSVs.

## Pending / Unverified Features

- **Native CUDA C++ binary (`native/cuda/matmul_cuda.cu`):** `nvcc` / CUDA Toolkit compiler is not installed on PATH in this environment (PyTorch wheels ship runtime libraries only), so the `.cu` file could not be compiled or verified.
- **`torch.compile` runtime comparison (Exp I):** Skipped cleanly in the sandboxed test run because Inductor attempted to write cache files to a read-only path; expected to run normally on writable hosts (`TORCHINDUCTOR_CACHE_DIR` can be set).
- **Fashion-MNIST in Experiment G:** Not present locally in `./results/data` (no offline copy); Experiment G transparently used `synthetic_gaussian_clusters`.
- **PostgreSQL production run:** Schema supports PostgreSQL via `TENSORFIT_DATABASE_URL`, tested locally on SQLite WAL.
- **Multi-host cross-hardware generalization:** Tested CPU → RTX 4050 on one laptop host; multi-server/cluster evaluation remains future work.
- **Energy measurements:** Intentionally excluded; no power-metering claims made.

## Test Results

- **Pytest (`tests/` + `backend/tests/`):** 25 passed initially + 3 CUDA correctness tests passed (`28/28` total covering CPU + RTX 4050 CUDA).
- **Ruff:** `All checks passed!`
- **Frontend (`tsc -b && vite build`):** Passed with zero TypeScript errors.
- **Frontend Vitest:** `1 passed (1)`.

## Verified Research Findings (Host: Intel i5-13420H + RTX 4050 Laptop GPU, PyTorch 2.16.0+cu132)

### Native C++ MatMul (`256×256×256`, `-O3 -march=native`)
- `naive_ijk`: `10.1915 ms` (`3.29 GFLOPS`, err `2.38e-07`)
- `cache_friendly_ikj`: `1.1360 ms` (`29.54 GFLOPS`, err `0.00`)
- `cache_blocked_32`: `2.0697 ms` (`16.21 GFLOPS`, err `0.00`)
- `blocked_openmp` (12T): `0.7892 ms` (`42.51 GFLOPS`, err `0.00`)
- `cblas_sgemm` (Arch Netlib reference): `6.4205 ms` (`5.23 GFLOPS`, err `2.38e-07`)

### Experiment B — Performance Inversions (`inversions` preset, 176 configs per device)
- **CPU (i5-13420H, 4 threads, FP32):** 176/176 completed, **160 observed inversions (122 CI-separated)**. Notable examples:
  - `linear B=64`: `1023 (3.1433 ms)` → `1024 (0.4017 ms)`, **7.825× faster** (+0.2% params, CI-separated).
  - `linear B=8`: `497 (0.1324 ms)` → `512 (0.0274 ms)`, **4.835× faster** (+6.1% params, CI-separated).
  - `linear B=32`: `768 (1.2018 ms)` → `769 (0.1868 ms)`, **6.432× faster** (+0.3% params, CI-separated) — illustrates why divisibility alone is not a universal rule.
- **GPU (RTX 4050 Laptop, FP32):** 176/176 completed, **358 observed inversions (276 CI-separated)**. Notable examples:
  - `linear B=8`: `504 (0.1850 ms)` → `512 (0.0267 ms)`, **6.938× faster** (+3.2% params, CI-separated).
  - `linear B=64`: `768 (0.2295 ms)` → `769 (0.0408 ms)`, **5.623× faster** (+0.3% params, CI-separated).
  - `matmul B=32`: `63 (0.3344 ms)` → `65 (0.0617 ms)`, **5.418× faster** (+6.4% params, CI-separated).

### Alignment Neighbor Probe (`dim=497`, `linear`, `B=16`, `fp32`)
- **CPU:** `496 (0.0387 ms, 1.093×)` fastest; `497 (0.0423 ms)`.
- **RTX 4050 CUDA:** `480 (0.0270 ms, 2.690×)`, `496 (0.0312 ms, 2.326×)`, and **`520 (0.0317 ms, 2.290×, +4.6% params)`** all outperformed `497 (0.0725 ms)`.

### Latency Predictor (`hist_gradient_boosting`, 352 combined CPU + CUDA rows)
- `grouped_random`: MAE `1.7816 ms`, MdAPE `40.1%`, R² `0.897`, Spearman ρ `0.864`
- `unseen_dimensions`: MAE `8.8763 ms`, MdAPE `35.0%`, R² `0.642`, Spearman ρ `0.947`
- `unseen_family`: MAE `0.1132 ms`, MdAPE `70.6%`, R² `0.366`, Spearman ρ `0.362`
- `cross_hardware` (CPU → RTX 4050): MAE `15.9452 ms`, MdAPE `195.5%`, R² `-123.105`, Spearman ρ `0.811` (rank correlation transfers, absolute scale fails without target-device calibration).

### Runtime Comparison (Exp I, MLP, CPU, `B=16`)
- `pytorch_eager`: `0.2384 ms` steady-state (`0.0 ms` init)
- `onnxruntime`: `0.1261 ms` steady-state (**1.89× faster**, `90.4 ms` export/init, max err `9.31e-08`)

### Model Profiler (`mobilenet_v3_small`, CPU)
- E2E median: `7.7462 ms`; sum of layer hook timings: `7.2750 ms` (`0.94×` ratio); Chrome trace exported to `results/traces/`.

### Experiment G — Pruning vs Reshaping (CPU, `synthetic_gaussian_clusters`)
- `original_unaligned_497`: `507,447` params, `0.4228 ms` (`1.000×`)
- `conventional_pruned_397`: `365,647` params, `0.3186 ms` (`1.327×`)
- `hw_aware_pruned_384`: `348,682` params, `0.2974 ms` (**`1.422×`**)
- `hw_aware_reshaped_512`: `530,442` params, `0.4393 ms` (`0.963×`)

## Next Implementation Steps

1. Run larger multi-precision (FP16/BF16/INT8) and multi-operator (`conv2d`, `bmm`, `attention`) sweeps to expand the predictor training corpus.
2. Repeat CPU `768 vs 769` and CUDA `255 vs 512` measurements with clock-pinning / hardware counters (`perf` / Nsight Compute) to separate cache-set/MKL heuristics from DVFS jitter.
3. Cache Fashion-MNIST locally and re-run Experiment G to measure accuracy–latency trade-offs on a real vision dataset.
4. Add a second CPU/GPU host to evaluate genuine multi-device predictor calibration.
5. Expand `research/paper_outline.md` with full ablation and statistical significance tables once multi-host runs finish.
