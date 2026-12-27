# TensorFit System Architecture

## Layer Separation

1. **`tensorfit/` (Pure Scientific Library + CLI):**
   - Zero dependency on FastAPI or React.
   - Independently importable and runnable via `tensorfit` CLI.
   - Enforces timing isolation, numerical verification, leak-free ML splitting, and SQLAlchemy persistence.
2. **`backend/` (API Gateway + Isolated Worker):**
   - Thin FastAPI layer exposing REST endpoints and WebSocket `/ws/experiments/{id}`.
   - `BenchmarkWorkerManager` executes sweeps sequentially inside a dedicated child subprocess (`backend.app.services.worker_runner`) so concurrent web requests never contend for CPU/GPU cache during timing.
3. **`frontend/` (Research UI):**
   - React 19 + TypeScript + Vite + Tailwind CSS v4 + Recharts + Framer Motion + Lucide.
   - Light & dark pastel palettes with accessible ink variants, JetBrains Mono for measurements, SVG/PNG chart export, and honest empty states.
4. **`native/` (Optional Low-Level Extensions):**
   - C++17 matrix multiplication baseline (`CMake`, OpenMP, CBLAS detection).
   - Optional CUDA reference (`naive`, shared-memory tiled, `cublasSgemm`) skipped cleanly when `nvcc` is unavailable.

## Security & Safety Guarantees

- Uploaded models are restricted to `.onnx` protobuf files with a configurable size cap (`TENSORFIT_MAX_UPLOAD_MB`, default 50 MB).
- Untrusted pickle/PyTorch `.pt`/`.pth` deserialization and arbitrary Python code execution are strictly refused.
- Pretrained weights are never silently mutated during optimization; reshaped candidates are explicitly marked `requires_retraining: true`.
