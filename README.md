<div align="center">

<h1>TensorFit</h1>

<p><em>Why can a bigger AI model sometimes run faster than a smaller one?</em></p>

<p>
  <a href="LICENSE"><img alt="License: MIT" src="https://img.shields.io/badge/license-MIT-867070?style=flat-square" /></a>
  <img alt="Python 3.11+" src="https://img.shields.io/badge/python-3.11%2B-D5B4B4?style=flat-square&labelColor=867070" />
  <img alt="PyTorch" src="https://img.shields.io/badge/pytorch-2.2%2B-E4D0D0?style=flat-square&labelColor=867070" />
  <img alt="CPU & GPU" src="https://img.shields.io/badge/runs%20on-CPU%20%7C%20NVIDIA%20GPU-F5EBEB?style=flat-square&labelColor=867070" />
</p>

<p>
  A simple tool for timing neural networks on your own computer,<br />
  spotting surprising slowdowns, and picking layer sizes that actually run faster.
</p>

<br />

<img src="docs/screenshots/overview.png" alt="TensorFit Overview" width="100%" />

</div>

<br />

## The idea, in plain English

Most people assume that making an AI model smaller automatically makes it faster. In real life, computer chips do not always work that way.

Think of moving boxes with a truck that holds **8 boxes at a time**:
- **512 boxes** fill **64 trucks** evenly.
- **497 boxes** leave the last truck awkward and half-empty, forcing extra cleanup steps.

Inside a laptop or graphics card, math works in fixed-size chunks just like that truck. Because of how memory and chip instructions are packed, a layer with **512 neurons** can sometimes finish much faster than a slightly smaller layer with **497 neurons** — even though it has *more* math to do.

**TensorFit** tests this directly on your own computer. It runs timed experiments over and over, checks that the answers are still mathematically correct, saves every run in a local database, and shows clear charts so you can see what is actually fast on *your* hardware instead of guessing.

---

## A quick tour

<table>
  <tr>
    <td width="50%" valign="top">
      <img src="docs/screenshots/alignment.png" alt="Alignment Explorer" width="100%" />
      <p align="center"><sub><strong>Alignment Explorer</strong> — see jagged speed jumps across different layer sizes and batch sizes.</sub></p>
    </td>
    <td width="50%" valign="top">
      <img src="docs/screenshots/predictor.png" alt="Prediction Lab" width="100%" />
      <p align="center"><sub><strong>Prediction Lab</strong> — check how closely a trained model guesses real run times.</sub></p>
    </td>
  </tr>
</table>

What each tab in the app lets you do:

- **Overview** — your computer's chip specs, past test counts, and the biggest surprises found so far.
- **Benchmark Lab** — pick layer sizes, click run, watch live progress, and cancel anytime.
- **Alignment Explorer** — compare a layer size (like `497`) against its round neighbors (`480`, `496`, `512`, `520`) on your actual machine.
- **Model Analyzer** — inspect built-in models (or upload a safe `.onnx` model file) to see which layers take the most time.
- **Optimizer** — search for slightly adjusted layer sizes that run faster without blowing up model size.
- **Prediction Lab** — train a simple estimator to predict how fast a layer will run before timing it.
- **Workspace** — jot down notes, compare PyTorch against ONNX Runtime and a native C++ baseline, and export CSV/JSON/Markdown reports.
- **System** — check your exact CPU, graphics card, memory, and installed library versions.

---

## What we actually found on a laptop

These numbers were recorded on a laptop with a **13th Gen Intel Core i5-13420H** (normal processor, CPU) and an **NVIDIA GeForce RTX 4050 Laptop GPU** (graphics card). All raw measurements are saved in [`results/`](results/).

### Bigger was genuinely faster

Out of 176 tests on each chip, we found dozens of clear cases where a slightly **larger** layer finished dramatically faster than a smaller one — even after repeating each test to rule out flukes (95% confidence ranges did not overlap).

| Chip | Surprise cases found | Example (`smaller` → `larger`) | Extra size | How much faster |
|---|---:|---|---:|---:|
| Intel i5 CPU | 160 (122 clear) | 1023 (`3.14 ms`) → 1024 (`0.40 ms`) | +0.2% | **7.8× faster** |
| Intel i5 CPU | — | 497 (`0.13 ms`) → 512 (`0.027 ms`) | +6.1% | **4.8× faster** |
| RTX 4050 GPU | 358 (276 clear) | 504 (`0.185 ms`) → 512 (`0.027 ms`) | +3.2% | **6.9× faster** |
| RTX 4050 GPU | — | 768 (`0.230 ms`) → 769 (`0.041 ms`) | +0.3% | **5.6× faster** |

*(1 ms = one thousandth of a second.)*

Notice that last row: **`769` beat `768`**! That is a great reminder that "just pick a round number" is not always enough — chips have quirks you only catch by actually timing them.

<table>
  <tr>
    <td width="52%" valign="top">
      <img src="results/figures/cpu/latency_vs_dimension.png" alt="CPU latency vs layer size" width="100%" />
      <p align="center"><sub>Sharp spikes and drops on the laptop CPU as layer size grows (error bars show variation across repeats).</sub></p>
    </td>
    <td width="48%" valign="top">
      <img src="results/figures/cuda/batch_dim_heatmap.png" alt="GPU heatmap" width="100%" />
      <p align="center"><sub>On the RTX 4050 GPU, lighter tiles ran faster and darker tiles ran slower. Notice how the best size changes with batch size (how many items are processed together).</sub></p>
    </td>
  </tr>
</table>

### Can a helper model predict run time?

We trained a machine learning estimator on **352 real timed runs** (mixing CPU and GPU tests) and tested how well it guessed run times it had never seen before:

- **Similar tests on the same hardware:** pretty accurate — tracks real times closely (`R² = 0.90`, where `1.0` is perfect).
- **Brand-new layer sizes:** still good at ranking what is faster vs. slower, though exact milliseconds drift a bit (`R² = 0.64`).
- **Brand-new layer types:** noticeably harder (`R² = 0.37`).
- **Trained on CPU, tested on GPU:** it still roughly knew *which* layers were heavier, **but got the actual speed completely wrong** (`R² < 0`). You still need measurements from the real chip you plan to run on.

### Two quick speed checks

- **PyTorch vs. ONNX Runtime:** Running the same small network on the CPU took `0.24 ms` in standard PyTorch and **`0.13 ms`** in ONNX Runtime (almost **2× faster**, after a one-time `90 ms` setup step).
- **Writing C++ from scratch:** Multiplying two `256 × 256` grids took `10.19 ms` the naive way, `1.14 ms` just by reordering the loops so memory reads stay close together, and **`0.79 ms`** when split across all CPU threads.

---

## Try it yourself

Works on normal laptops with just a CPU — a graphics card is optional and detected automatically.

### 1. Install

```bash
uv venv --python 3.12 .venv

# Laptop / CPU only
uv pip install --python .venv/bin/python --extra-index-url https://download.pytorch.org/whl/cpu -e ".[api,dev]"

# Or if you have an NVIDIA GPU
uv pip install --python .venv/bin/python -e ".[api,dev]"
```

### 2. Open the dashboard

Run these two commands in separate terminals:

```bash
# Terminal 1: starts the backend and benchmark runner
.venv/bin/uvicorn backend.app.main:app --reload --port 8000

# Terminal 2: starts the web interface
cd frontend && npm install && npm run dev
```

Then open `http://localhost:5173` in your browser. (Or run `docker compose up --build` if you prefer Docker.)

### 3. Or use the terminal directly (no browser needed)

```bash
tensorfit hardware                              # show your CPU, GPU, and memory
tensorfit benchmark --device cpu --preset quick # run a short timing test
tensorfit align --dim 497 --batch-size 16       # compare 497 with nearby sizes
tensorfit analyze --model resnet18              # list layers of a well-known model
tensorfit optimize --model mlp                  # look for faster layer widths
tensorfit export --experiment-id 2 --format csv # save your numbers to a spreadsheet
```

Want to test the optional C++ speed comparison too?

```bash
make build-cpp
./native/cpp/build/matmul_bench 256 256 256 8
```

---

## How the project is organized

```text
tensorfit/      The core engine: timing, stats, model checks, predictor, CLI
backend/        Web API that runs benchmarks in a separate background worker
frontend/       The interactive web dashboard
native/         Optional C++ and CUDA matrix-multiply comparisons
experiments/    Ready-to-run test configs and chart-making scripts
research/       Detailed methods, hypotheses, papers cited, and paper outline
results/        Saved CSV spreadsheets and generated charts
docs/           Architecture notes and app screenshots
```

---

## Good to know

- **Every laptop is a bit different.** Heat, battery-saver mode, and other open apps can nudge timings around, so repeating tests helps.
- **No battery/wattage claims.** TensorFit times speed, not electricity usage.
- **Changing a model's size means retraining it.** If you swap a `497`-neuron layer for `512` neurons, a pretrained model has to be retrained or fine-tuned before you can trust its accuracy again.
- **Safe file uploads.** The analyzer only accepts `.onnx` model files — it will refuse risky Python pickle files.
- **Optional GPU code.** The sample CUDA source file (`native/cuda/matmul_cuda.cu`) is included for reference, but requires installing NVIDIA's `nvcc` compiler to build.

For the full technical write-up, see [`research/methodology.md`](research/methodology.md), [`research/limitations.md`](research/limitations.md), and [`PROJECT_STATUS.md`](PROJECT_STATUS.md).

## License

MIT — see [`LICENSE`](LICENSE).
