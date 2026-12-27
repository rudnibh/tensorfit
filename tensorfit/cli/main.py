"""Standalone research CLI for TensorFit (runs without starting the web server)."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

import typer
import yaml
from rich.console import Console
from rich.progress import BarColumn, Progress, SpinnerColumn, TextColumn, TimeElapsedColumn
from rich.table import Table

from tensorfit.analysis import analyze_pytorch_model, benchmark_alignment_candidates
from tensorfit.benchmarking import PRESETS, get_preset_config, run_benchmark_experiment
from tensorfit.benchmarking.runtime_compare import compare_runtimes
from tensorfit.hardware import capture_environment_snapshot
from tensorfit.models import build_builtin_model, list_builtin_models
from tensorfit.optimization import run_pruning_comparison, search_architecture_candidates
from tensorfit.persistence import (
    Experiment,
    export_experiment_csv,
    export_experiment_json,
    export_experiment_markdown,
    export_experiment_yaml,
    get_db_manager,
)
from tensorfit.prediction import train_and_evaluate_predictor
from tensorfit.profiling import profile_pytorch_model

app = typer.Typer(
    name="tensorfit",
    help="TensorFit — Hardware-aware neural network optimization and latency prediction.",
    no_args_is_help=True,
)
experiment_app = typer.Typer(help="Run or inspect YAML-configured experiments.")
predictor_app = typer.Typer(help="Train and evaluate latency prediction models.")
app.add_typer(experiment_app, name="experiment")
app.add_typer(predictor_app, name="predictor")

console = Console()


@app.command("hardware")
def hardware_cmd(json_out: bool = typer.Option(False, "--json", help="Print raw JSON snapshot.")) -> None:
    """Detect and display CPU, GPU, and software environment capabilities."""
    snap = capture_environment_snapshot()
    if json_out:
        console.print_json(json.dumps(snap.to_dict()))
        return

    cpu = snap.cpu
    t = Table(title="TensorFit Hardware & Software Environment", show_header=True)
    t.add_column("Category", style="cyan")
    t.add_column("Field", style="bold")
    t.add_column("Detected Value")

    t.add_row("CPU", "Model", cpu.model_name or "Unavailable")
    t.add_row("CPU", "Architecture", cpu.architecture)
    t.add_row("CPU", "Cores (Physical / Logical)", f"{cpu.physical_cores} / {cpu.logical_cores}")
    t.add_row("CPU", "Instruction Sets", ", ".join(cpu.instruction_sets) or "None detected")
    t.add_row("CPU", "RAM (Avail / Total GiB)", f"{(cpu.available_ram_bytes or 0)/(1024**3):.2f} / {(cpu.total_ram_bytes or 0)/(1024**3):.2f}")
    t.add_row("CPU", "Cache Sizes", ", ".join(f"{k}={v}" for k, v in cpu.cache_sizes.items()) or "Unavailable")
    t.add_row("CPU", "PyTorch Threads", f"{cpu.pytorch_num_threads} (interop: {cpu.pytorch_interop_threads})")
    t.add_row("CPU", "BLAS Backend", cpu.blas_backend or "Unavailable")

    if snap.gpus:
        for g in snap.gpus:
            t.add_row(f"GPU {g.index}", "Model", g.name or "Unknown")
            t.add_row(f"GPU {g.index}", "Memory (GiB)", f"{(g.free_memory_bytes or 0)/(1024**3):.2f} / {(g.total_memory_bytes or 0)/(1024**3):.2f}")
            t.add_row(f"GPU {g.index}", "PyTorch CUDA", str(g.cuda_available_in_torch))
            t.add_row(f"GPU {g.index}", "Compute Cap / SMs", f"{g.compute_capability or 'N/A'} / {g.multiprocessor_count or 'N/A'}")
            t.add_row(f"GPU {g.index}", "Precisions", ", ".join(g.supported_precisions) or "Unknown")
            if g.temperature_c is not None:
                t.add_row(f"GPU {g.index}", "Temp / Util", f"{g.temperature_c:.0f} C / {g.utilization_pct or 0:.0f}%")
    else:
        t.add_row("GPU", "Status", "No GPU detected (CPU-only mode)")

    sw = snap.software
    t.add_row("Software", "OS / Kernel", f"{sw.os_name} {sw.os_release}")
    t.add_row("Software", "Python / NumPy", f"{sw.python_version} / {sw.numpy_version}")
    t.add_row("Software", "PyTorch / CUDA / cuDNN", f"{sw.pytorch_version or 'N/A'} / {sw.cuda_version or 'N/A'} / {sw.cudnn_version or 'N/A'}")
    t.add_row("Software", "ONNX Runtime", f"{sw.onnxruntime_version or 'N/A'} ({', '.join(sw.onnxruntime_providers)})")
    t.add_row("Software", "Backends", ", ".join(sw.execution_backends))
    t.add_row("Snapshot", "Fingerprint", snap.fingerprint)
    console.print(t)


@app.command("benchmark")
def benchmark_cmd(
    device: str = typer.Option("cpu", "--device", help="Target device: cpu or cuda."),
    preset: str = typer.Option("alignment", "--preset", help=f"Preset name: {', '.join(sorted(PRESETS))}"),
    seed: int = typer.Option(42, "--seed", help="Random seed."),
    threads: int = typer.Option(4, "--threads", help="CPU thread count."),
    measure_iters: int | None = typer.Option(None, "--iters", help="Override measured iterations."),
    warmup_iters: int | None = typer.Option(None, "--warmup", help="Override warmup iterations."),
) -> None:
    """Run a matrix/operator benchmark sweep and persist results to SQLite/PostgreSQL."""
    cfg = get_preset_config(preset)
    cfg["preset"] = preset
    cfg["devices"] = [device]
    cfg["seed"] = seed
    cfg["num_threads"] = threads
    if measure_iters is not None:
        cfg["measure_iters"] = measure_iters
    if warmup_iters is not None:
        cfg["warmup_iters"] = warmup_iters

    with Progress(
        SpinnerColumn(),
        TextColumn("[progress.description]{task.description}"),
        BarColumn(),
        TextColumn("{task.completed}/{task.total}"),
        TimeElapsedColumn(),
        console=console,
    ) as progress:
        task = progress.add_task(f"Running {preset} on {device}...", total=1)

        def _on_prog(info: dict[str, Any]) -> None:
            progress.update(task, total=info["total"], completed=info["completed"])

        result = run_benchmark_experiment(cfg, on_progress=_on_prog)

    s = result["summary"]
    console.print(f"[bold green]Experiment #{result['experiment_id']}[/] status={result['status']}")
    console.print(
        f"Completed: {s['completed_configs']} | Skipped: {s['skipped_configs']} | Errors: {s['error_configs']}"
    )
    console.print(
        f"Performance inversions observed: {s['inversions_count']} (CI-separated: {s['inversions_ci_separated']})"
    )
    if s.get("top_inversions"):
        top = Table(title="Top Observed Performance Inversions (Larger Params & FLOPs, Faster Latency)")
        top.add_column("Op")
        top.add_column("Batch")
        top.add_column("Smaller → Larger")
        top.add_column("Params Δ")
        top.add_column("Speedup")
        top.add_column("CI Separated")
        for inv in s["top_inversions"][:8]:
            gk = inv["group_key"]
            top.add_row(
                str(gk["operation"]),
                str(gk["batch_size"]),
                f"{inv['smaller_dim']} ({inv['smaller_median_ms']:.4f}ms) → {inv['larger_dim']} ({inv['larger_median_ms']:.4f}ms)",
                f"+{inv['params_increase_pct']:.1f}%",
                f"{inv['latency_speedup']:.3f}x",
                "Yes" if inv["ci_separated"] else "No",
            )
        console.print(top)


@app.command("analyze")
def analyze_cmd(
    model: str = typer.Option("resnet18", "--model", help="Built-in model name or path to .onnx file."),
    batch_size: int | None = typer.Option(None, "--batch-size"),
    hidden_dim: int | None = typer.Option(None, "--hidden-dim", help="Override MLP hidden_dim."),
) -> None:
    """Analyze a built-in PyTorch model or safe ONNX file."""
    path = Path(model)
    if path.suffix.lower() == ".onnx" and path.exists():
        from tensorfit.analysis import analyze_onnx_model

        res = analyze_onnx_model(path)
    else:
        cfg: dict[str, Any] = {}
        if hidden_dim is not None:
            cfg["hidden_dim"] = hidden_dim
        mod, in_shape, meta = build_builtin_model(model, batch_size=batch_size, config=cfg)
        res = analyze_pytorch_model(mod, in_shape, name=model, family=meta["family"])

    console.print(f"[bold]{res['name']}[/] | params={res['total_params']:,} | est. FLOPs={res['estimated_flops']:,.0f} | layers={res['layer_count']}")
    table = Table(title="Layer Breakdown (First 20)")
    table.add_column("Layer")
    table.add_column("Type")
    table.add_column("Output Shape")
    table.add_column("Params", justify="right")
    table.add_column("Est. FLOPs", justify="right")
    table.add_column("Alignment")
    for layer in res["layers"][:20]:
        issue = layer["alignment_flags"].get("potential_issue") or "ok"
        table.add_row(layer["layer_name"], layer["layer_type"], str(layer["output_shape"]), f"{layer['params_count']:,}", f"{layer['estimated_flops']:,.0f}", issue)
    console.print(table)


@app.command("profile")
def profile_cmd(
    model: str = typer.Option("mobilenet_v3_small", "--model"),
    device: str = typer.Option("cpu", "--device"),
    batch_size: int | None = typer.Option(None, "--batch-size"),
    iters: int = typer.Option(15, "--iters"),
) -> None:
    """Run layer-wise profiling with PyTorch Profiler and export Chrome trace."""
    mod, in_shape, meta = build_builtin_model(model, batch_size=batch_size)
    res = profile_pytorch_model(mod, in_shape, name=model, family=meta["family"], device=device, measure_iters=iters)
    console.print(
        f"[bold]{model}[/] ({res['device']}) | E2E median: {res['measured_e2e_median_ms']:.4f} ms | "
        f"Sum of layer hooks: {res['sum_layer_hook_ms']:.4f} ms (overhead ratio {res['hook_overhead_ratio']:.2f}x)"
    )
    if res.get("trace_path"):
        console.print(f"Chrome trace saved: {res['trace_path']}")
    table = Table(title="Slowest Layers")
    table.add_column("Layer")
    table.add_column("Type")
    table.add_column("Latency (ms)", justify="right")
    table.add_column("% Hook Total", justify="right")
    table.add_column("Hint")
    for layer in res["slowest_layers"]:
        table.add_row(layer["layer_name"], layer["layer_type"], f"{layer['measured_latency_ms']:.4f}", f"{layer['latency_pct']:.1f}%", layer["bottleneck_hint"])
    console.print(table)


@app.command("align")
def align_cmd(
    dim: int = typer.Option(497, "--dim"),
    batch_size: int = typer.Option(16, "--batch-size"),
    device: str = typer.Option("cpu", "--device"),
    precision: str = typer.Option("fp32", "--precision"),
) -> None:
    """Benchmark an original dimension alongside nearby aligned candidates."""
    res = benchmark_alignment_candidates(dim, batch_size=batch_size, device=device, precision=precision)
    table = Table(title=f"Alignment Neighbors around dim={dim} ({device}, {precision})")
    table.add_column("Dim")
    table.add_column("Median (ms)", justify="right")
    table.add_column("Speedup", justify="right")
    table.add_column("Params Δ", justify="right")
    table.add_column("GFLOPS", justify="right")
    for c in res["candidates"]:
        mark = " *" if c["is_original"] else ""
        lat = f"{c['median_ms']:.4f}" if c.get("median_ms") is not None else "skipped"
        sp = f"{c.get('speedup_vs_original', 1.0):.3f}x" if c.get("median_ms") is not None else "—"
        pd_pct = f"{c.get('params_delta_pct', 0.0):+.1f}%"
        gf = f"{c['effective_gflops']:.1f}" if c.get("effective_gflops") is not None else "—"
        table.add_row(f"{c['dim']}{mark}", lat, sp, pd_pct, gf)
    console.print(table)


@app.command("optimize")
def optimize_cmd(
    model: str = typer.Option("mlp", "--model"),
    objective: str = typer.Option("latency", "--objective"),
    device: str = typer.Option("cpu", "--device"),
    batch_size: int = typer.Option(16, "--batch-size"),
    budget: int = typer.Option(10, "--budget"),
) -> None:
    """Search and empirically validate hardware-aware architecture candidates."""
    res = search_architecture_candidates(
        model, objective=objective, device=device, batch_size=batch_size, budget=budget
    )
    console.print(
        f"Baseline median latency: [bold]{res['baseline']['median_ms']:.4f} ms[/] | params: {res['baseline']['params']:,}"
    )
    table = Table(title="Candidate Architectures")
    table.add_column("Name")
    table.add_column("Type")
    table.add_column("Latency (ms)", justify="right")
    table.add_column("Speedup", justify="right")
    table.add_column("Params Δ", justify="right")
    table.add_column("Pareto")
    table.add_column("Status")
    for c in res["candidates"]:
        lat = f"{c['effective_latency_ms']:.4f}" if c.get("effective_latency_ms") else "—"
        sp = f"{c['speedup_vs_original']:.3f}x" if c.get("speedup_vs_original") else "—"
        table.add_row(c["architecture_name"], c["modification_type"], lat, sp, f"{c['params_delta_pct']:+.1f}%", "★" if c["is_pareto"] else "", c["validation_status"])
    console.print(table)


@app.command("pruning")
def pruning_cmd(
    dataset: str = typer.Option("fashion_mnist", "--dataset"),
    device: str = typer.Option("cpu", "--device"),
    epochs: int = typer.Option(3, "--epochs"),
) -> None:
    """Run Experiment G: conventional vs hardware-aware structured pruning & reshaping."""
    res = run_pruning_comparison(dataset=dataset, device=device, epochs=epochs)
    console.print(f"Dataset used: [bold]{res['dataset_used']}[/] | Device: {res['device']}")
    table = Table(title="Experiment G — Pruning & Reshaping Comparison")
    table.add_column("Variant")
    table.add_column("Width")
    table.add_column("Params", justify="right")
    table.add_column("Accuracy", justify="right")
    table.add_column("Latency (ms)", justify="right")
    table.add_column("Speedup", justify="right")
    for v in res["variants"]:
        table.add_row(v["variant"], str(v["hidden_dim"]), f"{v['params']:,}", f"{v['accuracy']*100:.2f}%", f"{v['median_ms']:.4f}", f"{v['speedup_vs_original']:.3f}x")
    console.print(table)


@app.command("runtimes")
def runtimes_cmd(
    model: str = typer.Option("mlp", "--model"),
    device: str = typer.Option("cpu", "--device"),
    batch_size: int = typer.Option(16, "--batch-size"),
) -> None:
    """Run Experiment I: PyTorch eager vs torch.compile vs ONNX Runtime."""
    res = compare_runtimes(model, device=device, batch_size=batch_size)
    table = Table(title=f"Runtime Comparison — {model} ({res['device']}, B={batch_size})")
    table.add_column("Backend")
    table.add_column("Status")
    table.add_column("Init/Compile (ms)", justify="right")
    table.add_column("Steady Median (ms)", justify="right")
    table.add_column("Max Err vs Eager", justify="right")
    for r in res["runtimes"]:
        if r["status"] == "completed":
            table.add_row(r["backend"], "ok", f"{r['init_or_compile_ms']:.1f}", f"{r['summary']['median_ms']:.4f}", f"{r['max_abs_err_vs_eager']:.2e}")
        else:
            table.add_row(r["backend"], "skipped", "—", "—", r.get("reason", ""))
    console.print(table)


@experiment_app.command("run")
def experiment_run_cmd(config: Path = typer.Option(..., "--config", exists=True)) -> None:
    """Run an experiment defined in a YAML configuration file."""
    cfg = yaml.safe_load(config.read_text(encoding="utf-8"))
    if not isinstance(cfg, dict):
        raise typer.BadParameter("YAML configuration must be a mapping.")
    result = run_benchmark_experiment(cfg)
    console.print_json(json.dumps(result))


@predictor_app.command("train")
def predictor_train_cmd(
    dataset: Path | None = typer.Option(None, "--dataset", help="CSV dataset path (defaults to DB measurements)."),
    algorithm: str = typer.Option("hist_gradient_boosting", "--algorithm"),
    experiment_id: int | None = typer.Option(None, "--experiment-id"),
) -> None:
    """Train a latency predictor on exported CSV or stored experiment results."""
    records: list[dict[str, Any]] = []
    if dataset is not None:
        with dataset.open(encoding="utf-8") as fh:
            for row in csv.DictReader(fh):
                if row.get("median_ms") in (None, ""):
                    continue
                records.append(row)
    else:
        db = get_db_manager()
        with db.session() as sess:
            from tensorfit.persistence.exporters import serialize_experiment_full

            q = sess.query(Experiment)
            if experiment_id is not None:
                q = q.filter(Experiment.id == experiment_id)
            for exp in q.all():
                data = serialize_experiment_full(sess, exp.id)
                cpu = (data["hardware"] or {}).get("cpu", {})
                for row in data["results"]:
                    if row["status"] == "completed":
                        row["cpu_physical_cores"] = cpu.get("physical_cores")
                        row["cpu_logical_cores"] = cpu.get("logical_cores")
                        row["cache_sizes"] = cpu.get("cache_sizes")
                        records.append(row)

    res = train_and_evaluate_predictor(records, algorithm=algorithm)
    console.print(f"Trained predictor [bold]{res['name']}[/] (ID={res['model_id']}) on {res['training_rows']} rows")
    for strat, ev in res["evaluations"].items():
        if ev.get("status") != "completed":
            console.print(f"  - {strat}: unavailable ({ev.get('notes')})")
            continue
        m = ev["metrics"]
        console.print(
            f"  - {strat}: MAE={m['mae_ms']:.4f}ms | MdAPE={m['mdape_pct']:.1f}% | R2={m['r2_score']:.3f} | rho={m['spearman_rho']:.3f}"
        )


@app.command("export")
def export_cmd(
    experiment_id: int = typer.Option(..., "--experiment-id"),
    fmt: str = typer.Option("csv", "--format", help="csv, json, yaml, or md"),
    out: Path | None = typer.Option(None, "--out"),
) -> None:
    """Export an experiment dataset or research summary."""
    db = get_db_manager()
    with db.session() as sess:
        if fmt == "csv":
            content = export_experiment_csv(sess, experiment_id)
        elif fmt == "json":
            content = export_experiment_json(sess, experiment_id)
        elif fmt == "yaml":
            content = export_experiment_yaml(sess, experiment_id)
        elif fmt in {"md", "markdown"}:
            content = export_experiment_markdown(sess, experiment_id)
        else:
            raise typer.BadParameter("Format must be one of: csv, json, yaml, md")
    if out:
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(content, encoding="utf-8")
        console.print(f"Exported to {out}")
    else:
        console.print(content)


@app.command("models")
def models_cmd() -> None:
    """List built-in neural network architectures."""
    for m in list_builtin_models():
        console.print(f"- [bold]{m['name']}[/] ({m['family']}): {m['description']}")


if __name__ == "__main__":
    app()
