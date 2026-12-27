"""Reproducible export formatters (CSV, JSON, YAML, Markdown) for experiments."""

from __future__ import annotations

import csv
import io
import json
from typing import Any

import yaml
from sqlalchemy.orm import Session

from tensorfit.persistence.models import Experiment


def serialize_experiment_full(session: Session, experiment_id: int) -> dict[str, Any]:
    exp = session.get(Experiment, experiment_id)
    if exp is None:
        raise ValueError(f"Experiment {experiment_id} not found")

    rows: list[dict[str, Any]] = []
    for cfg in exp.configurations:
        res = cfg.result
        row: dict[str, Any] = {
            "config_id": cfg.id,
            "config_hash": cfg.config_hash,
            "operation": cfg.operation,
            "device": cfg.device,
            "backend": cfg.backend,
            "precision": cfg.precision,
            "batch_size": cfg.batch_size,
            "m": cfg.m,
            "n": cfg.n,
            "k": cfg.k,
            "contiguous": cfg.contiguous,
            "num_threads": cfg.num_threads,
            "warmup_iters": cfg.warmup_iters,
            "measure_iters": cfg.measure_iters,
            "status": res.status if res else "pending",
            "skip_reason": res.skip_reason if res else None,
            "mean_ms": res.mean_ms if res else None,
            "median_ms": res.median_ms if res else None,
            "min_ms": res.min_ms if res else None,
            "max_ms": res.max_ms if res else None,
            "p95_ms": res.p95_ms if res else None,
            "p99_ms": res.p99_ms if res else None,
            "std_ms": res.std_ms if res else None,
            "iqr_ms": res.iqr_ms if res else None,
            "ci95_low_ms": res.ci95_low_ms if res else None,
            "ci95_high_ms": res.ci95_high_ms if res else None,
            "throughput_per_s": res.throughput_per_s if res else None,
            "effective_gflops": res.effective_gflops if res else None,
            "params_count": res.params_count if res else None,
            "flops_estimate": res.flops_estimate if res else None,
            "activation_bytes": res.activation_bytes if res else None,
            "arithmetic_intensity": res.arithmetic_intensity if res else None,
            "memory_delta_bytes": res.memory_delta_bytes if res else None,
            "peak_memory_bytes": res.peak_memory_bytes if res else None,
            "kernel_median_ms": res.kernel_median_ms if res else None,
            "h2d_transfer_ms": res.h2d_transfer_ms if res else None,
            "compile_time_ms": res.compile_time_ms if res else None,
            "numerical_max_abs_err": res.numerical_max_abs_err if res else None,
            "numerical_verified": res.numerical_verified if res else None,
            "input_strides": res.input_strides if res else [],
            "output_shape": res.output_shape if res else [],
        }
        rows.append(row)

    return {
        "manifest": {
            "experiment_id": exp.id,
            "name": exp.name,
            "experiment_type": exp.experiment_type,
            "preset": exp.preset,
            "description": exp.description,
            "hypothesis": exp.hypothesis,
            "status": exp.status,
            "seed": exp.seed,
            "config_hash": exp.config_hash,
            "git_commit": exp.git_commit,
            "created_at": exp.created_at.isoformat() if exp.created_at else None,
            "started_at": exp.started_at.isoformat() if exp.started_at else None,
            "completed_at": exp.completed_at.isoformat() if exp.completed_at else None,
            "config": exp.config_json,
            "summary": exp.summary_json,
        },
        "hardware": exp.hardware_profile.raw_json if exp.hardware_profile else None,
        "software": exp.software_env.raw_json if exp.software_env else None,
        "results": rows,
        "notes": [
            {
                "id": n.id,
                "title": n.title,
                "category": n.category,
                "hypothesis": n.hypothesis,
                "content": n.content,
                "tags": n.tags,
            }
            for n in exp.notes
        ],
    }


def export_experiment_csv(session: Session, experiment_id: int) -> str:
    payload = serialize_experiment_full(session, experiment_id)
    rows = payload["results"]
    if not rows:
        return ""
    buf = io.StringIO()
    flat_rows = []
    hw = payload["hardware"] or {}
    cpu = hw.get("cpu", {})
    gpus = hw.get("gpus", [])
    gpu_name = gpus[0].get("name") if gpus else None
    for row in rows:
        flat = dict(row)
        flat["experiment_id"] = experiment_id
        flat["cpu_model"] = cpu.get("model_name")
        flat["cpu_physical_cores"] = cpu.get("physical_cores")
        flat["cpu_logical_cores"] = cpu.get("logical_cores")
        flat["gpu_model"] = gpu_name
        flat["input_strides"] = json.dumps(flat["input_strides"])
        flat["output_shape"] = json.dumps(flat["output_shape"])
        flat_rows.append(flat)
    writer = csv.DictWriter(buf, fieldnames=list(flat_rows[0].keys()))
    writer.writeheader()
    writer.writerows(flat_rows)
    return buf.getvalue()


def export_experiment_json(session: Session, experiment_id: int) -> str:
    return json.dumps(serialize_experiment_full(session, experiment_id), indent=2, default=str)


def export_experiment_yaml(session: Session, experiment_id: int) -> str:
    return yaml.safe_dump(serialize_experiment_full(session, experiment_id), sort_keys=False)


def export_experiment_markdown(session: Session, experiment_id: int) -> str:
    payload = serialize_experiment_full(session, experiment_id)
    m = payload["manifest"]
    hw = payload["hardware"] or {}
    cpu = hw.get("cpu", {})
    gpus = hw.get("gpus", [])
    sw = payload["software"] or {}
    rows = payload["results"]

    lines = [
        f"# TensorFit Experiment Report — {m['name']} (#{m['experiment_id']})",
        "",
        f"- **Type / Preset:** `{m['experiment_type']}` / `{m.get('preset') or 'custom'}`",
        f"- **Status:** `{m['status']}`",
        f"- **Config Hash:** `{m['config_hash']}` | **Seed:** `{m['seed']}` | **Git Commit:** `{m.get('git_commit') or 'unavailable'}`",
        f"- **CPU:** {cpu.get('model_name') or 'unknown'} ({cpu.get('physical_cores')}C / {cpu.get('logical_cores')}T, {cpu.get('blas_backend') or 'BLAS unknown'})",
        f"- **GPU:** {gpus[0].get('name') if gpus else 'None detected'}",
        f"- **Software:** Python {sw.get('python_version')}, PyTorch {sw.get('pytorch_version')}, ORT {sw.get('onnxruntime_version')}, CUDA {sw.get('cuda_version') or 'N/A'}",
        "",
    ]
    if m.get("hypothesis"):
        lines.extend(["## Hypothesis", "", m["hypothesis"], ""])

    completed = [r for r in rows if r["status"] == "completed"]
    skipped = [r for r in rows if r["status"] == "skipped"]
    lines.extend(
        [
            "## Summary",
            "",
            f"- Total configurations: {len(rows)} (completed: {len(completed)}, skipped: {len(skipped)})",
        ]
    )
    summary = m.get("summary") or {}
    if "inversions_count" in summary:
        lines.append(f"- Observed performance inversions: {summary['inversions_count']} (CI-separated: {summary.get('inversions_ci_separated', 0)})")
    if summary.get("max_inversion_speedup"):
        lines.append(f"- Largest observed inversion speedup: {summary['max_inversion_speedup']:.3f}x")
    lines.extend(["", "## Measurements (first 40 completed rows)", ""])
    lines.append("| Op | Device | Precision | Batch | M×N×K | Contig | Median (ms) | 95% CI | GFLOPS | Params | Verified |")
    lines.append("|---|---|---|---|---|---|---|---|---|---|---|")
    for r in completed[:40]:
        ci = f"[{r['ci95_low_ms']:.4f}, {r['ci95_high_ms']:.4f}]" if r["ci95_low_ms"] is not None else "—"
        gf = f"{r['effective_gflops']:.2f}" if r["effective_gflops"] is not None else "—"
        lines.append(
            f"| {r['operation']} | {r['device']} | {r['precision']} | {r['batch_size']} "
            f"| {r['m']}×{r['n']}×{r['k']} | {r['contiguous']} | {r['median_ms']:.4f} | {ci} "
            f"| {gf} | {r['params_count'] or 0} | {r['numerical_verified']} |"
        )
    if skipped:
        lines.extend(["", "## Skipped Configurations", ""])
        for r in skipped[:20]:
            lines.append(f"- `{r['operation']}` {r['device']} {r['precision']} B={r['batch_size']} ({r['m']}×{r['n']}×{r['k']}): {r['skip_reason']}")

    lines.extend(
        [
            "",
            "## Measurement Limitations",
            "",
            "Results reflect the captured hardware/software environment at run time and may be affected by CPU/GPU frequency scaling, thermal throttling, background OS processes, BLAS/kernel dispatch heuristics, and timer resolution.",
            "",
        ]
    )
    return "\n".join(lines)
