"""Layer-wise performance profiler using PyTorch Profiler and timed forward hooks."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

import numpy as np

from tensorfit.analysis.analyzer import analyze_pytorch_model
from tensorfit.config import get_settings


def _classify_hint(layer: dict[str, Any], median_ms: float, total_ms: float) -> str:
    pct = (median_ms / total_ms * 100.0) if total_ms > 0 else 0.0
    ai = layer.get("arithmetic_intensity")
    align = layer.get("alignment_flags") or {}
    if not align.get("contiguous", True):
        return "potential_layout_conversion_overhead"
    if align.get("potential_issue") == "unaligned_inner_dim" and pct >= 5.0:
        return "potential_alignment_inefficiency"
    if median_ms > 0 and layer.get("estimated_flops", 0.0) < 5e5 and pct >= 3.0:
        return "small_op_overhead_candidate"
    if ai is not None:
        if ai < 4.0:
            return "potential_memory_bound_candidate"
        if ai > 64.0:
            return "potential_compute_bound_candidate"
    return "balanced_or_insufficient_evidence"


def profile_pytorch_model(
    model: Any,
    input_shape: list[int],
    *,
    name: str = "model",
    family: str = "custom",
    device: str = "cpu",
    warmup_iters: int = 5,
    measure_iters: int = 15,
    export_trace: bool = True,
    trace_name: str | None = None,
) -> dict[str, Any]:
    """Profile end-to-end latency, per-layer hook timings, and PyTorch Profiler operator summary."""
    import torch
    import torch.nn as nn

    target = "cuda" if device == "cuda" and torch.cuda.is_available() else "cpu"
    model_eval = model.eval().to(target)
    dummy = torch.randn(*input_shape, device=target)

    analysis = analyze_pytorch_model(
        model.cpu(), input_shape, name=name, family=family, dtype_str="float32"
    )
    model_eval = model.eval().to(target)

    # 1. End-to-end timing (without hook overhead)
    e2e_samples: list[float] = []
    with torch.inference_mode():
        for _ in range(max(1, warmup_iters)):
            _ = model_eval(dummy)
        if target == "cuda":
            torch.cuda.synchronize()
        for _ in range(max(1, measure_iters)):
            t0 = time.perf_counter_ns()
            _ = model_eval(dummy)
            if target == "cuda":
                torch.cuda.synchronize()
            e2e_samples.append((time.perf_counter_ns() - t0) / 1e6)
    e2e_median_ms = float(np.median(e2e_samples))

    # 2. Per-layer forward hook timing (note: includes hook overhead, non-additive with fused ops)
    layer_timings: dict[str, list[float]] = {}
    start_times: dict[str, int] = {}
    handles: list[Any] = []

    def _pre(lname: str) -> Any:
        def fn(_m: nn.Module, _inp: Any) -> None:
            if target == "cuda":
                torch.cuda.synchronize()
            start_times[lname] = time.perf_counter_ns()

        return fn

    def _post(lname: str) -> Any:
        def fn(_m: nn.Module, _inp: Any, _out: Any) -> None:
            if target == "cuda":
                torch.cuda.synchronize()
            dt = (time.perf_counter_ns() - start_times[lname]) / 1e6
            layer_timings.setdefault(lname, []).append(dt)

        return fn

    for layer_name, mod in model_eval.named_modules():
        if not layer_name:
            continue
        is_leaf = len(list(mod.children())) == 0
        if is_leaf or isinstance(mod, nn.MultiheadAttention):
            handles.append(mod.register_forward_pre_hook(_pre(layer_name)))
            handles.append(mod.register_forward_hook(_post(layer_name)))

    try:
        with torch.inference_mode():
            for _ in range(max(3, min(10, measure_iters))):
                _ = model_eval(dummy)
    finally:
        for h in handles:
            h.remove()

    sum_layer_ms = sum(float(np.median(ts)) for ts in layer_timings.values() if ts)
    profiled_layers: list[dict[str, Any]] = []
    for layer in analysis["layers"]:
        lname = layer["layer_name"]
        ts = layer_timings.get(lname, [])
        med_ms = float(np.median(ts)) if ts else None
        pct = (med_ms / sum_layer_ms * 100.0) if (med_ms is not None and sum_layer_ms > 0) else None
        enriched = dict(layer)
        enriched["measured_latency_ms"] = med_ms
        enriched["latency_pct"] = pct
        enriched["memory_alloc_bytes"] = layer["activation_bytes"]
        enriched["bottleneck_hint"] = (
            _classify_hint(layer, med_ms, sum_layer_ms) if med_ms is not None else "unmeasured"
        )
        profiled_layers.append(enriched)

    # 3. PyTorch Profiler operator table + optional Chrome trace
    activities = [torch.profiler.ProfilerActivity.CPU]
    if target == "cuda":
        activities.append(torch.profiler.ProfilerActivity.CUDA)
    ops_summary: list[dict[str, Any]] = []
    trace_path_str: str | None = None
    settings = get_settings()

    try:
        with torch.profiler.profile(
            activities=activities,
            record_shapes=True,
            profile_memory=True,
            with_flops=True,
        ) as prof, torch.inference_mode():
            for _ in range(3):
                _ = model_eval(dummy)
                if target == "cuda":
                    torch.cuda.synchronize()
        key_averages = prof.key_averages()
        sort_key = "cuda_time_total" if target == "cuda" else "cpu_time_total"
        sorted_ops = sorted(
            key_averages,
            key=lambda evt: getattr(evt, sort_key, 0.0) or evt.cpu_time_total,
            reverse=True,
        )
        for evt in sorted_ops[:25]:
            ops_summary.append(
                {
                    "name": evt.key,
                    "count": int(evt.count),
                    "cpu_time_total_ms": float(evt.cpu_time_total) / 1000.0,
                    "self_cpu_time_total_ms": float(evt.self_cpu_time_total) / 1000.0,
                    "cuda_time_total_ms": float(getattr(evt, "cuda_time_total", 0.0)) / 1000.0,
                    "self_cpu_memory_bytes": int(getattr(evt, "self_cpu_memory_usage", 0)),
                    "flops": int(getattr(evt, "flops", 0) or 0),
                }
            )
        if export_trace:
            tname = trace_name or f"{name}_{target}_{int(time.time())}.json"
            trace_file: Path = settings.traces_dir / tname
            prof.export_chrome_trace(str(trace_file))
            trace_path_str = str(trace_file)
    except Exception as exc:
        ops_summary = [{"name": "profiler_unavailable", "error": str(exc)}]

    slowest = sorted(
        (layer for layer in profiled_layers if layer.get("measured_latency_ms") is not None),
        key=lambda layer: layer["measured_latency_ms"],
        reverse=True,
    )[:5]

    return {
        **analysis,
        "device": target,
        "measured_e2e_median_ms": e2e_median_ms,
        "measured_e2e_samples_ms": e2e_samples,
        "sum_layer_hook_ms": sum_layer_ms,
        "hook_overhead_ratio": (sum_layer_ms / e2e_median_ms) if e2e_median_ms > 0 else None,
        "layers": profiled_layers,
        "slowest_layers": [
            {
                "layer_name": layer["layer_name"],
                "layer_type": layer["layer_type"],
                "measured_latency_ms": layer["measured_latency_ms"],
                "latency_pct": layer["latency_pct"],
                "bottleneck_hint": layer["bottleneck_hint"],
            }
            for layer in slowest
        ],
        "operator_summary": ops_summary,
        "trace_path": trace_path_str,
        "profiling_caveat": (
            "Individual layer hook timings include Python/synchronization overhead and do not sum exactly "
            "to end-to-end model latency due to kernel fusion, scheduling overlap, and allocator reuse. "
            "Bottleneck classifications are candidate indicators pending roofline verification."
        ),
    }
