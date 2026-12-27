"""Hardware alignment analysis and empirical neighbor benchmarking."""

from __future__ import annotations

from typing import Any

from tensorfit.benchmarking import BenchmarkSpec, run_single_benchmark


def analyze_dimension_alignment(dim: int, *, precision: str = "fp32") -> dict[str, Any]:
    """Treat alignment multiples as candidate features, never universal rules."""
    bpe = {"fp32": 4, "fp16": 2, "bf16": 2, "int8": 1}.get(precision, 4)
    row_bytes = dim * bpe
    return {
        "dimension": int(dim),
        "precision": precision,
        "row_bytes": row_bytes,
        "multiples": {
            "m8": dim % 8 == 0,
            "m16": dim % 16 == 0,
            "m32": dim % 32 == 0,
            "m64": dim % 64 == 0,
            "m128": dim % 128 == 0,
        },
        "remainders": {
            "r8": dim % 8,
            "r16": dim % 16,
            "r32": dim % 32,
            "r64": dim % 64,
            "r128": dim % 128,
        },
        "cache_line_64B_aligned": (row_bytes % 64 == 0),
        "avx2_256bit_lanes_aligned": (row_bytes % 32 == 0),
        "avx512_512bit_lanes_aligned": (row_bytes % 64 == 0),
        "tensor_core_candidate": (precision in ("fp16", "bf16") and dim % 8 == 0),
        "padding_to_next_16": (16 - (dim % 16)) % 16,
        "padding_to_next_64": (64 - (dim % 64)) % 64,
        "interpretation": (
            f"Dimension {dim} ({row_bytes} B/row in {precision.upper()}) has alignment remainders "
            f"mod8={dim % 8}, mod16={dim % 16}, mod32={dim % 32}, mod64={dim % 64}. "
            "Empirical benchmarking is required because BLAS/cuBLAS packing and cache-set behavior may override simple divisibility rules."
        ),
    }


def generate_candidate_dimensions(
    original_dim: int,
    *,
    window: int = 32,
    alignments: tuple[int, ...] = (8, 16, 32, 64),
    include_original: bool = True,
) -> list[int]:
    """Generate nearby alignment-friendly candidates (e.g., 497 -> 480, 496, 504, 512, 520)."""
    candidates: set[int] = set()
    if include_original:
        candidates.add(int(original_dim))
    lo = max(8, int(original_dim) - int(window))
    hi = int(original_dim) + int(window)
    for step in alignments:
        start = ((lo + step - 1) // step) * step
        for v in range(start, hi + 1, step):
            if v >= 8:
                candidates.add(v)
    return sorted(candidates)


def benchmark_alignment_candidates(
    original_dim: int,
    *,
    input_dim: int | None = None,
    operation: str = "linear",
    batch_size: int = 16,
    device: str = "cpu",
    precision: str = "fp32",
    num_threads: int = 4,
    warmup_iters: int = 10,
    measure_iters: int = 35,
    window: int = 24,
    seed: int = 42,
) -> dict[str, Any]:
    """Empirically benchmark an original dimension alongside nearby aligned candidates."""
    k_dim = int(input_dim or original_dim)
    candidates = generate_candidate_dimensions(original_dim, window=window)
    if original_dim not in candidates:
        candidates = sorted({*candidates, original_dim})

    # Keep the candidate list concise and deterministic around original_dim
    if len(candidates) > 9:
        candidates = sorted(candidates, key=lambda d: (abs(d - original_dim), d))[:9]
        if original_dim not in candidates:
            candidates[-1] = original_dim
        candidates.sort()

    measured: list[dict[str, Any]] = []
    baseline_rec: dict[str, Any] | None = None

    for idx, cand in enumerate(candidates):
        spec = BenchmarkSpec(
            operation=operation,
            device=device,
            precision=precision,
            batch_size=batch_size,
            m=1 if operation in {"linear", "quantized_linear"} else cand,
            n=cand,
            k=k_dim,
            contiguous=True,
            num_threads=num_threads,
            warmup_iters=warmup_iters,
            measure_iters=measure_iters,
        )
        out = run_single_benchmark(spec, seed=seed + idx, verify_numerics=True)
        entry: dict[str, Any] = {
            "dim": cand,
            "is_original": cand == original_dim,
            "alignment": analyze_dimension_alignment(cand, precision=precision),
            "status": out.status,
            "skip_reason": out.skip_reason,
            "median_ms": out.summary.get("median_ms"),
            "mean_ms": out.summary.get("mean_ms"),
            "ci95_low_ms": out.summary.get("ci95_low_ms"),
            "ci95_high_ms": out.summary.get("ci95_high_ms"),
            "effective_gflops": out.summary.get("effective_gflops"),
            "params_count": out.params_count,
            "flops_estimate": out.flops_estimate,
            "activation_bytes": out.activation_bytes,
        }
        if cand == original_dim:
            baseline_rec = entry
        measured.append(entry)

    # Compute deltas relative to original_dim
    if baseline_rec and baseline_rec.get("median_ms"):
        b_lat = float(baseline_rec["median_ms"])
        b_params = float(baseline_rec["params_count"] or 0)
        b_flops = float(baseline_rec["flops_estimate"] or 0)
        b_mem = float(baseline_rec["activation_bytes"] or 0)
        for entry in measured:
            if entry["status"] == "completed" and entry.get("median_ms"):
                lat = float(entry["median_ms"])
                entry["latency_delta_ms"] = lat - b_lat
                entry["latency_delta_pct"] = (lat - b_lat) / b_lat * 100.0
                entry["speedup_vs_original"] = b_lat / lat
                entry["params_delta_pct"] = (
                    ((entry["params_count"] - b_params) / b_params * 100.0) if b_params > 0 else 0.0
                )
                entry["flops_delta_pct"] = (
                    ((entry["flops_estimate"] - b_flops) / b_flops * 100.0) if b_flops > 0 else 0.0
                )
                entry["memory_delta_pct"] = (
                    ((entry["activation_bytes"] - b_mem) / b_mem * 100.0) if b_mem > 0 else 0.0
                )
                is_larger_faster = (
                    entry["dim"] > original_dim
                    and lat < b_lat
                    and (entry["params_count"] or 0) > b_params
                )
                entry["possible_explanation"] = (
                    "Possible interpretation: improved SIMD/cache-line packing, fewer scalar tail iterations, or selection of a faster BLAS/cuBLAS micro-kernel for this aligned width."
                    if is_larger_faster
                    else (
                        "Baseline reference dimension."
                        if entry["is_original"]
                        else "Measured on actual hardware; kernel dispatch internals are backend-specific."
                    )
                )

    best = min(
        (m for m in measured if m["status"] == "completed" and m.get("median_ms") is not None),
        key=lambda m: m["median_ms"],
        default=None,
    )
    return {
        "original_dim": original_dim,
        "input_dim": k_dim,
        "operation": operation,
        "batch_size": batch_size,
        "device": device,
        "precision": precision,
        "num_threads": num_threads,
        "candidates": measured,
        "best_candidate": best,
        "methodology_note": (
            "Candidate dimensions were empirically benchmarked on the active hardware. "
            "Because BLAS/cuBLAS kernel dispatch heuristics are opaque, explanations for speedups are labeled as possible interpretations."
        ),
    }
