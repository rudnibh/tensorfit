"""Hardware-aware architecture search, Pareto frontier, and empirical validation.

Preserves structural invariants (residual channels, attention head divisibility,
downstream input dims) and never silently modifies pretrained weights.
"""

from __future__ import annotations

import random
import time
from typing import Any

import numpy as np

from tensorfit.analysis import analyze_pytorch_model
from tensorfit.models import build_builtin_model
from tensorfit.prediction import extract_feature_row, predict_latency
from tensorfit.statistics import summarize_samples


def _measure_model_latency(
    model_name: str,
    config: dict[str, Any],
    *,
    batch_size: int,
    device: str,
    precision: str,
    warmup_iters: int = 8,
    measure_iters: int = 25,
    seed: int = 42,
) -> dict[str, Any]:
    import torch

    torch.manual_seed(seed)
    target = "cuda" if device == "cuda" and torch.cuda.is_available() else "cpu"
    dtype = {"fp32": torch.float32, "fp16": torch.float16, "bf16": torch.bfloat16}.get(
        precision, torch.float32
    )
    model, input_shape, meta = build_builtin_model(model_name, batch_size=batch_size, config=config)
    model = model.eval().to(device=target, dtype=dtype)
    x = torch.randn(*input_shape, device=target, dtype=dtype)
    analysis = analyze_pytorch_model(
        model.cpu(), input_shape, name=model_name, family=meta["family"], dtype_str=str(dtype).replace("torch.", "")
    )
    model = model.to(device=target, dtype=dtype)

    samples_ms: list[float] = []
    with torch.inference_mode():
        for _ in range(max(1, warmup_iters)):
            _ = model(x)
        if target == "cuda":
            torch.cuda.synchronize()
        for _ in range(max(1, measure_iters)):
            t0 = time.perf_counter_ns()
            _ = model(x)
            if target == "cuda":
                torch.cuda.synchronize()
            samples_ms.append((time.perf_counter_ns() - t0) / 1e6)

    summary = summarize_samples(samples_ms, flops=analysis["estimated_flops"], batch_size=batch_size, seed=seed)
    return {
        "config": meta["config"],
        "input_shape": input_shape,
        "params": analysis["total_params"],
        "flops": analysis["estimated_flops"],
        "memory_bytes": analysis["estimated_memory_bytes"],
        "median_ms": summary.median_ms,
        "ci95_low_ms": summary.ci95_low_ms,
        "ci95_high_ms": summary.ci95_high_ms,
        "throughput_per_s": summary.throughput_per_s,
    }


def _generate_candidate_configs(
    model_name: str,
    base_config: dict[str, Any],
    *,
    search_algorithm: str,
    budget: int,
    seed: int,
    allowed_precisions: list[str],
) -> list[tuple[str, dict[str, Any], str]]:
    """Return list of (modification_type, candidate_config, precision)."""
    rng = random.Random(seed)
    pool: list[tuple[str, dict[str, Any], str]] = []

    def _add(mod_type: str, cfg: dict[str, Any], prec: str = "fp32") -> None:
        pool.append((mod_type, dict(cfg), prec))

    if model_name == "mlp":
        base_h = int(base_config.get("hidden_dim", 497))
        widths = sorted(
            {
                max(16, (base_h // 64) * 64),
                max(16, ((base_h // 32) * 32)),
                max(16, ((base_h + 15) // 16) * 16),
                max(16, ((base_h + 31) // 32) * 32),
                max(16, ((base_h + 63) // 64) * 64),
                max(16, (base_h // 16) * 16 - 16),
                max(16, base_h - (base_h % 8)),
                max(16, ((base_h + 7) // 8) * 8),
                int(round(base_h * 0.75 / 16)) * 16,
                int(round(base_h * 0.85 / 16)) * 16,
                512,
                384,
                256,
            }
        )
        for w in widths:
            if w < 16:
                continue
            mod = (
                "hidden_dim_padding"
                if w > base_h and w % 16 == 0
                else ("hardware_aware_pruning" if w < base_h and w % 16 == 0 else "hidden_dim_adjustment")
            )
            for prec in allowed_precisions:
                c = dict(base_config)
                c["hidden_dim"] = int(w)
                _add(mod if prec == "fp32" else f"{mod}+precision_{prec}", c, prec)

    elif model_name == "cnn":
        base_c = int(base_config.get("base_channels", 32))
        channels = sorted(
            {
                max(8, (base_c // 8) * 8),
                max(8, ((base_c + 7) // 8) * 8),
                max(8, ((base_c + 15) // 16) * 16),
                max(8, int(round(base_c * 0.75 / 8)) * 8),
                16, 24, 32, 48, 64,
            }
        )
        for ch in channels:
            mod = "channel_padding" if ch > base_c else "channel_count_adjustment"
            for prec in allowed_precisions:
                c = dict(base_config)
                c["base_channels"] = int(ch)
                _add(mod if prec == "fp32" else f"{mod}+precision_{prec}", c, prec)

    elif model_name in {"transformer_encoder", "attention_net"}:
        base_d = int(base_config.get("d_model", 256))
        base_h = int(base_config.get("num_heads", 8))
        dims = sorted(
            {
                d for d in (128, 192, 256, 320, 384, 512, max(64, (base_d // 64) * 64), ((base_d + 63) // 64) * 64)
                if d % base_h == 0 or d % 8 == 0
            }
        )
        for d in dims:
            # Enforce attention head divisibility
            heads = base_h if d % base_h == 0 else (8 if d % 8 == 0 else 4)
            ffn = int(base_config.get("ffn_dim", d * 4))
            ffn_aligned = max(64, ((ffn + 63) // 64) * 64) if model_name == "transformer_encoder" else max(64, d * 2)
            for prec in allowed_precisions:
                c = dict(base_config)
                c["d_model"] = int(d)
                c["num_heads"] = int(heads)
                c["ffn_dim"] = int(ffn_aligned)
                mod = "attention_dim_adjustment"
                _add(mod if prec == "fp32" else f"{mod}+precision_{prec}", c, prec)
    else:
        for prec in allowed_precisions:
            _add(f"precision_{prec}", dict(base_config), prec)

    # Deduplicate
    seen: set[tuple[str, str]] = set()
    unique: list[tuple[str, dict[str, Any], str]] = []
    for mod, cfg, prec in pool:
        key = (str(sorted(cfg.items())), prec)
        if key not in seen:
            seen.add(key)
            unique.append((mod, cfg, prec))

    if search_algorithm == "random_search":
        rng.shuffle(unique)
        return unique[:budget]
    if search_algorithm == "local_search":
        # Prefer candidates closest to base dimension first
        def _dist(item: tuple[str, dict[str, Any], str]) -> int:
            cfg = item[1]
            total = 0
            for k in ("hidden_dim", "base_channels", "d_model"):
                if k in cfg and k in base_config:
                    total += abs(int(cfg[k]) - int(base_config[k]))
            return total

        unique.sort(key=_dist)
        return unique[:budget]
    # grid_search (and surrogate_search returns full grid sorted later)
    return unique[:budget]


def compute_pareto_frontier(candidates: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Mark candidates on the (latency_ms, params_proposed) Pareto frontier (lower is better)."""
    pts = [
        c for c in candidates
        if c.get("effective_latency_ms") is not None and c.get("params_proposed") is not None
    ]
    for c in candidates:
        c["is_pareto"] = False

    for i, a in enumerate(pts):
        lat_a = float(a["effective_latency_ms"])
        par_a = float(a["params_proposed"])
        dominated = False
        for j, b in enumerate(pts):
            if i == j:
                continue
            lat_b = float(b["effective_latency_ms"])
            par_b = float(b["params_proposed"])
            if lat_b <= lat_a and par_b <= par_a and (lat_b < lat_a or par_b < par_a):
                dominated = True
                break
        a["is_pareto"] = not dominated
    return candidates


def search_architecture_candidates(
    model_name: str = "mlp",
    *,
    base_config: dict[str, Any] | None = None,
    batch_size: int = 16,
    device: str = "cpu",
    objective: str = "latency",
    search_algorithm: str = "local_search",
    budget: int = 12,
    max_param_increase_pct: float = 20.0,
    max_memory_bytes: int | None = None,
    allowed_precisions: list[str] | None = None,
    validate_empirically: bool = True,
    predictor_artifact: dict[str, Any] | None = None,
    warmup_iters: int = 6,
    measure_iters: int = 20,
    seed: int = 42,
) -> dict[str, Any]:
    """Generate, filter, optionally predict, and empirically benchmark candidate architectures."""
    _, _, base_meta = build_builtin_model(model_name, batch_size=batch_size, config=base_config)
    b_cfg = base_meta["config"]
    precs = allowed_precisions or ["fp32"]

    baseline = _measure_model_latency(
        model_name,
        b_cfg,
        batch_size=batch_size,
        device=device,
        precision="fp32",
        warmup_iters=warmup_iters,
        measure_iters=measure_iters,
        seed=seed,
    )
    cand_specs = _generate_candidate_configs(
        model_name,
        b_cfg,
        search_algorithm=search_algorithm,
        budget=budget,
        seed=seed,
        allowed_precisions=precs,
    )

    candidates: list[dict[str, Any]] = []
    for idx, (mod_type, c_cfg, prec) in enumerate(cand_specs):
        # Compute analytical specs first
        c_model, c_in_shape, _ = build_builtin_model(model_name, batch_size=batch_size, config=c_cfg)
        c_analysis = analyze_pytorch_model(c_model, c_in_shape, name=model_name, dtype_str="float16" if prec == "fp16" else ("bfloat16" if prec == "bf16" else "float32"))
        params_prop = int(c_analysis["total_params"])
        flops_prop = float(c_analysis["estimated_flops"])
        mem_prop = int(c_analysis["estimated_memory_bytes"])
        param_inc_pct = (
            (params_prop - baseline["params"]) / baseline["params"] * 100.0
            if baseline["params"] > 0
            else 0.0
        )
        if param_inc_pct > max_param_increase_pct:
            continue
        if max_memory_bytes is not None and mem_prop > max_memory_bytes:
            continue

        pred_lat: float | None = None
        uncertainty: float | None = None
        if predictor_artifact is not None:
            feat = extract_feature_row(
                {
                    "operation": "linear" if model_name == "mlp" else ("conv2d" if model_name == "cnn" else "attention"),
                    "device": device,
                    "precision": prec,
                    "batch_size": batch_size,
                    "m": c_in_shape[1] if len(c_in_shape) >= 3 else 1,
                    "n": int(c_cfg.get("hidden_dim", c_cfg.get("base_channels", c_cfg.get("d_model", 256)))),
                    "k": int(c_cfg.get("input_dim", c_cfg.get("in_channels", c_cfg.get("d_model", 256)))),
                    "params_count": params_prop,
                    "flops_estimate": flops_prop,
                    "activation_bytes": c_analysis["estimated_activation_bytes"],
                    "contiguous": True,
                }
            )
            p_out = predict_latency(predictor_artifact, feat)
            pred_lat = p_out["predicted_latency_ms"]
            uncertainty = p_out["uncertainty_ms"]

        val_lat: float | None = None
        val_status = "predicted"
        skip_reason: str | None = None
        if validate_empirically:
            try:
                meas = _measure_model_latency(
                    model_name,
                    c_cfg,
                    batch_size=batch_size,
                    device=device,
                    precision=prec,
                    warmup_iters=warmup_iters,
                    measure_iters=measure_iters,
                    seed=seed + idx + 1,
                )
                val_lat = meas["median_ms"]
                val_status = "validated"
            except Exception as exc:
                val_status = "validation_failed"
                skip_reason = str(exc)

        effective_lat = val_lat if val_lat is not None else pred_lat
        speedup = (baseline["median_ms"] / effective_lat) if (effective_lat and effective_lat > 0) else None
        rationale = (
            f"{mod_type} with {prec.upper()} precision. "
            + (
                f"Measured {speedup:.2f}x speedup ({baseline['median_ms']:.4f} -> {val_lat:.4f} ms)."
                if val_lat is not None and speedup is not None
                else "Latency is predicted only; run empirical validation before deployment."
            )
            + (" Structural reshaping requires fine-tuning/retraining for accuracy preservation." if c_cfg != b_cfg else "")
        )
        if skip_reason:
            rationale += f" Validation error: {skip_reason}"

        candidates.append(
            {
                "architecture_name": f"{model_name}_{c_cfg.get('hidden_dim', c_cfg.get('base_channels', c_cfg.get('d_model', 'cfg')))}_{prec}",
                "modification_type": mod_type,
                "search_algorithm": search_algorithm,
                "objective": objective,
                "proposed_config": c_cfg,
                "precision": prec,
                "original_latency_ms": baseline["median_ms"],
                "predicted_latency_ms": pred_lat,
                "validated_latency_ms": val_lat,
                "effective_latency_ms": effective_lat,
                "uncertainty_ms": uncertainty,
                "speedup_vs_original": speedup,
                "params_original": baseline["params"],
                "params_proposed": params_prop,
                "params_delta_pct": param_inc_pct,
                "flops_original": baseline["flops"],
                "flops_proposed": flops_prop,
                "flops_delta_pct": ((flops_prop - baseline["flops"]) / baseline["flops"] * 100.0) if baseline["flops"] > 0 else 0.0,
                "memory_original_bytes": baseline["memory_bytes"],
                "memory_proposed_bytes": mem_prop,
                "memory_delta_pct": ((mem_prop - baseline["memory_bytes"]) / baseline["memory_bytes"] * 100.0) if baseline["memory_bytes"] > 0 else 0.0,
                "validation_status": val_status,
                "requires_retraining": (c_cfg != b_cfg),
                "rationale": rationale,
                "is_pareto": False,
            }
        )

    compute_pareto_frontier(candidates)

    def _rank_key(c: dict[str, Any]) -> float:
        lat = float(c["effective_latency_ms"] if c["effective_latency_ms"] is not None else 1e9)
        par = float(c["params_proposed"] or 1e9)
        mem = float(c["memory_proposed_bytes"] or 1e9)
        if objective == "size":
            return par
        if objective == "memory":
            return mem
        if objective == "throughput":
            return -((batch_size / (lat / 1000.0)) if lat > 0 else 0.0)
        if objective == "balanced":
            return (lat / max(baseline["median_ms"], 1e-6)) * 0.65 + (par / max(baseline["params"], 1)) * 0.35
        return lat

    candidates.sort(key=_rank_key)
    return {
        "model_name": model_name,
        "device": device,
        "batch_size": batch_size,
        "objective": objective,
        "search_algorithm": search_algorithm,
        "baseline": baseline,
        "candidates": candidates,
        "best_candidate": candidates[0] if candidates else None,
        "pretrained_weights_notice": "TensorFit never silently mutates pretrained weights. Any reshaped candidate requires weight transfer and fine-tuning/retraining before claiming accuracy preservation.",
    }


def validate_candidate_on_hardware(
    model_name: str,
    proposed_config: dict[str, Any],
    *,
    batch_size: int = 16,
    device: str = "cpu",
    precision: str = "fp32",
    warmup_iters: int = 10,
    measure_iters: int = 35,
    seed: int = 42,
) -> dict[str, Any]:
    res = _measure_model_latency(
        model_name,
        proposed_config,
        batch_size=batch_size,
        device=device,
        precision=precision,
        warmup_iters=warmup_iters,
        measure_iters=measure_iters,
        seed=seed,
    )
    res["validation_status"] = "validated"
    res["requires_retraining"] = True
    return res
