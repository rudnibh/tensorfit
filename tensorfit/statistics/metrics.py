"""Timing statistics, bootstrap confidence intervals, effect sizes, and inversion detection."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import asdict, dataclass
from typing import Any

import numpy as np
from scipy import stats


@dataclass
class TimingSummary:
    count: int
    mean_ms: float
    median_ms: float
    min_ms: float
    max_ms: float
    p95_ms: float
    p99_ms: float
    std_ms: float
    iqr_ms: float
    cv: float
    ci95_low_ms: float
    ci95_high_ms: float
    throughput_per_s: float
    effective_gflops: float | None = None
    arithmetic_intensity: float | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class DistributionComparison:
    median_a_ms: float
    median_b_ms: float
    delta_ms: float
    pct_change: float
    speedup_a_over_b: float
    cohens_d: float
    mann_whitney_u: float
    mann_whitney_p: float
    bootstrap_diff_ci95_low: float
    bootstrap_diff_ci95_high: float
    statistically_different: bool

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class PerformanceInversion:
    group_key: dict[str, Any]
    smaller_config_id: str | None
    larger_config_id: str | None
    smaller_dim: int
    larger_dim: int
    smaller_params: float
    larger_params: float
    smaller_flops: float
    larger_flops: float
    smaller_median_ms: float
    larger_median_ms: float
    latency_speedup: float
    latency_reduction_pct: float
    params_increase_pct: float
    flops_increase_pct: float
    ci_separated: bool
    note: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def summarize_samples(
    samples_ms: list[float] | np.ndarray,
    *,
    flops: float | None = None,
    bytes_moved: float | None = None,
    batch_size: int = 1,
    bootstrap_iters: int = 1000,
    seed: int = 42,
) -> TimingSummary:
    arr = np.asarray(samples_ms, dtype=np.float64)
    if arr.size == 0:
        raise ValueError("samples_ms must not be empty")
    if not np.all(np.isfinite(arr)):
        raise ValueError("samples_ms contains non-finite values")

    n = int(arr.size)
    mean_v = float(np.mean(arr))
    median_v = float(np.median(arr))
    min_v = float(np.min(arr))
    max_v = float(np.max(arr))
    q25, q75, p95, p99 = [float(x) for x in np.percentile(arr, [25, 75, 95, 99])]
    std_v = float(np.std(arr, ddof=1)) if n > 1 else 0.0
    iqr_v = q75 - q25
    cv = (std_v / mean_v) if mean_v > 0 else 0.0

    # Non-parametric bootstrap 95% CI for median (robust to latency spikes)
    if n >= 3 and bootstrap_iters > 0:
        rng = np.random.default_rng(seed)
        idx = rng.integers(0, n, size=(bootstrap_iters, n))
        boot_medians = np.median(arr[idx], axis=1)
        ci_low, ci_high = [float(x) for x in np.percentile(boot_medians, [2.5, 97.5])]
    else:
        ci_low, ci_high = median_v, median_v

    throughput = (batch_size / (median_v / 1000.0)) if median_v > 0 else 0.0
    effective_gflops = None
    if flops is not None and flops >= 0 and median_v > 0:
        effective_gflops = float(flops / (median_v * 1e-3) / 1e9)
    arith_intensity = None
    if flops is not None and bytes_moved is not None and bytes_moved > 0:
        arith_intensity = float(flops / bytes_moved)

    return TimingSummary(
        count=n,
        mean_ms=mean_v,
        median_ms=median_v,
        min_ms=min_v,
        max_ms=max_v,
        p95_ms=p95,
        p99_ms=p99,
        std_ms=std_v,
        iqr_ms=iqr_v,
        cv=cv,
        ci95_low_ms=ci_low,
        ci95_high_ms=ci_high,
        throughput_per_s=throughput,
        effective_gflops=effective_gflops,
        arithmetic_intensity=arith_intensity,
    )


def compare_distributions(
    samples_a_ms: list[float] | np.ndarray,
    samples_b_ms: list[float] | np.ndarray,
    *,
    alpha: float = 0.05,
    bootstrap_iters: int = 1000,
    seed: int = 42,
) -> DistributionComparison:
    a = np.asarray(samples_a_ms, dtype=np.float64)
    b = np.asarray(samples_b_ms, dtype=np.float64)
    if a.size == 0 or b.size == 0:
        raise ValueError("Both sample arrays must be non-empty")

    med_a = float(np.median(a))
    med_b = float(np.median(b))
    delta = med_b - med_a
    pct_change = (delta / med_a * 100.0) if med_a > 0 else 0.0
    speedup = (med_a / med_b) if med_b > 0 else 0.0

    # Pooled standard deviation for Cohen's d
    var_a = np.var(a, ddof=1) if a.size > 1 else 0.0
    var_b = np.var(b, ddof=1) if b.size > 1 else 0.0
    denom_df = max(a.size + b.size - 2, 1)
    pooled_std = float(np.sqrt(((a.size - 1) * var_a + (b.size - 1) * var_b) / denom_df))
    cohens_d = float((np.mean(b) - np.mean(a)) / pooled_std) if pooled_std > 0 else 0.0

    u_stat, p_val = stats.mannwhitneyu(a, b, alternative="two-sided")

    rng = np.random.default_rng(seed)
    idx_a = rng.integers(0, a.size, size=(bootstrap_iters, a.size))
    idx_b = rng.integers(0, b.size, size=(bootstrap_iters, b.size))
    boot_diffs = np.median(b[idx_b], axis=1) - np.median(a[idx_a], axis=1)
    ci_low, ci_high = [float(x) for x in np.percentile(boot_diffs, [2.5, 97.5])]

    return DistributionComparison(
        median_a_ms=med_a,
        median_b_ms=med_b,
        delta_ms=delta,
        pct_change=pct_change,
        speedup_a_over_b=speedup,
        cohens_d=cohens_d,
        mann_whitney_u=float(u_stat),
        mann_whitney_p=float(p_val),
        bootstrap_diff_ci95_low=ci_low,
        bootstrap_diff_ci95_high=ci_high,
        statistically_different=bool(p_val < alpha),
    )


def spearman_correlation(x: list[float] | np.ndarray, y: list[float] | np.ndarray) -> dict[str, float | None]:
    ax = np.asarray(x, dtype=np.float64)
    ay = np.asarray(y, dtype=np.float64)
    if ax.size < 3 or ay.size < 3 or ax.size != ay.size:
        return {"rho": None, "p_value": None}
    if np.std(ax) == 0 or np.std(ay) == 0:
        return {"rho": None, "p_value": None}
    res = stats.spearmanr(ax, ay)
    rho = float(res.statistic) if np.isfinite(res.statistic) else None
    pval = float(res.pvalue) if np.isfinite(res.pvalue) else None
    return {"rho": rho, "p_value": pval}


def detect_inversions(
    records: list[dict[str, Any]],
    *,
    min_speedup: float = 1.0,
    require_ci_separation: bool = False,
) -> list[PerformanceInversion]:
    """Find measured pairs where larger params AND larger FLOPs executed faster.

    Expected record keys:
      device, operation, precision, batch_size, contiguous, num_threads,
      dim (or n/out_features), params, flops, median_ms, ci95_low_ms, ci95_high_ms
    """
    groups: dict[tuple[Any, ...], list[dict[str, Any]]] = defaultdict(list)
    for rec in records:
        if rec.get("status") not in (None, "completed", "ok"):
            continue
        if rec.get("median_ms") is None or rec.get("flops") is None or rec.get("params") is None:
            continue
        key = (
            rec.get("device"),
            rec.get("operation"),
            rec.get("precision"),
            rec.get("batch_size"),
            rec.get("contiguous", True),
            rec.get("num_threads"),
            rec.get("backend", "pytorch_eager"),
        )
        groups[key].append(rec)

    inversions: list[PerformanceInversion] = []
    for key, items in groups.items():
        if len(items) < 2:
            continue
        ordered = sorted(items, key=lambda r: (float(r["params"]), float(r["flops"])))
        group_dict = {
            "device": key[0],
            "operation": key[1],
            "precision": key[2],
            "batch_size": key[3],
            "contiguous": key[4],
            "num_threads": key[5],
            "backend": key[6],
        }
        for i in range(len(ordered)):
            s = ordered[i]
            s_params = float(s["params"])
            s_flops = float(s["flops"])
            s_med = float(s["median_ms"])
            if s_med <= 0:
                continue
            for j in range(i + 1, len(ordered)):
                larger = ordered[j]
                l_params = float(larger["params"])
                l_flops = float(larger["flops"])
                l_med = float(larger["median_ms"])
                if not (l_params > s_params and l_flops > s_flops and l_med > 0):
                    continue
                if l_med >= s_med:
                    continue
                speedup = s_med / l_med
                if speedup < min_speedup:
                    continue
                s_low = float(s.get("ci95_low_ms", s_med))
                l_high = float(larger.get("ci95_high_ms", l_med))
                ci_sep = l_high < s_low
                if require_ci_separation and not ci_sep:
                    continue
                params_inc = ((l_params - s_params) / s_params * 100.0) if s_params > 0 else 0.0
                flops_inc = ((l_flops - s_flops) / s_flops * 100.0) if s_flops > 0 else 0.0
                red_pct = (s_med - l_med) / s_med * 100.0
                s_dim = int(s.get("dim", s.get("n", 0)))
                l_dim = int(larger.get("dim", larger.get("n", 0)))
                inversions.append(
                    PerformanceInversion(
                        group_key=group_dict,
                        smaller_config_id=s.get("config_hash"),
                        larger_config_id=larger.get("config_hash"),
                        smaller_dim=s_dim,
                        larger_dim=l_dim,
                        smaller_params=s_params,
                        larger_params=l_params,
                        smaller_flops=s_flops,
                        larger_flops=l_flops,
                        smaller_median_ms=s_med,
                        larger_median_ms=l_med,
                        latency_speedup=speedup,
                        latency_reduction_pct=red_pct,
                        params_increase_pct=params_inc,
                        flops_increase_pct=flops_inc,
                        ci_separated=ci_sep,
                        note=(
                            f"Dim {l_dim} (+{params_inc:.1f}% params, +{flops_inc:.1f}% FLOPs) "
                            f"ran {speedup:.2f}x faster than dim {s_dim}"
                            + (" (95% CIs separated)" if ci_sep else " (overlapping 95% CIs; treat as tentative)")
                        ),
                    )
                )

    inversions.sort(key=lambda inv: inv.latency_speedup, reverse=True)
    return inversions
