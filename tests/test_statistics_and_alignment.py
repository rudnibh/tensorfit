"""Unit tests for statistics, alignment, and inversion detection."""

from __future__ import annotations

import numpy as np

from tensorfit.analysis.alignment import analyze_dimension_alignment, generate_candidate_dimensions
from tensorfit.statistics import (
    compare_distributions,
    detect_inversions,
    spearman_correlation,
    summarize_samples,
)


def test_summarize_samples_basic():
    samples = [1.0, 1.1, 1.2, 1.3, 1.4, 1.5, 2.0]
    s = summarize_samples(samples, flops=1e6, bytes_moved=1e5, batch_size=16, seed=7)
    assert s.count == 7
    assert s.min_ms == 1.0
    assert s.max_ms == 2.0
    assert abs(s.median_ms - 1.3) < 1e-9
    assert s.ci95_low_ms <= s.median_ms <= s.ci95_high_ms
    assert s.effective_gflops is not None and s.effective_gflops > 0
    assert s.arithmetic_intensity == 10.0


def test_compare_distributions_significant_shift():
    a = np.array([10.0, 10.1, 9.9, 10.2, 10.0, 9.8, 10.1, 10.0])
    b = np.array([5.0, 5.1, 4.9, 5.2, 5.0, 4.8, 5.1, 5.0])
    cmp = compare_distributions(a, b, seed=42)
    assert cmp.speedup_a_over_b > 1.9
    assert cmp.statistically_different is True
    assert cmp.cohens_d < -5.0


def test_detect_inversions_identifies_larger_faster():
    records = [
        {
            "config_hash": "small",
            "device": "cpu",
            "operation": "linear",
            "precision": "fp32",
            "batch_size": 16,
            "contiguous": True,
            "num_threads": 4,
            "backend": "pytorch_eager",
            "dim": 497,
            "params": 497 * 512,
            "flops": 2 * 16 * 497 * 512,
            "median_ms": 0.45,
            "ci95_low_ms": 0.43,
            "ci95_high_ms": 0.47,
            "status": "completed",
        },
        {
            "config_hash": "large",
            "device": "cpu",
            "operation": "linear",
            "precision": "fp32",
            "batch_size": 16,
            "contiguous": True,
            "num_threads": 4,
            "backend": "pytorch_eager",
            "dim": 512,
            "params": 512 * 512,
            "flops": 2 * 16 * 512 * 512,
            "median_ms": 0.25,
            "ci95_low_ms": 0.24,
            "ci95_high_ms": 0.26,
            "status": "completed",
        },
    ]
    invs = detect_inversions(records, require_ci_separation=True)
    assert len(invs) == 1
    assert invs[0].smaller_dim == 497
    assert invs[0].larger_dim == 512
    assert invs[0].ci_separated is True
    assert invs[0].latency_speedup > 1.7


def test_spearman_correlation():
    res = spearman_correlation([1, 2, 3, 4, 5], [2, 4, 6, 8, 10])
    assert res["rho"] is not None and abs(res["rho"] - 1.0) < 1e-9


def test_alignment_candidates_around_497():
    cands = generate_candidate_dimensions(497, window=24)
    assert 497 in cands
    assert 496 in cands
    assert 512 in cands
    info = analyze_dimension_alignment(512, precision="fp16")
    assert info["multiples"]["m64"] is True
    assert info["tensor_core_candidate"] is True
