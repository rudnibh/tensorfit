"""Statistical analysis utilities for reproducible ML systems experiments."""

from tensorfit.statistics.metrics import (
    DistributionComparison,
    PerformanceInversion,
    TimingSummary,
    compare_distributions,
    detect_inversions,
    spearman_correlation,
    summarize_samples,
)

__all__ = [
    "DistributionComparison",
    "PerformanceInversion",
    "TimingSummary",
    "compare_distributions",
    "detect_inversions",
    "spearman_correlation",
    "summarize_samples",
]
