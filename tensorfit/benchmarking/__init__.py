"""Benchmarking engine package."""

from tensorfit.benchmarking.engine import (
    BenchmarkExecutionError,
    BenchmarkSpec,
    SingleBenchmarkOutput,
    check_capability,
    expand_sweep_specs,
    run_benchmark_experiment,
    run_single_benchmark,
)
from tensorfit.benchmarking.presets import PRESETS, get_preset_config

__all__ = [
    "PRESETS",
    "BenchmarkExecutionError",
    "BenchmarkSpec",
    "SingleBenchmarkOutput",
    "check_capability",
    "expand_sweep_specs",
    "get_preset_config",
    "run_benchmark_experiment",
    "run_single_benchmark",
]
