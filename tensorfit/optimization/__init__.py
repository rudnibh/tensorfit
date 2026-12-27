"""Hardware-aware architecture optimization and pruning experiment package."""

from tensorfit.optimization.optimizer import (
    compute_pareto_frontier,
    search_architecture_candidates,
    validate_candidate_on_hardware,
)
from tensorfit.optimization.pruning import run_pruning_comparison

__all__ = [
    "compute_pareto_frontier",
    "run_pruning_comparison",
    "search_architecture_candidates",
    "validate_candidate_on_hardware",
]
