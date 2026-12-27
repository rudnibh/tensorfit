"""Standalone subprocess entry point executed by BenchmarkWorkerManager."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from tensorfit.benchmarking import run_benchmark_experiment


def _emit(event: dict) -> None:
    print(f"TF_EVENT:{json.dumps(event, default=str)}", flush=True)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--experiment-id", type=int, required=True)
    parser.add_argument("--config-file", type=Path, required=True)
    parser.add_argument("--database-url", type=str, required=True)
    args = parser.parse_args()

    config = json.loads(args.config_file.read_text(encoding="utf-8"))
    result = run_benchmark_experiment(
        config,
        experiment_id=args.experiment_id,
        database_url=args.database_url,
        on_progress=lambda info: _emit({"type": "progress", **info}),
    )
    _emit({"type": "finished", **result})
    return 0


if __name__ == "__main__":
    sys.exit(main())
