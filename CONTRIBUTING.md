# Contributing to TensorFit

Thank you for contributing to TensorFit!

## Scientific Integrity Standards
- Never commit synthetic or fabricated benchmark results labeled as real measurements.
- Clearly distinguish analytical estimates (FLOPs, bytes) from measured values (latencies, shapes, numerical errors).
- Record hardware/software snapshots and seeds with any submitted dataset.

## Development Workflow
1. Create a virtual environment (`uv venv --python 3.12 .venv`).
2. Install editable package with dev tools (`uv pip install --python .venv/bin/python -e ".[api,dev]"`).
3. Run checks before opening a PR:
   ```bash
   .venv/bin/ruff check tensorfit backend tests
   .venv/bin/pytest tests backend/tests
   cd frontend && npm run build
   ```
4. Keep commits concise and focused.
