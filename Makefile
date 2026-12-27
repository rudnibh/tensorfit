.PHONY: install build-cpp backend frontend test lint bench-quick

PYTHON ?= .venv/bin/python
PYTEST ?= .venv/bin/pytest
RUFF ?= .venv/bin/ruff

install:
	uv pip install --python $(PYTHON) -e ".[api,dev]"
	cd frontend && npm install

build-cpp:
	cmake -S native/cpp -B native/cpp/build
	cmake --build native/cpp/build -j

backend:
	$(PYTHON) -m uvicorn backend.app.main:app --reload --port 8000

frontend:
	cd frontend && npm run dev

test:
	$(PYTEST) tests backend/tests

lint:
	$(RUFF) check tensorfit backend tests

bench-quick:
	$(PYTHON) -m tensorfit.cli.main benchmark --device cpu --preset quick
