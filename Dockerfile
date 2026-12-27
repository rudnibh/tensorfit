FROM python:3.12-slim

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential cmake libopenblas-dev git curl \
    && rm -rf /var/lib/apt/lists/*

COPY pyproject.toml LICENSE README.md ./
COPY tensorfit ./tensorfit
COPY backend ./backend
COPY native ./native

RUN pip install --no-cache-dir --extra-index-url https://download.pytorch.org/whl/cpu ".[api]" \
    && cmake -S native/cpp -B native/cpp/build && cmake --build native/cpp/build -j

ENV TENSORFIT_RESULTS_DIR=/app/results
ENV TENSORFIT_DATABASE_URL=sqlite:////app/results/tensorfit.db

EXPOSE 8000
CMD ["uvicorn", "backend.app.main:app", "--host", "0.0.0.0", "--port", "8000"]
