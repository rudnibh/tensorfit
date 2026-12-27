"""Pydantic request/response schemas for TensorFit API."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field


class BenchmarkCreateRequest(BaseModel):
    name: str | None = None
    preset: str | None = None
    experiment_type: str = "benchmark"
    hypothesis: str | None = None
    description: str | None = None
    devices: list[str] | None = None
    operations: list[str] | None = None
    dimensions: list[int] | None = None
    batch_sizes: list[int] | None = None
    precisions: list[str] | None = None
    contiguous_modes: list[bool] | None = None
    num_threads: int = Field(default=4, ge=1, le=256)
    warmup_iters: int = Field(default=10, ge=1, le=200)
    measure_iters: int = Field(default=30, ge=3, le=500)
    backend: str = "pytorch_eager"
    randomize_order: bool = True
    verify_numerics: bool = True
    seed: int = 42


class ModelAnalyzeRequest(BaseModel):
    model_name: str = "mlp"
    batch_size: int | None = Field(default=None, ge=1, le=1024)
    config: dict[str, Any] = Field(default_factory=dict)
    dtype: str = "float32"


class ModelProfileRequest(BaseModel):
    model_name: str = "mlp"
    batch_size: int | None = Field(default=None, ge=1, le=1024)
    config: dict[str, Any] = Field(default_factory=dict)
    device: str = "cpu"
    warmup_iters: int = Field(default=5, ge=1, le=100)
    measure_iters: int = Field(default=15, ge=3, le=200)
    export_trace: bool = True


class AlignmentAnalyzeRequest(BaseModel):
    dimension: int = Field(default=497, ge=8, le=8192)
    input_dim: int | None = Field(default=None, ge=8, le=8192)
    operation: str = "linear"
    batch_size: int = Field(default=16, ge=1, le=512)
    device: str = "cpu"
    precision: str = "fp32"
    num_threads: int = Field(default=4, ge=1, le=256)
    window: int = Field(default=24, ge=8, le=128)
    warmup_iters: int = Field(default=8, ge=1, le=100)
    measure_iters: int = Field(default=25, ge=3, le=200)
    seed: int = 42


class PredictorTrainRequest(BaseModel):
    algorithm: str = "hist_gradient_boosting"
    name: str | None = None
    log_target: bool = True
    experiment_ids: list[int] | None = None
    run_ablation: bool = True
    split_strategies: list[str] | None = None
    seed: int = 42


class PredictorPredictRequest(BaseModel):
    model_id: int | None = None
    operation: str = "linear"
    device: str = "cpu"
    backend: str = "pytorch_eager"
    precision: str = "fp32"
    batch_size: int = Field(default=16, ge=1, le=2048)
    m: int = Field(default=1, ge=1, le=16384)
    n: int = Field(default=512, ge=1, le=16384)
    k: int = Field(default=512, ge=1, le=16384)
    contiguous: bool = True
    num_threads: int = Field(default=4, ge=1, le=256)


class OptimizerSearchRequest(BaseModel):
    model_name: str = "mlp"
    base_config: dict[str, Any] = Field(default_factory=dict)
    batch_size: int = Field(default=16, ge=1, le=512)
    device: str = "cpu"
    objective: str = "latency"
    search_algorithm: str = "local_search"
    budget: int = Field(default=10, ge=2, le=40)
    max_param_increase_pct: float = Field(default=25.0, ge=-90.0, le=500.0)
    max_memory_bytes: int | None = None
    allowed_precisions: list[str] = Field(default_factory=lambda: ["fp32"])
    validate_empirically: bool = True
    predictor_model_id: int | None = None
    warmup_iters: int = Field(default=6, ge=1, le=100)
    measure_iters: int = Field(default=20, ge=3, le=200)
    seed: int = 42


class OptimizerValidateRequest(BaseModel):
    candidate_id: int | None = None
    model_name: str = "mlp"
    proposed_config: dict[str, Any] = Field(default_factory=dict)
    batch_size: int = Field(default=16, ge=1, le=512)
    device: str = "cpu"
    precision: str = "fp32"
    warmup_iters: int = Field(default=8, ge=1, le=100)
    measure_iters: int = Field(default=30, ge=3, le=200)
    seed: int = 42


class ExperimentCreateRequest(BaseModel):
    name: str
    experiment_type: str = "research"
    preset: str | None = None
    description: str | None = None
    hypothesis: str | None = None
    config: dict[str, Any] = Field(default_factory=dict)
    seed: int = 42


class ResearchNoteCreateRequest(BaseModel):
    experiment_id: int | None = None
    title: str
    category: str = "observation"
    hypothesis: str | None = None
    content: str
    tags: list[str] = Field(default_factory=list)


class RuntimeCompareRequest(BaseModel):
    model_name: str = "mlp"
    batch_size: int = Field(default=16, ge=1, le=256)
    device: str = "cpu"
    hidden_dim: int = Field(default=512, ge=16, le=4096)
    warmup_iters: int = Field(default=8, ge=1, le=100)
    measure_iters: int = Field(default=30, ge=3, le=200)
    seed: int = 42


class PruningExperimentRequest(BaseModel):
    dataset: str = "fashion_mnist"
    device: str = "cpu"
    epochs: int = Field(default=3, ge=1, le=20)
    measure_iters: int = Field(default=30, ge=5, le=200)
    seed: int = 42


class NativeBenchRequest(BaseModel):
    m: int = Field(default=256, ge=16, le=1024)
    n: int = Field(default=256, ge=16, le=1024)
    k: int = Field(default=256, ge=16, le=1024)
    iters: int = Field(default=8, ge=1, le=50)
