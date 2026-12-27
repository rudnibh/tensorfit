"""SQLAlchemy 2.0 ORM schema covering all 13 TensorFit research entities."""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Any

from sqlalchemy import (
    JSON,
    Boolean,
    DateTime,
    Float,
    ForeignKey,
    Integer,
    String,
    Text,
    UniqueConstraint,
)
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, relationship


def utcnow() -> datetime:
    return datetime.now(UTC)


class Base(DeclarativeBase):
    pass


class HardwareProfile(Base):
    __tablename__ = "hardware_profiles"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    fingerprint: Mapped[str] = mapped_column(String(64), unique=True, index=True)
    cpu_model: Mapped[str | None] = mapped_column(String(255), nullable=True)
    cpu_arch: Mapped[str] = mapped_column(String(64))
    physical_cores: Mapped[int | None] = mapped_column(Integer, nullable=True)
    logical_cores: Mapped[int | None] = mapped_column(Integer, nullable=True)
    total_ram_bytes: Mapped[int | None] = mapped_column(Integer, nullable=True)
    instruction_sets: Mapped[list[str]] = mapped_column(JSON, default=list)
    cache_sizes: Mapped[dict[str, str]] = mapped_column(JSON, default=dict)
    blas_backend: Mapped[str | None] = mapped_column(String(255), nullable=True)
    gpus_json: Mapped[list[dict[str, Any]]] = mapped_column(JSON, default=list)
    raw_json: Mapped[dict[str, Any]] = mapped_column(JSON, default=dict)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)

    experiments: Mapped[list[Experiment]] = relationship(back_populates="hardware_profile")


class SoftwareEnvironment(Base):
    __tablename__ = "software_environments"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    env_hash: Mapped[str] = mapped_column(String(64), unique=True, index=True)
    os_name: Mapped[str] = mapped_column(String(64))
    os_release: Mapped[str] = mapped_column(String(128))
    python_version: Mapped[str] = mapped_column(String(64))
    pytorch_version: Mapped[str | None] = mapped_column(String(64), nullable=True)
    onnxruntime_version: Mapped[str | None] = mapped_column(String(64), nullable=True)
    cuda_version: Mapped[str | None] = mapped_column(String(64), nullable=True)
    cudnn_version: Mapped[str | None] = mapped_column(String(64), nullable=True)
    execution_backends: Mapped[list[str]] = mapped_column(JSON, default=list)
    git_commit: Mapped[str | None] = mapped_column(String(64), nullable=True)
    raw_json: Mapped[dict[str, Any]] = mapped_column(JSON, default=dict)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)

    experiments: Mapped[list[Experiment]] = relationship(back_populates="software_env")


class Experiment(Base):
    __tablename__ = "experiments"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    name: Mapped[str] = mapped_column(String(255), index=True)
    experiment_type: Mapped[str] = mapped_column(String(64), index=True, default="benchmark")
    preset: Mapped[str | None] = mapped_column(String(128), nullable=True)
    description: Mapped[str | None] = mapped_column(Text, nullable=True)
    hypothesis: Mapped[str | None] = mapped_column(Text, nullable=True)
    status: Mapped[str] = mapped_column(String(32), index=True, default="pending")
    progress: Mapped[float] = mapped_column(Float, default=0.0)
    completed_configs: Mapped[int] = mapped_column(Integer, default=0)
    total_configs: Mapped[int] = mapped_column(Integer, default=0)
    seed: Mapped[int] = mapped_column(Integer, default=42)
    config_hash: Mapped[str] = mapped_column(String(64), index=True)
    config_json: Mapped[dict[str, Any]] = mapped_column(JSON, default=dict)
    summary_json: Mapped[dict[str, Any]] = mapped_column(JSON, default=dict)
    git_commit: Mapped[str | None] = mapped_column(String(64), nullable=True)
    error_message: Mapped[str | None] = mapped_column(Text, nullable=True)
    cancel_requested: Mapped[bool] = mapped_column(Boolean, default=False)
    hardware_profile_id: Mapped[int | None] = mapped_column(
        ForeignKey("hardware_profiles.id"), nullable=True
    )
    software_env_id: Mapped[int | None] = mapped_column(
        ForeignKey("software_environments.id"), nullable=True
    )
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)
    started_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    completed_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)

    hardware_profile: Mapped[HardwareProfile | None] = relationship(back_populates="experiments")
    software_env: Mapped[SoftwareEnvironment | None] = relationship(back_populates="experiments")
    configurations: Mapped[list[BenchmarkConfiguration]] = relationship(
        back_populates="experiment", cascade="all, delete-orphan"
    )
    notes: Mapped[list[ResearchNote]] = relationship(
        back_populates="experiment", cascade="all, delete-orphan"
    )
    artifacts: Mapped[list[ExperimentArtifact]] = relationship(
        back_populates="experiment", cascade="all, delete-orphan"
    )


class BenchmarkConfiguration(Base):
    __tablename__ = "benchmark_configurations"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    experiment_id: Mapped[int] = mapped_column(ForeignKey("experiments.id"), index=True)
    config_hash: Mapped[str] = mapped_column(String(64), index=True)
    operation: Mapped[str] = mapped_column(String(64), index=True)
    device: Mapped[str] = mapped_column(String(32), index=True)
    backend: Mapped[str] = mapped_column(String(64), default="pytorch_eager")
    precision: Mapped[str] = mapped_column(String(32), index=True)
    batch_size: Mapped[int] = mapped_column(Integer, index=True)
    m: Mapped[int] = mapped_column(Integer)
    n: Mapped[int] = mapped_column(Integer)
    k: Mapped[int] = mapped_column(Integer)
    contiguous: Mapped[bool] = mapped_column(Boolean, default=True)
    num_threads: Mapped[int] = mapped_column(Integer, default=1)
    warmup_iters: Mapped[int] = mapped_column(Integer, default=10)
    measure_iters: Mapped[int] = mapped_column(Integer, default=30)
    extra_params: Mapped[dict[str, Any]] = mapped_column(JSON, default=dict)

    experiment: Mapped[Experiment] = relationship(back_populates="configurations")
    result: Mapped[BenchmarkResult | None] = relationship(
        back_populates="configuration", uselist=False, cascade="all, delete-orphan"
    )


class BenchmarkResult(Base):
    __tablename__ = "benchmark_results"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    configuration_id: Mapped[int] = mapped_column(
        ForeignKey("benchmark_configurations.id"), unique=True, index=True
    )
    status: Mapped[str] = mapped_column(String(32), index=True, default="completed")
    skip_reason: Mapped[str | None] = mapped_column(Text, nullable=True)
    mean_ms: Mapped[float | None] = mapped_column(Float, nullable=True)
    median_ms: Mapped[float | None] = mapped_column(Float, nullable=True)
    min_ms: Mapped[float | None] = mapped_column(Float, nullable=True)
    max_ms: Mapped[float | None] = mapped_column(Float, nullable=True)
    p95_ms: Mapped[float | None] = mapped_column(Float, nullable=True)
    p99_ms: Mapped[float | None] = mapped_column(Float, nullable=True)
    std_ms: Mapped[float | None] = mapped_column(Float, nullable=True)
    iqr_ms: Mapped[float | None] = mapped_column(Float, nullable=True)
    ci95_low_ms: Mapped[float | None] = mapped_column(Float, nullable=True)
    ci95_high_ms: Mapped[float | None] = mapped_column(Float, nullable=True)
    throughput_per_s: Mapped[float | None] = mapped_column(Float, nullable=True)
    effective_gflops: Mapped[float | None] = mapped_column(Float, nullable=True)
    params_count: Mapped[int | None] = mapped_column(Integer, nullable=True)
    flops_estimate: Mapped[float | None] = mapped_column(Float, nullable=True)
    activation_bytes: Mapped[int | None] = mapped_column(Integer, nullable=True)
    arithmetic_intensity: Mapped[float | None] = mapped_column(Float, nullable=True)
    memory_delta_bytes: Mapped[int | None] = mapped_column(Integer, nullable=True)
    peak_memory_bytes: Mapped[int | None] = mapped_column(Integer, nullable=True)
    kernel_median_ms: Mapped[float | None] = mapped_column(Float, nullable=True)
    h2d_transfer_ms: Mapped[float | None] = mapped_column(Float, nullable=True)
    compile_time_ms: Mapped[float | None] = mapped_column(Float, nullable=True)
    numerical_max_abs_err: Mapped[float | None] = mapped_column(Float, nullable=True)
    numerical_verified: Mapped[bool | None] = mapped_column(Boolean, nullable=True)
    input_strides: Mapped[list[int]] = mapped_column(JSON, default=list)
    output_shape: Mapped[list[int]] = mapped_column(JSON, default=list)
    raw_samples_path: Mapped[str | None] = mapped_column(String(512), nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)

    configuration: Mapped[BenchmarkConfiguration] = relationship(back_populates="result")
    samples: Mapped[list[TimingSample]] = relationship(
        back_populates="result", cascade="all, delete-orphan"
    )


class TimingSample(Base):
    __tablename__ = "timing_samples"
    __table_args__ = (UniqueConstraint("result_id", "sample_index", name="uq_result_sample_idx"),)

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    result_id: Mapped[int] = mapped_column(ForeignKey("benchmark_results.id"), index=True)
    sample_index: Mapped[int] = mapped_column(Integer)
    latency_ms: Mapped[float] = mapped_column(Float)
    sample_kind: Mapped[str] = mapped_column(String(32), default="end_to_end")

    result: Mapped[BenchmarkResult] = relationship(back_populates="samples")


class ModelArchitecture(Base):
    __tablename__ = "model_architectures"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    name: Mapped[str] = mapped_column(String(255), index=True)
    family: Mapped[str] = mapped_column(String(64), index=True)
    source: Mapped[str] = mapped_column(String(32), default="builtin")
    config_json: Mapped[dict[str, Any]] = mapped_column(JSON, default=dict)
    input_shape: Mapped[list[int]] = mapped_column(JSON, default=list)
    total_params: Mapped[int] = mapped_column(Integer, default=0)
    trainable_params: Mapped[int] = mapped_column(Integer, default=0)
    estimated_flops: Mapped[float] = mapped_column(Float, default=0.0)
    estimated_memory_bytes: Mapped[int] = mapped_column(Integer, default=0)
    measured_e2e_median_ms: Mapped[float | None] = mapped_column(Float, nullable=True)
    layer_count: Mapped[int] = mapped_column(Integer, default=0)
    analysis_json: Mapped[dict[str, Any]] = mapped_column(JSON, default=dict)
    trace_path: Mapped[str | None] = mapped_column(String(512), nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)

    layers: Mapped[list[LayerProfile]] = relationship(
        back_populates="model", cascade="all, delete-orphan"
    )
    candidates: Mapped[list[OptimizationCandidate]] = relationship(
        back_populates="original_model", cascade="all, delete-orphan"
    )


class LayerProfile(Base):
    __tablename__ = "layer_profiles"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    model_id: Mapped[int] = mapped_column(ForeignKey("model_architectures.id"), index=True)
    layer_index: Mapped[int] = mapped_column(Integer)
    layer_name: Mapped[str] = mapped_column(String(255))
    layer_type: Mapped[str] = mapped_column(String(128))
    input_shape: Mapped[list[int]] = mapped_column(JSON, default=list)
    output_shape: Mapped[list[int]] = mapped_column(JSON, default=list)
    weight_shape: Mapped[list[int]] = mapped_column(JSON, default=list)
    strides: Mapped[list[int]] = mapped_column(JSON, default=list)
    contiguous: Mapped[bool] = mapped_column(Boolean, default=True)
    dtype: Mapped[str] = mapped_column(String(32), default="float32")
    params_count: Mapped[int] = mapped_column(Integer, default=0)
    estimated_flops: Mapped[float] = mapped_column(Float, default=0.0)
    activation_bytes: Mapped[int] = mapped_column(Integer, default=0)
    arithmetic_intensity: Mapped[float | None] = mapped_column(Float, nullable=True)
    measured_latency_ms: Mapped[float | None] = mapped_column(Float, nullable=True)
    latency_pct: Mapped[float | None] = mapped_column(Float, nullable=True)
    memory_alloc_bytes: Mapped[int | None] = mapped_column(Integer, nullable=True)
    alignment_flags: Mapped[dict[str, Any]] = mapped_column(JSON, default=dict)
    bottleneck_hint: Mapped[str | None] = mapped_column(String(128), nullable=True)

    model: Mapped[ModelArchitecture] = relationship(back_populates="layers")


class PredictionModel(Base):
    __tablename__ = "prediction_models"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    name: Mapped[str] = mapped_column(String(255), index=True)
    version: Mapped[str] = mapped_column(String(64), default="1.0.0")
    algorithm: Mapped[str] = mapped_column(String(64), index=True)
    log_target: Mapped[bool] = mapped_column(Boolean, default=True)
    feature_columns: Mapped[list[str]] = mapped_column(JSON, default=list)
    training_rows: Mapped[int] = mapped_column(Integer, default=0)
    device_scope: Mapped[list[str]] = mapped_column(JSON, default=list)
    artifact_path: Mapped[str | None] = mapped_column(String(512), nullable=True)
    schema_path: Mapped[str | None] = mapped_column(String(512), nullable=True)
    hyperparams_json: Mapped[dict[str, Any]] = mapped_column(JSON, default=dict)
    status: Mapped[str] = mapped_column(String(32), default="ready")
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)

    evaluations: Mapped[list[PredictionEvaluation]] = relationship(
        back_populates="model", cascade="all, delete-orphan"
    )


class PredictionEvaluation(Base):
    __tablename__ = "prediction_evaluations"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    model_id: Mapped[int] = mapped_column(ForeignKey("prediction_models.id"), index=True)
    split_strategy: Mapped[str] = mapped_column(String(64), index=True)
    mae_ms: Mapped[float | None] = mapped_column(Float, nullable=True)
    rmse_ms: Mapped[float | None] = mapped_column(Float, nullable=True)
    mdape_pct: Mapped[float | None] = mapped_column(Float, nullable=True)
    r2_score: Mapped[float | None] = mapped_column(Float, nullable=True)
    spearman_rho: Mapped[float | None] = mapped_column(Float, nullable=True)
    feature_importance: Mapped[dict[str, float]] = mapped_column(JSON, default=dict)
    baseline_comparison: Mapped[dict[str, Any]] = mapped_column(JSON, default=dict)
    residuals_json: Mapped[dict[str, Any]] = mapped_column(JSON, default=dict)
    ablation_json: Mapped[dict[str, Any]] = mapped_column(JSON, default=dict)
    notes: Mapped[str | None] = mapped_column(Text, nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)

    model: Mapped[PredictionModel] = relationship(back_populates="evaluations")


class OptimizationCandidate(Base):
    __tablename__ = "optimization_candidates"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    original_model_id: Mapped[int | None] = mapped_column(
        ForeignKey("model_architectures.id"), nullable=True, index=True
    )
    experiment_id: Mapped[int | None] = mapped_column(
        ForeignKey("experiments.id"), nullable=True, index=True
    )
    architecture_name: Mapped[str] = mapped_column(String(255))
    modification_type: Mapped[str] = mapped_column(String(64))
    search_algorithm: Mapped[str] = mapped_column(String(64), default="local_search")
    objective: Mapped[str] = mapped_column(String(64), default="latency")
    proposed_config_json: Mapped[dict[str, Any]] = mapped_column(JSON, default=dict)
    original_latency_ms: Mapped[float | None] = mapped_column(Float, nullable=True)
    predicted_latency_ms: Mapped[float | None] = mapped_column(Float, nullable=True)
    validated_latency_ms: Mapped[float | None] = mapped_column(Float, nullable=True)
    uncertainty_ms: Mapped[float | None] = mapped_column(Float, nullable=True)
    params_original: Mapped[int | None] = mapped_column(Integer, nullable=True)
    params_proposed: Mapped[int | None] = mapped_column(Integer, nullable=True)
    flops_original: Mapped[float | None] = mapped_column(Float, nullable=True)
    flops_proposed: Mapped[float | None] = mapped_column(Float, nullable=True)
    memory_original_bytes: Mapped[int | None] = mapped_column(Integer, nullable=True)
    memory_proposed_bytes: Mapped[int | None] = mapped_column(Integer, nullable=True)
    accuracy_original: Mapped[float | None] = mapped_column(Float, nullable=True)
    accuracy_proposed: Mapped[float | None] = mapped_column(Float, nullable=True)
    is_pareto: Mapped[bool] = mapped_column(Boolean, default=False)
    validation_status: Mapped[str] = mapped_column(String(32), default="predicted")
    requires_retraining: Mapped[bool] = mapped_column(Boolean, default=True)
    rationale: Mapped[str] = mapped_column(Text, default="")
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)

    original_model: Mapped[ModelArchitecture | None] = relationship(back_populates="candidates")


class ResearchNote(Base):
    __tablename__ = "research_notes"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    experiment_id: Mapped[int | None] = mapped_column(
        ForeignKey("experiments.id"), nullable=True, index=True
    )
    title: Mapped[str] = mapped_column(String(255))
    category: Mapped[str] = mapped_column(String(64), default="observation")
    hypothesis: Mapped[str | None] = mapped_column(Text, nullable=True)
    content: Mapped[str] = mapped_column(Text)
    tags: Mapped[list[str]] = mapped_column(JSON, default=list)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=utcnow, onupdate=utcnow
    )

    experiment: Mapped[Experiment | None] = relationship(back_populates="notes")


class ExperimentArtifact(Base):
    __tablename__ = "experiment_artifacts"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    experiment_id: Mapped[int | None] = mapped_column(
        ForeignKey("experiments.id"), nullable=True, index=True
    )
    artifact_type: Mapped[str] = mapped_column(String(64))
    name: Mapped[str] = mapped_column(String(255))
    file_path: Mapped[str] = mapped_column(String(512))
    mime_type: Mapped[str | None] = mapped_column(String(128), nullable=True)
    size_bytes: Mapped[int | None] = mapped_column(Integer, nullable=True)
    sha256: Mapped[str | None] = mapped_column(String(64), nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)

    experiment: Mapped[Experiment | None] = relationship(back_populates="artifacts")
