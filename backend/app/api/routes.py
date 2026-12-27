"""FastAPI REST and WebSocket gateway for TensorFit."""

from __future__ import annotations

import asyncio
import hashlib
import json
import subprocess
from pathlib import Path
from typing import Any

from fastapi import (
    APIRouter,
    File,
    HTTPException,
    Query,
    UploadFile,
    WebSocket,
    WebSocketDisconnect,
)
from fastapi.responses import PlainTextResponse, Response

from backend.app.schemas import (
    AlignmentAnalyzeRequest,
    BenchmarkCreateRequest,
    ExperimentCreateRequest,
    ModelAnalyzeRequest,
    ModelProfileRequest,
    NativeBenchRequest,
    OptimizerSearchRequest,
    OptimizerValidateRequest,
    PredictorPredictRequest,
    PredictorTrainRequest,
    PruningExperimentRequest,
    ResearchNoteCreateRequest,
    RuntimeCompareRequest,
)
from backend.app.services.worker import worker_manager
from tensorfit.analysis import (
    analyze_onnx_model,
    analyze_pytorch_model,
    benchmark_alignment_candidates,
)
from tensorfit.benchmarking import PRESETS, expand_sweep_specs, get_preset_config
from tensorfit.benchmarking.runtime_compare import compare_runtimes
from tensorfit.config import get_settings
from tensorfit.hardware import capture_environment_snapshot
from tensorfit.models import build_builtin_model, list_builtin_models
from tensorfit.optimization import (
    run_pruning_comparison,
    search_architecture_candidates,
    validate_candidate_on_hardware,
)
from tensorfit.persistence import (
    Experiment,
    LayerProfile,
    ModelArchitecture,
    OptimizationCandidate,
    PredictionEvaluation,
    PredictionModel,
    ResearchNote,
    canonical_hash,
    export_experiment_csv,
    export_experiment_json,
    export_experiment_markdown,
    export_experiment_yaml,
    get_db_manager,
    record_environment_snapshot,
)
from tensorfit.persistence.exporters import serialize_experiment_full
from tensorfit.prediction import (
    load_prediction_artifact,
    predict_latency,
    train_and_evaluate_predictor,
)
from tensorfit.profiling import profile_pytorch_model

router = APIRouter()


@router.get("/api/hardware")
def get_hardware() -> dict[str, Any]:
    snap = capture_environment_snapshot()
    return snap.to_dict()


@router.get("/api/system")
def get_system_overview() -> dict[str, Any]:
    snap = capture_environment_snapshot()
    db = get_db_manager()
    settings = get_settings()
    with db.session() as sess:
        experiments = sess.query(Experiment).order_by(Experiment.created_at.desc()).all()
        completed_exps = [e for e in experiments if e.status == "completed"]
        total_configs = sum((e.summary_json or {}).get("completed_configs", 0) for e in completed_exps)
        total_inversions = sum((e.summary_json or {}).get("inversions_count", 0) for e in completed_exps)
        total_ci_inversions = sum((e.summary_json or {}).get("inversions_ci_separated", 0) for e in completed_exps)
        best_speedup = max(
            ((e.summary_json or {}).get("max_inversion_speedup") or 0.0 for e in completed_exps),
            default=0.0,
        )
        latest_pm = sess.query(PredictionModel).order_by(PredictionModel.created_at.desc()).first()
        pred_r2: float | None = None
        pred_mdape: float | None = None
        if latest_pm is not None:
            ev = (
                sess.query(PredictionEvaluation)
                .filter_by(model_id=latest_pm.id, split_strategy="grouped_random")
                .first()
            )
            if ev is not None:
                pred_r2 = ev.r2_score
                pred_mdape = ev.mdape_pct

        recent = [
            {
                "id": e.id,
                "name": e.name,
                "experiment_type": e.experiment_type,
                "preset": e.preset,
                "status": e.status,
                "progress": e.progress,
                "completed_configs": e.completed_configs,
                "total_configs": e.total_configs,
                "inversions_count": (e.summary_json or {}).get("inversions_count", 0),
                "max_inversion_speedup": (e.summary_json or {}).get("max_inversion_speedup"),
                "created_at": e.created_at.isoformat() if e.created_at else None,
            }
            for e in experiments[:8]
        ]

    return {
        "environment": snap.to_dict(),
        "database_backend": "postgresql" if "postgres" in settings.database_url else "sqlite",
        "active_benchmark_experiment_id": worker_manager.active_experiment_id(),
        "stats": {
            "total_experiments": len(experiments),
            "completed_experiments": len(completed_exps),
            "benchmark_configs_tested": total_configs,
            "observed_inversions": total_inversions,
            "ci_separated_inversions": total_ci_inversions,
            "best_validated_speedup": best_speedup if best_speedup > 1.0 else None,
            "latest_predictor_r2": pred_r2,
            "latest_predictor_mdape_pct": pred_mdape,
        },
        "recent_experiments": recent,
        "presets": list(PRESETS.keys()),
    }


@router.get("/api/presets")
def list_presets() -> dict[str, Any]:
    return {"presets": PRESETS}


@router.get("/api/models")
def get_models() -> dict[str, Any]:
    db = get_db_manager()
    with db.session() as sess:
        saved = sess.query(ModelArchitecture).order_by(ModelArchitecture.created_at.desc()).limit(25).all()
        analyzed = [
            {
                "id": m.id,
                "name": m.name,
                "family": m.family,
                "source": m.source,
                "total_params": m.total_params,
                "estimated_flops": m.estimated_flops,
                "measured_e2e_median_ms": m.measured_e2e_median_ms,
                "layer_count": m.layer_count,
                "created_at": m.created_at.isoformat() if m.created_at else None,
            }
            for m in saved
        ]
    return {"builtin": list_builtin_models(), "analyzed": analyzed}


@router.post("/api/models/analyze")
def analyze_model_endpoint(req: ModelAnalyzeRequest) -> dict[str, Any]:
    try:
        model, input_shape, meta = build_builtin_model(
            req.model_name, batch_size=req.batch_size, config=req.config
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    analysis = analyze_pytorch_model(
        model,
        input_shape,
        name=req.model_name,
        family=meta["family"],
        dtype_str=req.dtype,
    )
    analysis["config"] = meta["config"]

    db = get_db_manager()
    with db.session() as sess:
        row = ModelArchitecture(
            name=analysis["name"],
            family=analysis["family"],
            source="builtin",
            config_json=meta["config"],
            input_shape=input_shape,
            total_params=analysis["total_params"],
            trainable_params=analysis["trainable_params"],
            estimated_flops=analysis["estimated_flops"],
            estimated_memory_bytes=analysis["estimated_memory_bytes"],
            layer_count=analysis["layer_count"],
            analysis_json=analysis,
        )
        sess.add(row)
        sess.flush()
        analysis["architecture_id"] = row.id
        for layer in analysis["layers"]:
            sess.add(
                LayerProfile(
                    model_id=row.id,
                    layer_index=layer["layer_index"],
                    layer_name=layer["layer_name"],
                    layer_type=layer["layer_type"],
                    input_shape=layer["input_shape"],
                    output_shape=layer["output_shape"],
                    weight_shape=layer["weight_shape"],
                    strides=layer["strides"],
                    contiguous=layer["contiguous"],
                    dtype=layer["dtype"],
                    params_count=layer["params_count"],
                    estimated_flops=layer["estimated_flops"],
                    activation_bytes=layer["activation_bytes"],
                    arithmetic_intensity=layer["arithmetic_intensity"],
                    alignment_flags=layer["alignment_flags"],
                )
            )
    return analysis


@router.post("/api/models/analyze-onnx")
async def analyze_onnx_upload(file: UploadFile = File(...)) -> dict[str, Any]:
    if not file.filename or not file.filename.lower().endswith(".onnx"):
        raise HTTPException(
            status_code=400,
            detail="Only .onnx files are accepted. Untrusted pickle/pt/pth files are rejected for security.",
        )
    settings = get_settings()
    max_bytes = settings.max_upload_mb * 1024 * 1024
    raw = await file.read(max_bytes + 1)
    if len(raw) > max_bytes:
        raise HTTPException(status_code=413, detail=f"File exceeds {settings.max_upload_mb} MB limit.")

    safe_name = f"{hashlib.sha256(raw).hexdigest()[:12]}.onnx"
    dest = settings.uploads_dir / safe_name
    dest.write_bytes(raw)
    try:
        analysis = analyze_onnx_model(dest, max_size_mb=settings.max_upload_mb)
    except Exception as exc:
        dest.unlink(missing_ok=True)
        raise HTTPException(status_code=400, detail=f"Invalid ONNX model: {exc}") from exc

    db = get_db_manager()
    with db.session() as sess:
        row = ModelArchitecture(
            name=Path(file.filename).stem,
            family="onnx",
            source="onnx_upload",
            input_shape=analysis.get("input_shape", []),
            total_params=analysis["total_params"],
            trainable_params=0,
            estimated_flops=0.0,
            estimated_memory_bytes=analysis["estimated_memory_bytes"],
            layer_count=analysis["layer_count"],
            analysis_json=analysis,
        )
        sess.add(row)
        sess.flush()
        analysis["architecture_id"] = row.id
    return analysis


@router.post("/api/models/profile")
def profile_model_endpoint(req: ModelProfileRequest) -> dict[str, Any]:
    try:
        model, input_shape, meta = build_builtin_model(
            req.model_name, batch_size=req.batch_size, config=req.config
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    prof = profile_pytorch_model(
        model,
        input_shape,
        name=req.model_name,
        family=meta["family"],
        device=req.device,
        warmup_iters=req.warmup_iters,
        measure_iters=req.measure_iters,
        export_trace=req.export_trace,
    )
    prof["config"] = meta["config"]

    db = get_db_manager()
    with db.session() as sess:
        row = ModelArchitecture(
            name=prof["name"],
            family=prof["family"],
            source="builtin_profiled",
            config_json=meta["config"],
            input_shape=input_shape,
            total_params=prof["total_params"],
            trainable_params=prof["trainable_params"],
            estimated_flops=prof["estimated_flops"],
            estimated_memory_bytes=prof["estimated_memory_bytes"],
            measured_e2e_median_ms=prof["measured_e2e_median_ms"],
            layer_count=prof["layer_count"],
            analysis_json={k: v for k, v in prof.items() if k != "measured_e2e_samples_ms"},
            trace_path=prof.get("trace_path"),
        )
        sess.add(row)
        sess.flush()
        prof["architecture_id"] = row.id
        for layer in prof["layers"]:
            sess.add(
                LayerProfile(
                    model_id=row.id,
                    layer_index=layer["layer_index"],
                    layer_name=layer["layer_name"],
                    layer_type=layer["layer_type"],
                    input_shape=layer["input_shape"],
                    output_shape=layer["output_shape"],
                    weight_shape=layer["weight_shape"],
                    strides=layer["strides"],
                    contiguous=layer["contiguous"],
                    dtype=layer["dtype"],
                    params_count=layer["params_count"],
                    estimated_flops=layer["estimated_flops"],
                    activation_bytes=layer["activation_bytes"],
                    arithmetic_intensity=layer["arithmetic_intensity"],
                    measured_latency_ms=layer.get("measured_latency_ms"),
                    latency_pct=layer.get("latency_pct"),
                    memory_alloc_bytes=layer.get("memory_alloc_bytes"),
                    alignment_flags=layer["alignment_flags"],
                    bottleneck_hint=layer.get("bottleneck_hint"),
                )
            )
    return prof


@router.get("/api/models/traces/{filename}")
def get_profiler_trace(filename: str) -> Response:
    settings = get_settings()
    safe = Path(filename).name
    path = settings.traces_dir / safe
    if not path.exists() or not path.is_file():
        raise HTTPException(status_code=404, detail="Trace file not found")
    return Response(content=path.read_bytes(), media_type="application/json")


@router.post("/api/alignment/analyze")
def alignment_analyze_endpoint(req: AlignmentAnalyzeRequest) -> dict[str, Any]:
    return benchmark_alignment_candidates(
        req.dimension,
        input_dim=req.input_dim,
        operation=req.operation,
        batch_size=req.batch_size,
        device=req.device,
        precision=req.precision,
        num_threads=req.num_threads,
        warmup_iters=req.warmup_iters,
        measure_iters=req.measure_iters,
        window=req.window,
        seed=req.seed,
    )


@router.post("/api/benchmarks", status_code=202)
def create_benchmark(req: BenchmarkCreateRequest) -> dict[str, Any]:
    if req.preset:
        try:
            cfg = get_preset_config(req.preset)
        except KeyError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        cfg["preset"] = req.preset
    else:
        cfg = {}

    if req.name:
        cfg["name"] = req.name
    elif "name" not in cfg:
        cfg["name"] = "Custom Benchmark Sweep"
    if req.hypothesis is not None:
        cfg["hypothesis"] = req.hypothesis
    if req.description is not None:
        cfg["description"] = req.description
    if req.devices is not None:
        cfg["devices"] = req.devices
    if req.operations is not None:
        cfg["operations"] = req.operations
    if req.dimensions is not None:
        cfg["dimensions"] = req.dimensions
    if req.batch_sizes is not None:
        cfg["batch_sizes"] = req.batch_sizes
    if req.precisions is not None:
        cfg["precisions"] = req.precisions
    if req.contiguous_modes is not None:
        cfg["contiguous_modes"] = req.contiguous_modes

    cfg["num_threads"] = req.num_threads
    cfg["warmup_iters"] = req.warmup_iters
    cfg["measure_iters"] = req.measure_iters
    cfg["backend"] = req.backend
    cfg["randomize_order"] = req.randomize_order
    cfg["verify_numerics"] = req.verify_numerics
    cfg["seed"] = req.seed
    cfg.setdefault("experiment_type", req.experiment_type)

    specs = expand_sweep_specs(cfg)
    if len(specs) > 600:
        raise HTTPException(
            status_code=400,
            detail=f"Requested sweep expands to {len(specs)} configs (max 600 per API job). Narrow dimensions or batch sizes.",
        )

    db = get_db_manager()
    with db.session() as sess:
        hw, sw, snap = record_environment_snapshot(sess)
        exp = Experiment(
            name=cfg["name"],
            experiment_type=cfg["experiment_type"],
            preset=cfg.get("preset"),
            description=cfg.get("description"),
            hypothesis=cfg.get("hypothesis"),
            status="pending",
            progress=0.0,
            completed_configs=0,
            total_configs=len(specs),
            seed=req.seed,
            config_hash=canonical_hash(cfg),
            config_json=cfg,
            git_commit=snap.software.git_commit,
            hardware_profile_id=hw.id,
            software_env_id=sw.id,
        )
        sess.add(exp)
        sess.flush()
        exp_id = exp.id

    queue_pos = worker_manager.enqueue(exp_id, cfg)
    return {
        "experiment_id": exp_id,
        "status": "pending",
        "total_configs": len(specs),
        "queue_position": queue_pos,
        "websocket_url": f"/ws/experiments/{exp_id}",
    }


@router.get("/api/benchmarks")
def list_benchmarks(limit: int = Query(default=50, ge=1, le=200)) -> dict[str, Any]:
    db = get_db_manager()
    with db.session() as sess:
        exps = sess.query(Experiment).order_by(Experiment.created_at.desc()).limit(limit).all()
        items = [
            {
                "id": e.id,
                "name": e.name,
                "experiment_type": e.experiment_type,
                "preset": e.preset,
                "status": e.status,
                "progress": e.progress,
                "completed_configs": e.completed_configs,
                "total_configs": e.total_configs,
                "summary": e.summary_json,
                "error_message": e.error_message,
                "created_at": e.created_at.isoformat() if e.created_at else None,
                "completed_at": e.completed_at.isoformat() if e.completed_at else None,
            }
            for e in exps
        ]
    return {"benchmarks": items}


@router.get("/api/benchmarks/{experiment_id}")
def get_benchmark(experiment_id: int) -> dict[str, Any]:
    db = get_db_manager()
    with db.session() as sess:
        exp = sess.get(Experiment, experiment_id)
        if exp is None:
            raise HTTPException(status_code=404, detail="Benchmark not found")
        return {
            "id": exp.id,
            "name": exp.name,
            "experiment_type": exp.experiment_type,
            "preset": exp.preset,
            "hypothesis": exp.hypothesis,
            "status": exp.status,
            "progress": exp.progress,
            "completed_configs": exp.completed_configs,
            "total_configs": exp.total_configs,
            "config": exp.config_json,
            "summary": exp.summary_json,
            "error_message": exp.error_message,
            "created_at": exp.created_at.isoformat() if exp.created_at else None,
            "completed_at": exp.completed_at.isoformat() if exp.completed_at else None,
        }


@router.post("/api/benchmarks/{experiment_id}/cancel")
def cancel_benchmark(experiment_id: int) -> dict[str, Any]:
    ok = worker_manager.request_cancel(experiment_id)
    if not ok:
        raise HTTPException(status_code=404, detail="Benchmark not found")
    return {"experiment_id": experiment_id, "cancel_requested": True}


@router.get("/api/benchmarks/{experiment_id}/results")
def get_benchmark_results(experiment_id: int) -> dict[str, Any]:
    db = get_db_manager()
    with db.session() as sess:
        try:
            return serialize_experiment_full(sess, experiment_id)
        except ValueError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc


@router.post("/api/predictor/train")
def predictor_train_endpoint(req: PredictorTrainRequest) -> dict[str, Any]:
    db = get_db_manager()
    records: list[dict[str, Any]] = []
    with db.session() as sess:
        q = sess.query(Experiment)
        if req.experiment_ids:
            q = q.filter(Experiment.id.in_(req.experiment_ids))
        for exp in q.all():
            data = serialize_experiment_full(sess, exp.id)
            cpu = (data["hardware"] or {}).get("cpu", {})
            for row in data["results"]:
                if row["status"] == "completed":
                    row["cpu_physical_cores"] = cpu.get("physical_cores")
                    row["cpu_logical_cores"] = cpu.get("logical_cores")
                    row["cache_sizes"] = cpu.get("cache_sizes")
                    records.append(row)

    try:
        return train_and_evaluate_predictor(
            records,
            algorithm=req.algorithm,
            name=req.name,
            log_target=req.log_target,
            split_strategies=req.split_strategies,
            run_ablation=req.run_ablation,
            seed=req.seed,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.post("/api/predictor/predict")
def predictor_predict_endpoint(req: PredictorPredictRequest) -> dict[str, Any]:
    db = get_db_manager()
    with db.session() as sess:
        pm = (
            sess.get(PredictionModel, req.model_id)
            if req.model_id is not None
            else sess.query(PredictionModel).order_by(PredictionModel.created_at.desc()).first()
        )
        if pm is None or not pm.artifact_path or not Path(pm.artifact_path).exists():
            raise HTTPException(status_code=404, detail="No trained latency predictor artifact found. Train one first.")
        artifact_path = pm.artifact_path
        model_meta = {"model_id": pm.id, "name": pm.name, "algorithm": pm.algorithm}

    artifact = load_prediction_artifact(artifact_path)
    snap = capture_environment_snapshot()
    payload = req.model_dump()
    payload["cpu_physical_cores"] = snap.cpu.physical_cores
    payload["cpu_logical_cores"] = snap.cpu.logical_cores
    payload["cache_sizes"] = snap.cpu.cache_sizes
    pred = predict_latency(artifact, payload)
    return {**model_meta, **pred}


@router.get("/api/predictor/evaluation")
def predictor_evaluation_endpoint(model_id: int | None = Query(default=None)) -> dict[str, Any]:
    db = get_db_manager()
    with db.session() as sess:
        models = sess.query(PredictionModel).order_by(PredictionModel.created_at.desc()).all()
        if not models:
            return {"models": [], "active_model": None, "evaluations": {}}
        selected = next((m for m in models if m.id == model_id), models[0]) if model_id else models[0]
        evals: dict[str, Any] = {}
        ablation: dict[str, Any] = {}
        for ev in selected.evaluations:
            evals[ev.split_strategy] = {
                "mae_ms": ev.mae_ms,
                "rmse_ms": ev.rmse_ms,
                "mdape_pct": ev.mdape_pct,
                "r2_score": ev.r2_score,
                "spearman_rho": ev.spearman_rho,
                "feature_importance": ev.feature_importance,
                "baseline_comparison": ev.baseline_comparison,
                "residuals_json": ev.residuals_json,
                "notes": ev.notes,
                "status": "completed" if ev.mae_ms is not None else "unavailable",
            }
            if ev.ablation_json:
                ablation = ev.ablation_json

        return {
            "models": [
                {
                    "id": m.id,
                    "name": m.name,
                    "algorithm": m.algorithm,
                    "training_rows": m.training_rows,
                    "device_scope": m.device_scope,
                    "log_target": m.log_target,
                    "created_at": m.created_at.isoformat() if m.created_at else None,
                }
                for m in models
            ],
            "active_model": {
                "id": selected.id,
                "name": selected.name,
                "algorithm": selected.algorithm,
                "training_rows": selected.training_rows,
                "device_scope": selected.device_scope,
                "feature_columns": selected.feature_columns,
                "single_device_warning": len(selected.device_scope or []) < 2,
            },
            "evaluations": evals,
            "ablation": ablation,
        }


@router.post("/api/optimizer/search")
def optimizer_search_endpoint(req: OptimizerSearchRequest) -> dict[str, Any]:
    artifact = None
    if req.predictor_model_id is not None:
        db = get_db_manager()
        with db.session() as sess:
            pm = sess.get(PredictionModel, req.predictor_model_id)
            if pm and pm.artifact_path and Path(pm.artifact_path).exists():
                artifact = load_prediction_artifact(pm.artifact_path)

    res = search_architecture_candidates(
        req.model_name,
        base_config=req.base_config,
        batch_size=req.batch_size,
        device=req.device,
        objective=req.objective,
        search_algorithm=req.search_algorithm,
        budget=req.budget,
        max_param_increase_pct=req.max_param_increase_pct,
        max_memory_bytes=req.max_memory_bytes,
        allowed_precisions=req.allowed_precisions,
        validate_empirically=req.validate_empirically,
        predictor_artifact=artifact,
        warmup_iters=req.warmup_iters,
        measure_iters=req.measure_iters,
        seed=req.seed,
    )

    db = get_db_manager()
    with db.session() as sess:
        for c in res["candidates"]:
            row = OptimizationCandidate(
                architecture_name=c["architecture_name"],
                modification_type=c["modification_type"],
                search_algorithm=c["search_algorithm"],
                objective=c["objective"],
                proposed_config_json=c["proposed_config"],
                original_latency_ms=c["original_latency_ms"],
                predicted_latency_ms=c["predicted_latency_ms"],
                validated_latency_ms=c["validated_latency_ms"],
                uncertainty_ms=c["uncertainty_ms"],
                params_original=c["params_original"],
                params_proposed=c["params_proposed"],
                flops_original=c["flops_original"],
                flops_proposed=c["flops_proposed"],
                memory_original_bytes=c["memory_original_bytes"],
                memory_proposed_bytes=c["memory_proposed_bytes"],
                is_pareto=c["is_pareto"],
                validation_status=c["validation_status"],
                requires_retraining=c["requires_retraining"],
                rationale=c["rationale"],
            )
            sess.add(row)
            sess.flush()
            c["candidate_id"] = row.id
    return res


@router.post("/api/optimizer/validate")
def optimizer_validate_endpoint(req: OptimizerValidateRequest) -> dict[str, Any]:
    res = validate_candidate_on_hardware(
        req.model_name,
        req.proposed_config,
        batch_size=req.batch_size,
        device=req.device,
        precision=req.precision,
        warmup_iters=req.warmup_iters,
        measure_iters=req.measure_iters,
        seed=req.seed,
    )
    if req.candidate_id is not None:
        db = get_db_manager()
        with db.session() as sess:
            cand = sess.get(OptimizationCandidate, req.candidate_id)
            if cand is not None:
                cand.validated_latency_ms = res["median_ms"]
                cand.validation_status = "validated"
    return res


@router.post("/api/runtime/compare")
def runtime_compare_endpoint(req: RuntimeCompareRequest) -> dict[str, Any]:
    return compare_runtimes(
        req.model_name,
        hidden_dim=req.hidden_dim,
        batch_size=req.batch_size,
        device=req.device,
        warmup_iters=req.warmup_iters,
        measure_iters=req.measure_iters,
        seed=req.seed,
    )


@router.post("/api/experiments/pruning")
def pruning_experiment_endpoint(req: PruningExperimentRequest) -> dict[str, Any]:
    return run_pruning_comparison(
        dataset=req.dataset,
        device=req.device,
        epochs=req.epochs,
        measure_iters=req.measure_iters,
        seed=req.seed,
    )


@router.post("/api/native/benchmark")
def native_bench_endpoint(req: NativeBenchRequest) -> dict[str, Any]:
    settings = get_settings()
    exe = settings.project_root / "native" / "cpp" / "build" / "matmul_bench"
    if not exe.exists():
        raise HTTPException(
            status_code=404,
            detail="Native C++ benchmark binary not built yet. Run `make build-cpp` to compile it.",
        )
    proc = subprocess.run(
        [str(exe), str(req.m), str(req.n), str(req.k), str(req.iters)],
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    if proc.returncode != 0:
        raise HTTPException(status_code=500, detail=f"Native benchmark failed: {proc.stderr}")
    return json.loads(proc.stdout)


@router.get("/api/experiments")
def list_experiments(limit: int = Query(default=100, ge=1, le=500)) -> dict[str, Any]:
    db = get_db_manager()
    with db.session() as sess:
        exps = sess.query(Experiment).order_by(Experiment.created_at.desc()).limit(limit).all()
        notes = sess.query(ResearchNote).order_by(ResearchNote.created_at.desc()).limit(100).all()
        return {
            "experiments": [
                {
                    "id": e.id,
                    "name": e.name,
                    "experiment_type": e.experiment_type,
                    "preset": e.preset,
                    "hypothesis": e.hypothesis,
                    "description": e.description,
                    "status": e.status,
                    "progress": e.progress,
                    "completed_configs": e.completed_configs,
                    "total_configs": e.total_configs,
                    "seed": e.seed,
                    "config_hash": e.config_hash,
                    "git_commit": e.git_commit,
                    "summary": e.summary_json,
                    "created_at": e.created_at.isoformat() if e.created_at else None,
                    "completed_at": e.completed_at.isoformat() if e.completed_at else None,
                }
                for e in exps
            ],
            "notes": [
                {
                    "id": n.id,
                    "experiment_id": n.experiment_id,
                    "title": n.title,
                    "category": n.category,
                    "hypothesis": n.hypothesis,
                    "content": n.content,
                    "tags": n.tags,
                    "created_at": n.created_at.isoformat() if n.created_at else None,
                }
                for n in notes
            ],
        }


@router.post("/api/experiments", status_code=201)
def create_experiment_endpoint(req: ExperimentCreateRequest) -> dict[str, Any]:
    db = get_db_manager()
    with db.session() as sess:
        hw, sw, snap = record_environment_snapshot(sess)
        exp = Experiment(
            name=req.name,
            experiment_type=req.experiment_type,
            preset=req.preset,
            description=req.description,
            hypothesis=req.hypothesis,
            status="draft",
            seed=req.seed,
            config_hash=canonical_hash(req.config),
            config_json=req.config,
            git_commit=snap.software.git_commit,
            hardware_profile_id=hw.id,
            software_env_id=sw.id,
        )
        sess.add(exp)
        sess.flush()
        return {"id": exp.id, "name": exp.name, "status": exp.status, "config_hash": exp.config_hash}


@router.get("/api/experiments/{experiment_id}")
def get_experiment_endpoint(experiment_id: int) -> dict[str, Any]:
    db = get_db_manager()
    with db.session() as sess:
        try:
            return serialize_experiment_full(sess, experiment_id)
        except ValueError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc


@router.get("/api/experiments/{experiment_id}/export")
def export_experiment_endpoint(
    experiment_id: int,
    format: str = Query(default="csv", pattern="^(csv|json|yaml|md|markdown)$"),
) -> Response:
    db = get_db_manager()
    with db.session() as sess:
        try:
            if format == "csv":
                data = export_experiment_csv(sess, experiment_id)
                return PlainTextResponse(
                    data,
                    media_type="text/csv",
                    headers={"Content-Disposition": f'attachment; filename="tensorfit_exp_{experiment_id}.csv"'},
                )
            if format == "json":
                data = export_experiment_json(sess, experiment_id)
                return PlainTextResponse(
                    data,
                    media_type="application/json",
                    headers={"Content-Disposition": f'attachment; filename="tensorfit_exp_{experiment_id}.json"'},
                )
            if format == "yaml":
                data = export_experiment_yaml(sess, experiment_id)
                return PlainTextResponse(
                    data,
                    media_type="application/x-yaml",
                    headers={"Content-Disposition": f'attachment; filename="tensorfit_exp_{experiment_id}.yaml"'},
                )
            data = export_experiment_markdown(sess, experiment_id)
            return PlainTextResponse(
                data,
                media_type="text/markdown",
                headers={"Content-Disposition": f'attachment; filename="tensorfit_exp_{experiment_id}.md"'},
            )
        except ValueError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc


@router.post("/api/research/notes", status_code=201)
def create_research_note(req: ResearchNoteCreateRequest) -> dict[str, Any]:
    db = get_db_manager()
    with db.session() as sess:
        note = ResearchNote(
            experiment_id=req.experiment_id,
            title=req.title,
            category=req.category,
            hypothesis=req.hypothesis,
            content=req.content,
            tags=req.tags,
        )
        sess.add(note)
        sess.flush()
        return {
            "id": note.id,
            "experiment_id": note.experiment_id,
            "title": note.title,
            "category": note.category,
            "hypothesis": note.hypothesis,
            "content": note.content,
            "tags": note.tags,
            "created_at": note.created_at.isoformat() if note.created_at else None,
        }


@router.websocket("/ws/experiments/{experiment_id}")
async def experiment_ws(websocket: WebSocket, experiment_id: int) -> None:
    await websocket.accept()
    loop = asyncio.get_running_loop()
    q = worker_manager.hub.subscribe(experiment_id, loop)
    try:
        # Send cached history first so late subscribers see live context
        for past in worker_manager.hub.history(experiment_id):
            await websocket.send_json(past)
        while True:
            try:
                evt = await asyncio.wait_for(q.get(), timeout=20.0)
                await websocket.send_json(evt)
                if evt.get("type") in {"finished", "failed", "cancelled"}:
                    await asyncio.sleep(0.1)
            except TimeoutError:
                await websocket.send_json({"type": "heartbeat", "experiment_id": experiment_id})
    except WebSocketDisconnect:
        pass
    finally:
        worker_manager.hub.unsubscribe(experiment_id, q)
