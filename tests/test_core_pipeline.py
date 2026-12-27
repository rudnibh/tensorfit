"""Core tests for hardware detection, benchmarking correctness, models, analyzer, predictor, and optimizer."""

from __future__ import annotations

from pathlib import Path

import pytest

from tensorfit.analysis import analyze_onnx_model, analyze_pytorch_model
from tensorfit.benchmarking import BenchmarkSpec, run_benchmark_experiment, run_single_benchmark
from tensorfit.hardware import capture_environment_snapshot
from tensorfit.models import build_builtin_model
from tensorfit.optimization import compute_pareto_frontier, search_architecture_candidates
from tensorfit.prediction import predict_latency, train_and_evaluate_predictor
from tensorfit.profiling import profile_pytorch_model


def test_hardware_detection_snapshot():
    snap = capture_environment_snapshot()
    assert snap.cpu.logical_cores is not None and snap.cpu.logical_cores >= 1
    assert snap.software.python_version
    assert len(snap.fingerprint) == 16


@pytest.mark.parametrize("op", ["matmul", "bmm", "linear", "conv2d", "attention"])
def test_benchmark_ops_cpu_numerical_correctness(op: str):
    spec = BenchmarkSpec(
        operation=op,
        device="cpu",
        precision="fp32",
        batch_size=2,
        m=16 if op in {"matmul", "bmm", "attention"} else 1,
        n=32,
        k=32,
        contiguous=True,
        num_threads=1,
        warmup_iters=2,
        measure_iters=5,
    )
    out = run_single_benchmark(spec, seed=42, verify_numerics=True)
    assert out.status == "completed", out.skip_reason
    assert len(out.samples_ms) == 5
    assert out.summary["median_ms"] > 0
    assert out.numerical_verified is True


def test_benchmark_non_contiguous_cpu():
    spec = BenchmarkSpec(
        operation="matmul",
        device="cpu",
        precision="fp32",
        batch_size=2,
        m=16,
        n=32,
        k=32,
        contiguous=False,
        num_threads=1,
        warmup_iters=2,
        measure_iters=5,
    )
    out = run_single_benchmark(spec, seed=42, verify_numerics=True)
    assert out.status == "completed"
    assert out.numerical_verified is True


@pytest.mark.parametrize("op", ["linear", "conv2d", "attention"])
def test_benchmark_ops_cuda_if_available(op: str):
    import torch

    if not torch.cuda.is_available():
        pytest.skip("CUDA not available on this host")
    spec = BenchmarkSpec(
        operation=op,
        device="cuda",
        precision="fp32",
        batch_size=2,
        m=16 if op == "attention" else 1,
        n=32,
        k=32,
        contiguous=True,
        warmup_iters=2,
        measure_iters=5,
    )
    out = run_single_benchmark(spec, seed=42, verify_numerics=True)
    assert out.status == "completed", out.skip_reason
    assert out.numerical_verified is True


def test_benchmark_experiment_persistence_temp_db(tmp_path: Path):
    db_url = f"sqlite:///{tmp_path / 'test.db'}"
    cfg = {
        "name": "Test Sweep",
        "experiment_type": "quick",
        "devices": ["cpu"],
        "operations": ["linear"],
        "dimensions": [32, 33, 64],
        "batch_sizes": [1, 4],
        "precisions": ["fp32"],
        "num_threads": 1,
        "warmup_iters": 2,
        "measure_iters": 5,
        "randomize_order": True,
        "seed": 42,
    }
    res = run_benchmark_experiment(cfg, database_url=db_url)
    assert res["status"] == "completed"
    assert res["summary"]["completed_configs"] == 6


@pytest.mark.parametrize("model_name", ["mlp", "cnn", "transformer_encoder", "attention_net", "resnet18", "mobilenet_v3_small"])
def test_builtin_models_and_analyzer(model_name: str):
    model, in_shape, meta = build_builtin_model(model_name, batch_size=1)
    analysis = analyze_pytorch_model(model, in_shape, name=model_name, family=meta["family"])
    assert analysis["total_params"] > 0
    assert analysis["layer_count"] > 0
    assert analysis["estimated_flops"] > 0


def test_profiler_and_onnx_safe_analysis(tmp_path: Path):
    import torch

    model, in_shape, meta = build_builtin_model("mlp", batch_size=2, config={"hidden_dim": 64, "input_dim": 32})
    prof = profile_pytorch_model(model, in_shape, name="mlp", device="cpu", warmup_iters=2, measure_iters=4, export_trace=False)
    assert prof["measured_e2e_median_ms"] > 0
    assert len(prof["slowest_layers"]) > 0

    onnx_path = tmp_path / "mlp.onnx"
    torch.onnx.export(model.cpu(), torch.randn(*in_shape), str(onnx_path), opset_version=17, dynamo=False)
    onnx_info = analyze_onnx_model(onnx_path)
    assert onnx_info["source"] == "onnx"
    assert onnx_info["total_params"] == prof["total_params"]


def test_predictor_pipeline_leak_free(tmp_path: Path):
    db_url = f"sqlite:///{tmp_path / 'pred.db'}"
    records = []
    for op in ("linear", "matmul"):
        for d in (32, 33, 64, 65, 96, 128):
            for bs in (1, 8):
                records.append(
                    {
                        "config_hash": f"{op}_{d}_{bs}",
                        "operation": op,
                        "device": "cpu",
                        "backend": "pytorch_eager",
                        "precision": "fp32",
                        "batch_size": bs,
                        "m": 1 if op == "linear" else d,
                        "n": d,
                        "k": d,
                        "contiguous": True,
                        "num_threads": 2,
                        "params_count": d * d,
                        "flops_estimate": float(2 * bs * d * d),
                        "activation_bytes": bs * d * 4,
                        "median_ms": 0.01 + 1e-6 * bs * d * (1.2 if d % 16 else 0.9),
                        "status": "completed",
                    }
                )
    res = train_and_evaluate_predictor(
        records, algorithm="random_forest", persist_to_db=True, database_url=db_url, seed=42
    )
    assert res["training_rows"] == len(records)
    assert res["evaluations"]["grouped_random"]["status"] == "completed"
    assert res["evaluations"]["cross_hardware"]["status"] == "unavailable"
    assert res["single_device_warning"] is True
    import joblib
    art = joblib.load(res["artifact_path"])
    pred = predict_latency(art, records[0])
    assert pred["predicted_latency_ms"] > 0


def test_optimizer_shapes_and_pareto():
    res = search_architecture_candidates(
        "transformer_encoder",
        base_config={"d_model": 64, "num_heads": 4, "ffn_dim": 128, "num_layers": 1, "seq_len": 8},
        batch_size=1,
        budget=4,
        validate_empirically=True,
        warmup_iters=1,
        measure_iters=3,
    )
    assert res["baseline"]["median_ms"] > 0
    assert len(res["candidates"]) >= 1
    for c in res["candidates"]:
        assert c["proposed_config"]["d_model"] % c["proposed_config"]["num_heads"] == 0
    sample_cands = [
        {"effective_latency_ms": 1.0, "params_proposed": 100},
        {"effective_latency_ms": 2.0, "params_proposed": 200},
        {"effective_latency_ms": 0.5, "params_proposed": 300},
    ]
    compute_pareto_frontier(sample_cands)
    assert sample_cands[0]["is_pareto"] is True
    assert sample_cands[1]["is_pareto"] is False
    assert sample_cands[2]["is_pareto"] is True
