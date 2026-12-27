"""Runtime comparison engine (Experiment I): PyTorch eager vs torch.compile vs ONNX Runtime."""

from __future__ import annotations

import tempfile
import time
from pathlib import Path
from typing import Any

from tensorfit.statistics import summarize_samples


def compare_runtimes(
    model_name: str = "mlp",
    *,
    input_dim: int = 512,
    hidden_dim: int = 512,
    output_dim: int = 128,
    batch_size: int = 16,
    device: str = "cpu",
    warmup_iters: int = 10,
    measure_iters: int = 40,
    seed: int = 42,
) -> dict[str, Any]:
    """Compare eager PyTorch, torch.compile (if available), and ONNX Runtime on identical inputs."""
    import torch

    torch.manual_seed(seed)
    target_device = "cuda" if device == "cuda" and torch.cuda.is_available() else "cpu"

    if model_name == "mlp":
        model = torch.nn.Sequential(
            torch.nn.Linear(input_dim, hidden_dim),
            torch.nn.GELU(),
            torch.nn.Linear(hidden_dim, hidden_dim),
            torch.nn.GELU(),
            torch.nn.Linear(hidden_dim, output_dim),
        ).eval()
        x_cpu = torch.randn(batch_size, input_dim)
    else:
        from tensorfit.models import build_builtin_model

        model, input_shape, _ = build_builtin_model(model_name, batch_size=batch_size)
        model = model.eval()
        x_cpu = torch.randn(*input_shape)

    results: dict[str, Any] = {
        "model": model_name,
        "device": target_device,
        "batch_size": batch_size,
        "input_shape": list(x_cpu.shape),
        "runtimes": [],
    }

    # 1. PyTorch Eager
    x = x_cpu.to(target_device)
    m_dev = model.to(target_device)
    with torch.inference_mode():
        for _ in range(warmup_iters):
            _ = m_dev(x)
        if target_device == "cuda":
            torch.cuda.synchronize()
        eager_samples: list[float] = []
        for _ in range(measure_iters):
            t0 = time.perf_counter_ns()
            ref_out = m_dev(x)
            if target_device == "cuda":
                torch.cuda.synchronize()
            eager_samples.append((time.perf_counter_ns() - t0) / 1e6)
    eager_summary = summarize_samples(eager_samples, batch_size=batch_size, seed=seed)
    results["runtimes"].append(
        {
            "backend": "pytorch_eager",
            "status": "completed",
            "init_or_compile_ms": 0.0,
            "summary": eager_summary.to_dict(),
            "max_abs_err_vs_eager": 0.0,
        }
    )

    # 2. torch.compile (separate compile overhead from steady-state)
    try:
        if not hasattr(torch, "compile"):
            raise RuntimeError("torch.compile not available in this PyTorch build")
        t_c0 = time.perf_counter_ns()
        compiled = torch.compile(m_dev)
        with torch.inference_mode():
            c_out = compiled(x)
            if target_device == "cuda":
                torch.cuda.synchronize()
        compile_ms = (time.perf_counter_ns() - t_c0) / 1e6
        with torch.inference_mode():
            for _ in range(max(3, warmup_iters // 2)):
                _ = compiled(x)
            if target_device == "cuda":
                torch.cuda.synchronize()
            comp_samples: list[float] = []
            for _ in range(measure_iters):
                t0 = time.perf_counter_ns()
                c_out = compiled(x)
                if target_device == "cuda":
                    torch.cuda.synchronize()
                comp_samples.append((time.perf_counter_ns() - t0) / 1e6)
        err = float((c_out.detach().cpu() - ref_out.detach().cpu()).abs().max().item())
        results["runtimes"].append(
            {
                "backend": "torch_compile",
                "status": "completed",
                "init_or_compile_ms": compile_ms,
                "summary": summarize_samples(comp_samples, batch_size=batch_size, seed=seed).to_dict(),
                "max_abs_err_vs_eager": err,
            }
        )
    except Exception as exc:
        results["runtimes"].append(
            {
                "backend": "torch_compile",
                "status": "skipped",
                "reason": f"{exc.__class__.__name__}: {exc}",
            }
        )

    # 3. ONNX Runtime
    try:
        import onnxruntime as ort

        providers = (
            ["CUDAExecutionProvider", "CPUExecutionProvider"]
            if target_device == "cuda" and "CUDAExecutionProvider" in ort.get_available_providers()
            else ["CPUExecutionProvider"]
        )
        with tempfile.TemporaryDirectory() as tmp:
            onnx_path = Path(tmp) / "model.onnx"
            t_exp0 = time.perf_counter_ns()
            torch.onnx.export(
                model.cpu(),
                x_cpu,
                str(onnx_path),
                input_names=["input"],
                output_names=["output"],
                opset_version=17,
                dynamo=False,
            )
            sess = ort.InferenceSession(str(onnx_path), providers=providers)
            init_ms = (time.perf_counter_ns() - t_exp0) / 1e6
            np_x = x_cpu.numpy()
            for _ in range(warmup_iters):
                _ = sess.run(None, {"input": np_x})
            ort_samples: list[float] = []
            ort_out = None
            for _ in range(measure_iters):
                t0 = time.perf_counter_ns()
                ort_out = sess.run(None, {"input": np_x})[0]
                ort_samples.append((time.perf_counter_ns() - t0) / 1e6)
            err = float(abs(ort_out - ref_out.detach().cpu().numpy()).max())
            results["runtimes"].append(
                {
                    "backend": "onnxruntime",
                    "providers": sess.get_providers(),
                    "status": "completed",
                    "init_or_compile_ms": init_ms,
                    "summary": summarize_samples(ort_samples, batch_size=batch_size, seed=seed).to_dict(),
                    "max_abs_err_vs_eager": err,
                }
            )
    except Exception as exc:
        results["runtimes"].append(
            {
                "backend": "onnxruntime",
                "status": "skipped",
                "reason": f"{exc.__class__.__name__}: {exc}",
            }
        )

    return results
