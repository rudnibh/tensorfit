"""Core PyTorch benchmarking engine for CPU and optional CUDA hardware."""

from __future__ import annotations

import copy
import gc
import json
import os
import random
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from typing import Any

import numpy as np
import psutil

from tensorfit.config import get_settings
from tensorfit.hardware import capture_environment_snapshot
from tensorfit.persistence import (
    BenchmarkConfiguration,
    BenchmarkResult,
    Experiment,
    TimingSample,
    canonical_hash,
    get_db_manager,
    record_environment_snapshot,
)
from tensorfit.statistics import detect_inversions, summarize_samples


class BenchmarkExecutionError(RuntimeError):
    """Raised when a benchmark encounters an unrecoverable runtime failure."""


@dataclass
class BenchmarkSpec:
    operation: str
    device: str
    precision: str
    batch_size: int
    m: int
    n: int
    k: int
    contiguous: bool = True
    num_threads: int = 1
    warmup_iters: int = 10
    measure_iters: int = 30
    backend: str = "pytorch_eager"
    extra_params: dict[str, Any] = field(default_factory=dict)

    @property
    def config_hash(self) -> str:
        return canonical_hash(
            {
                "operation": self.operation,
                "device": self.device,
                "backend": self.backend,
                "precision": self.precision,
                "batch_size": self.batch_size,
                "m": self.m,
                "n": self.n,
                "k": self.k,
                "contiguous": self.contiguous,
                "num_threads": self.num_threads,
                "extra_params": self.extra_params,
            }
        )


@dataclass
class SingleBenchmarkOutput:
    spec: BenchmarkSpec
    status: str
    skip_reason: str | None = None
    samples_ms: list[float] = field(default_factory=list)
    kernel_samples_ms: list[float] = field(default_factory=list)
    summary: dict[str, Any] = field(default_factory=dict)
    params_count: int | None = None
    flops_estimate: float | None = None
    activation_bytes: int | None = None
    memory_delta_bytes: int | None = None
    peak_memory_bytes: int | None = None
    kernel_median_ms: float | None = None
    h2d_transfer_ms: float | None = None
    compile_time_ms: float | None = None
    numerical_max_abs_err: float | None = None
    numerical_verified: bool | None = None
    input_strides: list[int] = field(default_factory=list)
    output_shape: list[int] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["config_hash"] = self.spec.config_hash
        return d


def _dtype_bytes(precision: str) -> int:
    return {"fp32": 4, "fp16": 2, "bf16": 2, "int8": 1}.get(precision, 4)


def _get_torch_dtype(torch_mod: Any, precision: str) -> Any:
    mapping = {
        "fp32": torch_mod.float32,
        "fp16": torch_mod.float16,
        "bf16": torch_mod.bfloat16,
    }
    if precision not in mapping:
        raise ValueError(f"No floating dtype for precision '{precision}'")
    return mapping[precision]


def check_capability(spec: BenchmarkSpec, torch_mod: Any) -> str | None:
    """Return a skip reason if unsupported on this hardware/software, else None."""
    valid_ops = {"matmul", "bmm", "linear", "conv2d", "attention", "quantized_linear"}
    if spec.operation not in valid_ops:
        return f"Unsupported operation '{spec.operation}'"
    if spec.precision not in {"fp32", "fp16", "bf16", "int8"}:
        return f"Unsupported precision '{spec.precision}'"
    if spec.device not in {"cpu", "cuda"}:
        return f"Unsupported device '{spec.device}'"
    if spec.device == "cuda" and not torch_mod.cuda.is_available():
        return "CUDA is not available in the installed PyTorch runtime"

    if spec.precision == "int8":
        if spec.operation not in {"quantized_linear", "linear"}:
            return "INT8 dynamic quantization is only enabled for linear/quantized_linear operators"
        if spec.device != "cpu":
            return "PyTorch dynamic INT8 linear quantization in TensorFit runs on CPU backends only"
        engines = [e for e in torch_mod.backends.quantized.supported_engines if e and e != "none"]
        if not engines:
            return "No PyTorch quantized engine (fbgemm/x86/qnnpack) is compiled in"
        return None

    if spec.operation == "quantized_linear" and spec.precision != "int8":
        return "quantized_linear requires precision='int8'"

    if spec.device == "cpu" and spec.precision == "fp16" and spec.operation == "conv2d":
        # Verify small probe works cleanly and fast enough; avoid unsupported kernels
        try:
            x = torch_mod.randn(1, 4, 8, 8, dtype=torch_mod.float16)
            w = torch_mod.randn(4, 4, 3, 3, dtype=torch_mod.float16)
            torch_mod.nn.functional.conv2d(x, w, padding=1)
        except Exception as exc:
            return f"CPU FP16 conv2d not supported: {exc}"

    if spec.device == "cuda" and spec.precision == "bf16" and not torch_mod.cuda.is_bf16_supported():
        return "Detected CUDA device does not support BF16"

    if spec.operation == "attention":
        num_heads = int(spec.extra_params.get("num_heads", _pick_heads(spec.n)))
        if spec.n % num_heads != 0:
            return f"Attention embed_dim ({spec.n}) must be divisible by num_heads ({num_heads})"

    return None


def _pick_heads(dim: int) -> int:
    for h in (8, 4, 2, 1):
        if dim % h == 0 and dim >= h:
            return h
    return 1


def _estimate_op_complexity(spec: BenchmarkSpec) -> tuple[int, float, int]:
    """Return (params_count, flops_estimate, activation_bytes)."""
    b, m, n, k = spec.batch_size, spec.m, spec.n, spec.k
    bpe = _dtype_bytes(spec.precision)
    if spec.operation == "matmul":
        # (b*m, k) @ (k, n) -> no learnable module params (weight operand = k*n)
        params = k * n
        flops = float(2 * b * m * n * k)
        act_bytes = int((b * m * k + k * n + b * m * n) * bpe)
    elif spec.operation == "bmm":
        params = 0
        flops = float(2 * b * m * n * k)
        act_bytes = int((b * m * k + b * k * n + b * m * n) * bpe)
    elif spec.operation in {"linear", "quantized_linear"}:
        # input (b, k) -> weight (n, k) + bias (n)
        params = k * n + n
        flops = float(2 * b * k * n + b * n)
        act_bytes = int((b * k + b * n + params) * bpe)
    elif spec.operation == "conv2d":
        kh = int(spec.extra_params.get("kernel_size", 3))
        h = int(spec.extra_params.get("height", 32))
        w = int(spec.extra_params.get("width", 32))
        c_in = int(spec.extra_params.get("in_channels", k))
        c_out = int(spec.extra_params.get("out_channels", n))
        params = c_out * c_in * kh * kh + c_out
        flops = float(2 * b * c_out * h * w * c_in * kh * kh)
        act_bytes = int((b * c_in * h * w + b * c_out * h * w + params) * bpe)
    elif spec.operation == "attention":
        # Self-attention with seq_len=m, embed_dim=n (QKV projections + QK^T + AV + out proj)
        seq = m
        d = n
        params = 4 * d * d + 4 * d
        proj_flops = 4.0 * 2 * b * seq * d * d
        attn_flops = 2.0 * 2 * b * seq * seq * d
        flops = proj_flops + attn_flops
        act_bytes = int((b * seq * d * 5 + params) * bpe)
    else:
        params, flops, act_bytes = 0, 0.0, 0
    return params, flops, act_bytes


def _make_non_contiguous(tensor: Any) -> Any:
    """Create a genuinely non-contiguous view with identical logical shape."""
    if tensor.ndim == 2:
        return tensor.transpose(0, 1).contiguous().transpose(0, 1)
    if tensor.ndim == 3:
        return tensor.transpose(1, 2).contiguous().transpose(1, 2)
    if tensor.ndim == 4:
        return tensor.permute(0, 2, 3, 1).contiguous().permute(0, 3, 1, 2)
    return tensor


def _build_workload(spec: BenchmarkSpec, torch_mod: Any, seed: int) -> tuple[Callable[[], Any], Callable[[], Any], list[int], float | None]:
    """Construct callable runner, reference checker, input strides, and optional H2D time (ms)."""
    torch_mod.manual_seed(seed)
    device = torch_mod.device(spec.device)
    is_int8 = spec.precision == "int8" or spec.operation == "quantized_linear"
    dtype = torch_mod.float32 if is_int8 else _get_torch_dtype(torch_mod, spec.precision)
    b, m, n, k = spec.batch_size, spec.m, spec.n, spec.k
    h2d_ms: float | None = None

    def _to_device(t_cpu: Any) -> Any:
        nonlocal h2d_ms
        if spec.device == "cuda":
            torch_mod.cuda.synchronize()
            t0 = time.perf_counter_ns()
            t_gpu = t_cpu.to(device=device, dtype=dtype, non_blocking=False)
            torch_mod.cuda.synchronize()
            h2d_ms = (h2d_ms or 0.0) + (time.perf_counter_ns() - t0) / 1e6
            return t_gpu
        return t_cpu.to(dtype=dtype)

    if spec.operation == "matmul":
        a_cpu = torch_mod.randn(b * m, k, dtype=torch_mod.float32) * 0.1
        b_cpu = torch_mod.randn(k, n, dtype=torch_mod.float32) * 0.1
        a = _to_device(a_cpu)
        w = _to_device(b_cpu)
        if not spec.contiguous:
            a = _make_non_contiguous(a)
            w = _make_non_contiguous(w)
        strides = list(a.stride())

        def run_fn() -> Any:
            return torch_mod.matmul(a, w)

        def ref_fn() -> Any:
            return torch_mod.matmul(a_cpu.double(), b_cpu.double()).float()

        return run_fn, ref_fn, strides, h2d_ms

    if spec.operation == "bmm":
        a_cpu = torch_mod.randn(b, m, k, dtype=torch_mod.float32) * 0.1
        b_cpu = torch_mod.randn(b, k, n, dtype=torch_mod.float32) * 0.1
        a = _to_device(a_cpu)
        w = _to_device(b_cpu)
        if not spec.contiguous:
            a = _make_non_contiguous(a)
            w = _make_non_contiguous(w)
        strides = list(a.stride())

        def run_fn() -> Any:
            return torch_mod.bmm(a, w)

        def ref_fn() -> Any:
            return torch_mod.bmm(a_cpu.double(), b_cpu.double()).float()

        return run_fn, ref_fn, strides, h2d_ms

    if spec.operation in {"linear", "quantized_linear"}:
        x_cpu = torch_mod.randn(b, k, dtype=torch_mod.float32) * 0.1
        layer_fp32 = torch_mod.nn.Linear(k, n).eval()
        if is_int8:
            engines = [e for e in torch_mod.backends.quantized.supported_engines if e and e != "none"]
            preferred = "x86" if "x86" in engines else ("fbgemm" if "fbgemm" in engines else engines[0])
            torch_mod.backends.quantized.engine = preferred
            mod = torch_mod.ao.quantization.quantize_dynamic(
                layer_fp32, {torch_mod.nn.Linear}, dtype=torch_mod.qint8
            )
            x = x_cpu
        else:
            mod = copy.deepcopy(layer_fp32).to(device=device, dtype=dtype)
            x = _to_device(x_cpu)
        if not spec.contiguous:
            x = _make_non_contiguous(x)
        strides = list(x.stride())

        def run_fn() -> Any:
            return mod(x)

        def ref_fn() -> Any:
            return torch_mod.nn.functional.linear(
                x_cpu.double(),
                layer_fp32.weight.detach().double(),
                layer_fp32.bias.detach().double() if layer_fp32.bias is not None else None,
            ).float()

        return run_fn, ref_fn, strides, h2d_ms

    if spec.operation == "conv2d":
        kh = int(spec.extra_params.get("kernel_size", 3))
        h = int(spec.extra_params.get("height", 32))
        w_sz = int(spec.extra_params.get("width", 32))
        c_in = int(spec.extra_params.get("in_channels", k))
        c_out = int(spec.extra_params.get("out_channels", n))
        x_cpu = torch_mod.randn(b, c_in, h, w_sz, dtype=torch_mod.float32) * 0.1
        conv_fp32 = torch_mod.nn.Conv2d(c_in, c_out, kernel_size=kh, padding=kh // 2).eval()
        conv = copy.deepcopy(conv_fp32).to(device=device, dtype=dtype)
        x = _to_device(x_cpu)
        if not spec.contiguous:
            x = _make_non_contiguous(x)
        strides = list(x.stride())

        def run_fn() -> Any:
            return conv(x)

        def ref_fn() -> Any:
            return conv_fp32(x_cpu)

        return run_fn, ref_fn, strides, h2d_ms

    # Attention (self-attention via QKV projections + scaled_dot_product_attention)
    seq = m
    d = n
    num_heads = int(spec.extra_params.get("num_heads", _pick_heads(d)))
    head_dim = d // num_heads
    x_cpu = torch_mod.randn(b, seq, d, dtype=torch_mod.float32) * 0.1
    qkv_fp32 = torch_mod.nn.Linear(d, 3 * d).eval()
    out_fp32 = torch_mod.nn.Linear(d, d).eval()
    qkv = copy.deepcopy(qkv_fp32).to(device=device, dtype=dtype)
    out_proj = copy.deepcopy(out_fp32).to(device=device, dtype=dtype)
    x = _to_device(x_cpu)
    if not spec.contiguous:
        x = _make_non_contiguous(x)
    strides = list(x.stride())

    def _attn_impl(inp: Any, qkv_layer: Any, o_layer: Any) -> Any:
        qkv_t = qkv_layer(inp).view(b, seq, 3, num_heads, head_dim).permute(2, 0, 3, 1, 4)
        q, k_t, v = qkv_t[0], qkv_t[1], qkv_t[2]
        ctx = torch_mod.nn.functional.scaled_dot_product_attention(q, k_t, v)
        return o_layer(ctx.transpose(1, 2).contiguous().view(b, seq, d))

    def run_fn() -> Any:
        return _attn_impl(x, qkv, out_proj)

    def ref_fn() -> Any:
        return _attn_impl(x_cpu, qkv_fp32, out_fp32)

    return run_fn, ref_fn, strides, h2d_ms


def _tolerance_for_precision(precision: str, operation: str) -> float:
    if precision == "int8" or operation == "quantized_linear":
        return 0.5  # Quantization introduces expected rounding error
    if precision == "bf16":
        return 0.08
    if precision == "fp16":
        return 0.03
    return 1e-3


def run_single_benchmark(
    spec: BenchmarkSpec,
    *,
    seed: int = 42,
    verify_numerics: bool = True,
) -> SingleBenchmarkOutput:
    """Measure one configuration with proper warmup, sync, and raw timing capture."""
    import torch

    skip_reason = check_capability(spec, torch)
    if skip_reason is not None:
        return SingleBenchmarkOutput(spec=spec, status="skipped", skip_reason=skip_reason)

    if spec.device == "cpu":
        prev_threads = torch.get_num_threads()
        torch.set_num_threads(max(1, int(spec.num_threads)))
    else:
        prev_threads = torch.get_num_threads()

    proc = psutil.Process(os.getpid())
    params_count, flops_est, act_bytes = _estimate_op_complexity(spec)
    rss_before = int(proc.memory_info().rss)
    peak_mem: int | None = None
    compile_time_ms: float | None = None

    try:
        run_fn, ref_fn, input_strides, h2d_ms = _build_workload(spec, torch, seed)

        if spec.backend == "torch_compile":
            if not hasattr(torch, "compile"):
                return SingleBenchmarkOutput(
                    spec=spec, status="skipped", skip_reason="torch.compile unavailable"
                )
            t_c0 = time.perf_counter_ns()
            compiled_fn = torch.compile(run_fn)
            with torch.inference_mode():
                _ = compiled_fn()
                if spec.device == "cuda":
                    torch.cuda.synchronize()
            compile_time_ms = (time.perf_counter_ns() - t_c0) / 1e6
            run_fn = compiled_fn

        if spec.device == "cuda":
            torch.cuda.reset_peak_memory_stats()

        with torch.inference_mode():
            # Warmup
            for _ in range(max(1, spec.warmup_iters)):
                _ = run_fn()
            if spec.device == "cuda":
                torch.cuda.synchronize()

            samples_ms: list[float] = []
            kernel_samples_ms: list[float] = []
            out: Any = None
            if spec.device == "cuda":
                for _ in range(max(1, spec.measure_iters)):
                    start_ev = torch.cuda.Event(enable_timing=True)
                    end_ev = torch.cuda.Event(enable_timing=True)
                    t0 = time.perf_counter_ns()
                    start_ev.record()
                    out = run_fn()
                    end_ev.record()
                    torch.cuda.synchronize()
                    t1 = time.perf_counter_ns()
                    kernel_samples_ms.append(float(start_ev.elapsed_time(end_ev)))
                    samples_ms.append((t1 - t0) / 1e6)
                peak_mem = int(torch.cuda.max_memory_allocated())
            else:
                for _ in range(max(1, spec.measure_iters)):
                    t0 = time.perf_counter_ns()
                    out = run_fn()
                    t1 = time.perf_counter_ns()
                    samples_ms.append((t1 - t0) / 1e6)

        rss_after = int(proc.memory_info().rss)
        mem_delta = max(0, rss_after - rss_before)
        output_shape = list(out.shape) if out is not None and hasattr(out, "shape") else []

        num_err: float | None = None
        num_ok: bool | None = None
        if verify_numerics and out is not None:
            with torch.inference_mode():
                ref = ref_fn()
                diff = (out.detach().cpu().float() - ref.detach().cpu().float()).abs().max().item()
                num_err = float(diff)
                num_ok = bool(num_err <= _tolerance_for_precision(spec.precision, spec.operation))

        summary = summarize_samples(
            samples_ms,
            flops=flops_est,
            bytes_moved=float(act_bytes) if act_bytes > 0 else None,
            batch_size=spec.batch_size,
            seed=seed,
        )
        kernel_median = float(np.median(kernel_samples_ms)) if kernel_samples_ms else None

        return SingleBenchmarkOutput(
            spec=spec,
            status="completed",
            samples_ms=samples_ms,
            kernel_samples_ms=kernel_samples_ms,
            summary=summary.to_dict(),
            params_count=params_count,
            flops_estimate=flops_est,
            activation_bytes=act_bytes,
            memory_delta_bytes=mem_delta,
            peak_memory_bytes=peak_mem,
            kernel_median_ms=kernel_median,
            h2d_transfer_ms=h2d_ms,
            compile_time_ms=compile_time_ms,
            numerical_max_abs_err=num_err,
            numerical_verified=num_ok,
            input_strides=input_strides,
            output_shape=output_shape,
        )
    except Exception as exc:
        return SingleBenchmarkOutput(
            spec=spec,
            status="error",
            skip_reason=f"{exc.__class__.__name__}: {exc}",
        )
    finally:
        if spec.device == "cpu":
            torch.set_num_threads(prev_threads)
        if spec.device == "cuda":
            torch.cuda.empty_cache()
        gc.collect()


def expand_sweep_specs(config: dict[str, Any]) -> list[BenchmarkSpec]:
    """Expand a declarative benchmark configuration dict into concrete BenchmarkSpecs."""
    import torch

    default_device = "cuda" if torch.cuda.is_available() else "cpu"
    devices = config.get("devices") or [config.get("device") or default_device]
    operations = config.get("operations") or [config.get("operation") or "linear"]
    dimensions = config.get("dimensions") or [64, 128, 256, 512]
    batch_sizes = config.get("batch_sizes") or [1, 16]
    precisions = config.get("precisions") or ["fp32"]
    contiguous_modes = config.get("contiguous_modes")
    if contiguous_modes is None:
        contiguous_modes = [True]
    num_threads = int(config.get("num_threads") or min(4, os.cpu_count() or 1))
    warmup_iters = int(config.get("warmup_iters", 10))
    measure_iters = int(config.get("measure_iters", 30))
    backend = str(config.get("backend", "pytorch_eager"))

    specs: list[BenchmarkSpec] = []
    # Explicit M/N/K triples override square dimension sweep
    explicit_shapes = config.get("shapes")
    for device in devices:
        for op in operations:
            for prec in precisions:
                for bs in batch_sizes:
                    for contig in contiguous_modes:
                        if explicit_shapes:
                            for shape in explicit_shapes:
                                specs.append(
                                    BenchmarkSpec(
                                        operation=op,
                                        device=device,
                                        precision=prec,
                                        batch_size=int(bs),
                                        m=int(shape["m"]),
                                        n=int(shape["n"]),
                                        k=int(shape["k"]),
                                        contiguous=bool(contig),
                                        num_threads=num_threads,
                                        warmup_iters=warmup_iters,
                                        measure_iters=measure_iters,
                                        backend=backend,
                                        extra_params=dict(shape.get("extra_params", {})),
                                    )
                                )
                        else:
                            for d in dimensions:
                                d_int = int(d)
                                if op == "attention":
                                    m_val, n_val, k_val = int(config.get("seq_len", 64)), d_int, d_int
                                elif op == "conv2d":
                                    m_val, n_val, k_val = int(config.get("image_size", 16)), d_int, min(d_int, 64)
                                else:
                                    m_val, n_val, k_val = 1 if op in {"linear", "quantized_linear"} else d_int, d_int, d_int
                                extra = {}
                                if op == "conv2d":
                                    extra = {
                                        "kernel_size": int(config.get("kernel_size", 3)),
                                        "height": int(config.get("image_size", 16)),
                                        "width": int(config.get("image_size", 16)),
                                        "in_channels": k_val,
                                        "out_channels": n_val,
                                    }
                                specs.append(
                                    BenchmarkSpec(
                                        operation=op,
                                        device=device,
                                        precision=prec,
                                        batch_size=int(bs),
                                        m=m_val,
                                        n=n_val,
                                        k=k_val,
                                        contiguous=bool(contig),
                                        num_threads=num_threads,
                                        warmup_iters=warmup_iters,
                                        measure_iters=measure_iters,
                                        backend=backend,
                                        extra_params=extra,
                                    )
                                )

    if config.get("randomize_order", True):
        seed = int(config.get("seed", 42))
        rng = random.Random(seed)
        rng.shuffle(specs)
    return specs


def run_benchmark_experiment(
    config: dict[str, Any],
    *,
    experiment_id: int | None = None,
    database_url: str | None = None,
    on_progress: Callable[[dict[str, Any]], None] | None = None,
    should_cancel: Callable[[], bool] | None = None,
) -> dict[str, Any]:
    """Execute a full sweep, persist every sample to DB, compute inversions & summary."""
    settings = get_settings()
    db = get_db_manager(database_url)
    specs = expand_sweep_specs(config)
    seed = int(config.get("seed", settings.default_seed))
    verify_numerics = bool(config.get("verify_numerics", True))
    cfg_hash = canonical_hash(config)

    with db.session() as sess:
        hw_row, sw_row, snap = record_environment_snapshot(sess, capture_environment_snapshot())
        if experiment_id is None:
            exp = Experiment(
                name=str(config.get("name", "Benchmark Sweep")),
                experiment_type=str(config.get("experiment_type", "benchmark")),
                preset=config.get("preset"),
                description=config.get("description"),
                hypothesis=config.get("hypothesis"),
                status="running",
                progress=0.0,
                completed_configs=0,
                total_configs=len(specs),
                seed=seed,
                config_hash=cfg_hash,
                config_json=config,
                git_commit=snap.software.git_commit,
                hardware_profile_id=hw_row.id,
                software_env_id=sw_row.id,
                started_at=datetime.now(UTC),
            )
            sess.add(exp)
            sess.flush()
            experiment_id = exp.id
        else:
            exp = sess.get(Experiment, experiment_id)
            if exp is None:
                raise ValueError(f"Experiment {experiment_id} not found")
            exp.status = "running"
            exp.total_configs = len(specs)
            exp.completed_configs = 0
            exp.progress = 0.0
            exp.started_at = datetime.now(UTC)
            exp.hardware_profile_id = hw_row.id
            exp.software_env_id = sw_row.id

    records_for_inversions: list[dict[str, Any]] = []
    completed_count = 0
    skipped_count = 0
    error_count = 0
    cancelled = False

    raw_dir = settings.artifacts_dir / f"exp_{experiment_id}"
    raw_dir.mkdir(parents=True, exist_ok=True)

    for idx, spec in enumerate(specs, start=1):
        if should_cancel is not None and should_cancel():
            cancelled = True
            break
        with db.session() as sess:
            exp_chk = sess.get(Experiment, experiment_id)
            if exp_chk is not None and exp_chk.cancel_requested:
                cancelled = True
                break

        out = run_single_benchmark(spec, seed=seed + idx, verify_numerics=verify_numerics)
        if out.status == "completed":
            completed_count += 1
        elif out.status == "skipped":
            skipped_count += 1
        else:
            error_count += 1

        raw_path: str | None = None
        if out.samples_ms:
            sample_file = raw_dir / f"{idx:04d}_{spec.config_hash}.json"
            sample_file.write_text(
                json.dumps(
                    {
                        "config_hash": spec.config_hash,
                        "samples_ms": out.samples_ms,
                        "kernel_samples_ms": out.kernel_samples_ms,
                    }
                ),
                encoding="utf-8",
            )
            raw_path = str(sample_file)

        with db.session() as sess:
            cfg_row = BenchmarkConfiguration(
                experiment_id=experiment_id,
                config_hash=spec.config_hash,
                operation=spec.operation,
                device=spec.device,
                backend=spec.backend,
                precision=spec.precision,
                batch_size=spec.batch_size,
                m=spec.m,
                n=spec.n,
                k=spec.k,
                contiguous=spec.contiguous,
                num_threads=spec.num_threads,
                warmup_iters=spec.warmup_iters,
                measure_iters=spec.measure_iters,
                extra_params=spec.extra_params,
            )
            sess.add(cfg_row)
            sess.flush()

            s = out.summary
            res_row = BenchmarkResult(
                configuration_id=cfg_row.id,
                status=out.status,
                skip_reason=out.skip_reason,
                mean_ms=s.get("mean_ms"),
                median_ms=s.get("median_ms"),
                min_ms=s.get("min_ms"),
                max_ms=s.get("max_ms"),
                p95_ms=s.get("p95_ms"),
                p99_ms=s.get("p99_ms"),
                std_ms=s.get("std_ms"),
                iqr_ms=s.get("iqr_ms"),
                ci95_low_ms=s.get("ci95_low_ms"),
                ci95_high_ms=s.get("ci95_high_ms"),
                throughput_per_s=s.get("throughput_per_s"),
                effective_gflops=s.get("effective_gflops"),
                params_count=out.params_count,
                flops_estimate=out.flops_estimate,
                activation_bytes=out.activation_bytes,
                arithmetic_intensity=s.get("arithmetic_intensity"),
                memory_delta_bytes=out.memory_delta_bytes,
                peak_memory_bytes=out.peak_memory_bytes,
                kernel_median_ms=out.kernel_median_ms,
                h2d_transfer_ms=out.h2d_transfer_ms,
                compile_time_ms=out.compile_time_ms,
                numerical_max_abs_err=out.numerical_max_abs_err,
                numerical_verified=out.numerical_verified,
                input_strides=out.input_strides,
                output_shape=out.output_shape,
                raw_samples_path=raw_path,
            )
            sess.add(res_row)
            sess.flush()

            if out.samples_ms:
                sess.bulk_save_objects(
                    [
                        TimingSample(
                            result_id=res_row.id,
                            sample_index=s_idx,
                            latency_ms=val,
                            sample_kind="end_to_end",
                        )
                        for s_idx, val in enumerate(out.samples_ms)
                    ]
                )

            exp_row = sess.get(Experiment, experiment_id)
            if exp_row is not None:
                exp_row.completed_configs = idx
                exp_row.progress = idx / max(len(specs), 1)

        if out.status == "completed":
            records_for_inversions.append(
                {
                    "config_hash": spec.config_hash,
                    "device": spec.device,
                    "operation": spec.operation,
                    "precision": spec.precision,
                    "batch_size": spec.batch_size,
                    "contiguous": spec.contiguous,
                    "num_threads": spec.num_threads,
                    "backend": spec.backend,
                    "dim": spec.n,
                    "params": out.params_count,
                    "flops": out.flops_estimate,
                    "median_ms": out.summary.get("median_ms"),
                    "ci95_low_ms": out.summary.get("ci95_low_ms"),
                    "ci95_high_ms": out.summary.get("ci95_high_ms"),
                    "status": "completed",
                }
            )

        if on_progress is not None:
            on_progress(
                {
                    "experiment_id": experiment_id,
                    "completed": idx,
                    "total": len(specs),
                    "progress": idx / max(len(specs), 1),
                    "last_spec": {
                        "operation": spec.operation,
                        "device": spec.device,
                        "precision": spec.precision,
                        "batch_size": spec.batch_size,
                        "m": spec.m,
                        "n": spec.n,
                        "k": spec.k,
                        "contiguous": spec.contiguous,
                    },
                    "last_status": out.status,
                    "last_median_ms": out.summary.get("median_ms"),
                    "skip_reason": out.skip_reason,
                }
            )

    inversions = detect_inversions(records_for_inversions, min_speedup=1.01)
    ci_sep_inversions = [inv for inv in inversions if inv.ci_separated]
    summary_payload: dict[str, Any] = {
        "total_configs": len(specs),
        "completed_configs": completed_count,
        "skipped_configs": skipped_count,
        "error_configs": error_count,
        "inversions_count": len(inversions),
        "inversions_ci_separated": len(ci_sep_inversions),
        "max_inversion_speedup": inversions[0].latency_speedup if inversions else None,
        "top_inversions": [inv.to_dict() for inv in inversions[:25]],
    }

    final_status = "cancelled" if cancelled else ("completed" if completed_count > 0 or skipped_count > 0 else "failed")
    with db.session() as sess:
        exp_row = sess.get(Experiment, experiment_id)
        if exp_row is not None:
            exp_row.status = final_status
            exp_row.summary_json = summary_payload
            exp_row.completed_at = datetime.now(UTC)
            if not cancelled:
                exp_row.progress = 1.0

    return {
        "experiment_id": experiment_id,
        "status": final_status,
        "summary": summary_payload,
    }
