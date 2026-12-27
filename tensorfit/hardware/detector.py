"""Hardware and software environment detection without fabricating unavailable fields."""

from __future__ import annotations

import hashlib
import io
import json
import os
import platform
import re
import subprocess
import sys
from contextlib import redirect_stdout
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import psutil

_INTERESTING_FLAGS = (
    "sse", "sse2", "sse4_1", "sse4_2", "avx", "avx2", "fma", "f16c",
    "avx512f", "avx512_bf16", "avx512_vnni", "avx_vnni", "amx_bf16", "amx_int8",
    "neon", "asimd", "dotprod", "sve",
)


@dataclass
class CPUInfo:
    model_name: str | None
    architecture: str
    physical_cores: int | None
    logical_cores: int | None
    instruction_sets: list[str]
    total_ram_bytes: int | None
    available_ram_bytes: int | None
    cache_sizes: dict[str, str]
    pytorch_num_threads: int | None
    pytorch_interop_threads: int | None
    blas_backend: str | None
    max_freq_mhz: float | None = None
    current_freq_mhz: float | None = None


@dataclass
class GPUInfo:
    index: int
    name: str | None
    total_memory_bytes: int | None
    free_memory_bytes: int | None
    cuda_available_in_torch: bool
    compute_capability: str | None
    multiprocessor_count: int | None
    supported_precisions: list[str]
    tensor_core_capable: bool | None
    driver_version: str | None = None
    cuda_driver_version: str | None = None
    temperature_c: float | None = None
    utilization_pct: float | None = None
    power_draw_w: float | None = None
    power_limit_w: float | None = None
    source: str = "unknown"


@dataclass
class SoftwareInfo:
    os_name: str
    os_release: str
    kernel_version: str
    python_version: str
    numpy_version: str
    pytorch_version: str | None
    torchvision_version: str | None
    onnx_version: str | None
    onnxruntime_version: str | None
    onnxruntime_providers: list[str]
    cuda_version: str | None
    cudnn_version: str | None
    triton_version: str | None
    sklearn_version: str | None
    execution_backends: list[str]
    git_commit: str | None
    captured_at_utc: str
    quantized_engines: list[str] = field(default_factory=list)


@dataclass
class EnvironmentSnapshot:
    cpu: CPUInfo
    gpus: list[GPUInfo]
    software: SoftwareInfo
    fingerprint: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _safe_run(cmd: list[str], timeout: float = 5.0) -> str | None:
    try:
        proc = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=timeout,
            check=False,
        )
        if proc.returncode == 0:
            return proc.stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return None
    return None


def _parse_proc_cpuinfo() -> tuple[str | None, list[str]]:
    cpuinfo = Path("/proc/cpuinfo")
    if not cpuinfo.exists():
        return platform.processor() or None, []
    model_name: str | None = None
    flags: set[str] = set()
    try:
        text = cpuinfo.read_text(encoding="utf-8", errors="ignore")
        for line in text.splitlines():
            if model_name is None and ":" in line:
                key, val = line.split(":", 1)
                k = key.strip().lower()
                if k in ("model name", "hardware", "cpu model"):
                    model_name = val.strip() or None
            if line.lower().startswith(("flags", "features")) and ":" in line:
                _, val = line.split(":", 1)
                flags.update(tok.strip().lower() for tok in val.split())
    except OSError:
        return platform.processor() or None, []
    detected = [f for f in _INTERESTING_FLAGS if f in flags]
    return model_name or platform.processor() or None, detected


def _parse_cache_sizes() -> dict[str, str]:
    caches: dict[str, str] = {}
    # Prefer sysfs cache topology
    cache_root = Path("/sys/devices/system/cpu/cpu0/cache")
    if cache_root.exists():
        for idx_dir in sorted(cache_root.glob("index*")):
            try:
                level = (idx_dir / "level").read_text(encoding="utf-8").strip()
                ctype = (idx_dir / "type").read_text(encoding="utf-8").strip()
                size = (idx_dir / "size").read_text(encoding="utf-8").strip()
                key = f"L{level}_{ctype}"
                caches[key] = size
            except OSError:
                continue
    if caches:
        return caches

    out = _safe_run(["lscpu"])
    if out:
        for line in out.splitlines():
            match = re.match(r"^(L[123][di]?\s+cache):\s+(.+)$", line.strip(), re.IGNORECASE)
            if match:
                caches[match.group(1)] = match.group(2).strip()
    return caches


def _detect_blas_backend(torch_mod: Any | None) -> str | None:
    backends: list[str] = []
    # Check NumPy config
    try:
        buf = io.StringIO()
        with redirect_stdout(buf):
            np.show_config(mode="dicts") if hasattr(np, "show_config") else None
        info = np.show_config(mode="dicts") if hasattr(np, "show_config") else None
        if isinstance(info, dict):
            build_deps = info.get("Build Dependencies", {})
            blas = build_deps.get("blas", {})
            if isinstance(blas, dict) and blas.get("name"):
                backends.append(f"numpy:{blas.get('name')}")
    except Exception:
        pass

    if torch_mod is not None:
        try:
            cfg = torch_mod.__config__.show()
            for marker, label in (
                ("MKL", "torch:MKL"),
                ("OpenBLAS", "torch:OpenBLAS"),
                ("BLAS_INFO=open", "torch:OpenBLAS"),
                ("oneDNN", "torch:oneDNN"),
                ("MKLDNN", "torch:oneDNN"),
                ("Accelerate", "torch:Accelerate"),
            ):
                if marker.lower() in cfg.lower() and label not in backends:
                    backends.append(label)
        except Exception:
            pass
    return ", ".join(backends) if backends else None


def _import_optional(name: str) -> Any | None:
    try:
        return __import__(name)
    except Exception:
        return None


def detect_cpu() -> CPUInfo:
    model_name, instruction_sets = _parse_proc_cpuinfo()
    cache_sizes = _parse_cache_sizes()
    vm = psutil.virtual_memory()
    freq = None
    try:
        freq = psutil.cpu_freq()
    except Exception:
        freq = None

    torch_mod = _import_optional("torch")
    pt_threads = int(torch_mod.get_num_threads()) if torch_mod is not None else None
    pt_interop: int | None = None
    if torch_mod is not None:
        try:
            pt_interop = int(torch_mod.get_num_interop_threads())
        except Exception:
            pt_interop = None

    return CPUInfo(
        model_name=model_name,
        architecture=platform.machine() or "unknown",
        physical_cores=psutil.cpu_count(logical=False),
        logical_cores=psutil.cpu_count(logical=True),
        instruction_sets=instruction_sets,
        total_ram_bytes=int(vm.total) if vm else None,
        available_ram_bytes=int(vm.available) if vm else None,
        cache_sizes=cache_sizes,
        pytorch_num_threads=pt_threads,
        pytorch_interop_threads=pt_interop,
        blas_backend=_detect_blas_backend(torch_mod),
        max_freq_mhz=round(float(freq.max), 1) if freq and freq.max else None,
        current_freq_mhz=round(float(freq.current), 1) if freq and freq.current else None,
    )


def _query_nvidia_smi() -> list[dict[str, Any]]:
    query = (
        "index,name,memory.total,memory.free,driver_version,"
        "temperature.gpu,utilization.gpu,power.draw,power.limit"
    )
    out = _safe_run(
        ["nvidia-smi", f"--query-gpu={query}", "--format=csv,noheader,nounits"],
        timeout=5.0,
    )
    if not out:
        return []

    cuda_umd: str | None = None
    header = _safe_run(["nvidia-smi"], timeout=5.0)
    if header:
        match = re.search(r"CUDA(?:\s+UMD)?\s+Version:\s*([0-9.]+)", header)
        if match:
            cuda_umd = match.group(1)

    def _to_float(val: str) -> float | None:
        v = val.strip()
        if not v or v.upper() in ("N/A", "[N/A]", "NOT SUPPORTED"):
            return None
        try:
            return float(v)
        except ValueError:
            return None

    rows: list[dict[str, Any]] = []
    for line in out.splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) < 9:
            continue
        try:
            idx = int(parts[0])
        except ValueError:
            continue
        mem_total_mib = _to_float(parts[2])
        mem_free_mib = _to_float(parts[3])
        rows.append(
            {
                "index": idx,
                "name": parts[1] or None,
                "total_memory_bytes": int(mem_total_mib * 1024 * 1024) if mem_total_mib else None,
                "free_memory_bytes": int(mem_free_mib * 1024 * 1024) if mem_free_mib else None,
                "driver_version": parts[4] or None,
                "cuda_driver_version": cuda_umd,
                "temperature_c": _to_float(parts[5]),
                "utilization_pct": _to_float(parts[6]),
                "power_draw_w": _to_float(parts[7]),
                "power_limit_w": _to_float(parts[8]),
            }
        )
    return rows


def detect_gpus() -> list[GPUInfo]:
    smi_rows = {row["index"]: row for row in _query_nvidia_smi()}
    gpus: list[GPUInfo] = []
    torch_mod = _import_optional("torch")

    if torch_mod is not None and torch_mod.cuda.is_available():
        count = torch_mod.cuda.device_count()
        for idx in range(count):
            props = torch_mod.cuda.get_device_properties(idx)
            major, minor = int(props.major), int(props.minor)
            smi = smi_rows.get(idx, {})
            free_mem: int | None = smi.get("free_memory_bytes")
            total_mem = int(props.total_memory)
            try:
                f_b, t_b = torch_mod.cuda.mem_get_info(idx)
                free_mem, total_mem = int(f_b), int(t_b)
            except Exception:
                pass
            precisions = ["fp32"]
            if major >= 5:
                precisions.append("fp16")
            if major >= 8:
                precisions.append("bf16")
            if major >= 7:
                precisions.append("tf32" if major >= 8 else "fp16_tensor")
            # Remove pseudo-precision tf32 label to keep canonical list clean
            canonical_precisions = [p for p in ("fp32", "fp16", "bf16") if p in precisions]
            gpus.append(
                GPUInfo(
                    index=idx,
                    name=props.name,
                    total_memory_bytes=total_mem,
                    free_memory_bytes=free_mem,
                    cuda_available_in_torch=True,
                    compute_capability=f"{major}.{minor}",
                    multiprocessor_count=int(props.multi_processor_count),
                    supported_precisions=canonical_precisions,
                    tensor_core_capable=(major >= 7),
                    driver_version=smi.get("driver_version"),
                    cuda_driver_version=smi.get("cuda_driver_version"),
                    temperature_c=smi.get("temperature_c"),
                    utilization_pct=smi.get("utilization_pct"),
                    power_draw_w=smi.get("power_draw_w"),
                    power_limit_w=smi.get("power_limit_w"),
                    source="torch.cuda+nvidia-smi" if smi else "torch.cuda",
                )
            )
    else:
        for idx, smi in sorted(smi_rows.items()):
            gpus.append(
                GPUInfo(
                    index=idx,
                    name=smi.get("name"),
                    total_memory_bytes=smi.get("total_memory_bytes"),
                    free_memory_bytes=smi.get("free_memory_bytes"),
                    cuda_available_in_torch=False,
                    compute_capability=None,
                    multiprocessor_count=None,
                    supported_precisions=[],
                    tensor_core_capable=None,
                    driver_version=smi.get("driver_version"),
                    cuda_driver_version=smi.get("cuda_driver_version"),
                    temperature_c=smi.get("temperature_c"),
                    utilization_pct=smi.get("utilization_pct"),
                    power_draw_w=smi.get("power_draw_w"),
                    power_limit_w=smi.get("power_limit_w"),
                    source="nvidia-smi_only",
                )
            )
    return gpus


def _get_git_commit() -> str | None:
    repo_root = Path(__file__).resolve().parent.parent.parent
    return _safe_run(["git", "-C", str(repo_root), "rev-parse", "--short", "HEAD"])


def detect_software() -> SoftwareInfo:
    torch_mod = _import_optional("torch")
    tv_mod = _import_optional("torchvision")
    onnx_mod = _import_optional("onnx")
    ort_mod = _import_optional("onnxruntime")
    triton_mod = _import_optional("triton")
    sk_mod = _import_optional("sklearn")

    ort_providers: list[str] = []
    if ort_mod is not None:
        try:
            ort_providers = list(ort_mod.get_available_providers())
        except Exception:
            ort_providers = []

    cuda_ver: str | None = None
    cudnn_ver: str | None = None
    quant_engines: list[str] = []
    backends: list[str] = ["cpu"]
    if torch_mod is not None:
        backends.append("pytorch_eager")
        if hasattr(torch_mod, "compile"):
            backends.append("torch_compile")
        cuda_ver = getattr(torch_mod.version, "cuda", None)
        if torch_mod.cuda.is_available():
            backends.append("cuda")
            try:
                cv = torch_mod.backends.cudnn.version()
                cudnn_ver = str(cv) if cv is not None else None
            except Exception:
                cudnn_ver = None
        try:
            supported_q = list(torch_mod.backends.quantized.supported_engines)
            quant_engines = [e for e in supported_q if e and e != "none"]
        except Exception:
            quant_engines = []
    if ort_mod is not None:
        backends.append("onnxruntime")
    if triton_mod is not None:
        backends.append("triton")

    return SoftwareInfo(
        os_name=platform.system(),
        os_release=platform.release(),
        kernel_version=platform.version(),
        python_version=sys.version.split()[0],
        numpy_version=np.__version__,
        pytorch_version=getattr(torch_mod, "__version__", None),
        torchvision_version=getattr(tv_mod, "__version__", None),
        onnx_version=getattr(onnx_mod, "__version__", None),
        onnxruntime_version=getattr(ort_mod, "__version__", None),
        onnxruntime_providers=ort_providers,
        cuda_version=cuda_ver,
        cudnn_version=cudnn_ver,
        triton_version=getattr(triton_mod, "__version__", None),
        sklearn_version=getattr(sk_mod, "__version__", None),
        execution_backends=backends,
        git_commit=_get_git_commit(),
        captured_at_utc=datetime.now(UTC).isoformat(),
        quantized_engines=quant_engines,
    )


def capture_environment_snapshot() -> EnvironmentSnapshot:
    cpu = detect_cpu()
    gpus = detect_gpus()
    software = detect_software()

    # Stable hardware+software fingerprint excluding dynamic telemetry
    fp_payload = {
        "cpu_model": cpu.model_name,
        "arch": cpu.architecture,
        "physical_cores": cpu.physical_cores,
        "logical_cores": cpu.logical_cores,
        "gpu_names": [g.name for g in gpus],
        "gpu_cc": [g.compute_capability for g in gpus],
        "python": software.python_version,
        "torch": software.pytorch_version,
        "cuda": software.cuda_version,
        "os": os.name,
    }
    digest = hashlib.sha256(
        json.dumps(fp_payload, sort_keys=True).encode("utf-8")
    ).hexdigest()[:16]
    return EnvironmentSnapshot(cpu=cpu, gpus=gpus, software=software, fingerprint=digest)
