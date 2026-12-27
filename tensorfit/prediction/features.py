"""Leak-free feature engineering for operator and layer latency prediction."""

from __future__ import annotations

import json
import math
from typing import Any

import numpy as np
import pandas as pd

FEATURE_GROUPS: dict[str, list[str]] = {
    "shape": ["batch_size", "m", "n", "k", "log_m", "log_n", "log_k", "aspect_mn", "aspect_nk"],
    "complexity": ["params_count", "log_params", "flops_estimate", "log_flops", "activation_bytes", "log_activation_bytes", "arithmetic_intensity"],
    "alignment": [
        "n_mod8", "n_mod16", "n_mod32", "n_mod64", "n_mod128",
        "k_mod8", "k_mod16", "k_mod32", "k_mod64",
        "m_is_mult8", "n_is_mult8", "n_is_mult16", "n_is_mult32", "n_is_mult64", "n_is_mult128",
        "k_is_mult16", "k_is_mult64", "pad_waste_16_n", "pad_waste_64_n", "tail_fraction_8_n",
        "row_bytes_mult64", "row_bytes_mult32",
    ],
    "layout": ["contiguous", "stride_0", "stride_1", "stride_ratio"],
    "hardware": ["is_cuda", "cpu_physical_cores", "cpu_logical_cores", "num_threads", "l1d_kb", "l2_kb", "l3_kb"],
    "precision": ["prec_fp32", "prec_fp16", "prec_bf16", "prec_int8", "dtype_bytes"],
    "operator": ["op_matmul", "op_bmm", "op_linear", "op_conv2d", "op_attention", "op_quantized_linear"],
    "backend": ["backend_eager", "backend_compile", "backend_ort"],
}

ALL_FEATURE_COLUMNS: list[str] = [col for cols in FEATURE_GROUPS.values() for col in cols]


def _parse_kb(val: Any, default: float = 0.0) -> float:
    if val is None:
        return default
    if isinstance(val, (int, float)):
        return float(val)
    s = str(val).strip().lower()
    try:
        if "mib" in s or s.endswith("m"):
            num = float(s.replace("mib", "").replace("m", "").strip())
            return num * 1024.0
        if "kib" in s or s.endswith("k"):
            num = float(s.replace("kib", "").replace("k", "").strip())
            return num
        return float(s)
    except ValueError:
        return default


def extract_feature_row(rec: dict[str, Any]) -> dict[str, float]:
    """Extract numeric ML features from a benchmark record dictionary."""
    b = float(rec.get("batch_size") or 1)
    m = float(rec.get("m") or 1)
    n = float(rec.get("n") or 1)
    k = float(rec.get("k") or 1)
    prec = str(rec.get("precision") or "fp32").lower()
    op = str(rec.get("operation") or rec.get("layer_type") or "linear").lower()
    dev = str(rec.get("device") or "cpu").lower()
    backend = str(rec.get("backend") or "pytorch_eager").lower()
    dtype_b = {"fp32": 4.0, "fp16": 2.0, "bf16": 2.0, "int8": 1.0}.get(prec, 4.0)

    params = float(rec.get("params_count") if rec.get("params_count") is not None else (k * n + n))
    flops = float(rec.get("flops_estimate") if rec.get("flops_estimate") is not None else (2.0 * b * m * n * k))
    act_bytes = float(
        rec.get("activation_bytes")
        if rec.get("activation_bytes") is not None
        else ((b * m * k + k * n + b * m * n) * dtype_b)
    )
    ai = float(rec.get("arithmetic_intensity") if rec.get("arithmetic_intensity") is not None else (flops / max(act_bytes, 1.0)))

    strides_raw = rec.get("input_strides") or []
    if isinstance(strides_raw, str):
        try:
            strides_raw = json.loads(strides_raw)
        except Exception:
            strides_raw = []
    s0 = float(strides_raw[0]) if len(strides_raw) >= 1 else k
    s1 = float(strides_raw[1]) if len(strides_raw) >= 2 else 1.0
    stride_ratio = s0 / max(s1, 1.0)

    ni = max(1, int(round(n)))
    ki = max(1, int(round(k)))
    mi = max(1, int(round(m)))
    pad16 = (16 - (ni % 16)) % 16
    pad64 = (64 - (ni % 64)) % 64
    row_bytes = ni * int(dtype_b)
    contig = 1.0 if bool(rec.get("contiguous", True)) else 0.0

    caches = rec.get("cache_sizes") or {}
    l1d = _parse_kb(caches.get("L1_Data") or caches.get("L1d cache"), float(rec.get("l1d_kb") or 0.0))
    l2 = _parse_kb(caches.get("L2_Unified") or caches.get("L2 cache"), float(rec.get("l2_kb") or 0.0))
    l3 = _parse_kb(caches.get("L3_Unified") or caches.get("L3 cache"), float(rec.get("l3_kb") or 0.0))

    return {
        "batch_size": b,
        "m": m,
        "n": n,
        "k": k,
        "log_m": math.log1p(m),
        "log_n": math.log1p(n),
        "log_k": math.log1p(k),
        "aspect_mn": m / max(n, 1.0),
        "aspect_nk": n / max(k, 1.0),
        "params_count": params,
        "log_params": math.log1p(max(params, 0.0)),
        "flops_estimate": flops,
        "log_flops": math.log1p(max(flops, 0.0)),
        "activation_bytes": act_bytes,
        "log_activation_bytes": math.log1p(max(act_bytes, 0.0)),
        "arithmetic_intensity": ai,
        "n_mod8": float(ni % 8),
        "n_mod16": float(ni % 16),
        "n_mod32": float(ni % 32),
        "n_mod64": float(ni % 64),
        "n_mod128": float(ni % 128),
        "k_mod8": float(ki % 8),
        "k_mod16": float(ki % 16),
        "k_mod32": float(ki % 32),
        "k_mod64": float(ki % 64),
        "m_is_mult8": 1.0 if mi % 8 == 0 else 0.0,
        "n_is_mult8": 1.0 if ni % 8 == 0 else 0.0,
        "n_is_mult16": 1.0 if ni % 16 == 0 else 0.0,
        "n_is_mult32": 1.0 if ni % 32 == 0 else 0.0,
        "n_is_mult64": 1.0 if ni % 64 == 0 else 0.0,
        "n_is_mult128": 1.0 if ni % 128 == 0 else 0.0,
        "k_is_mult16": 1.0 if ki % 16 == 0 else 0.0,
        "k_is_mult64": 1.0 if ki % 64 == 0 else 0.0,
        "pad_waste_16_n": float(pad16) / max(float(ni), 1.0),
        "pad_waste_64_n": float(pad64) / max(float(ni), 1.0),
        "tail_fraction_8_n": float(ni % 8) / 8.0,
        "row_bytes_mult64": 1.0 if row_bytes % 64 == 0 else 0.0,
        "row_bytes_mult32": 1.0 if row_bytes % 32 == 0 else 0.0,
        "contiguous": contig,
        "stride_0": s0,
        "stride_1": s1,
        "stride_ratio": stride_ratio,
        "is_cuda": 1.0 if dev == "cuda" else 0.0,
        "cpu_physical_cores": float(rec.get("cpu_physical_cores") or 0.0),
        "cpu_logical_cores": float(rec.get("cpu_logical_cores") or 0.0),
        "num_threads": float(rec.get("num_threads") or 1.0),
        "l1d_kb": l1d,
        "l2_kb": l2,
        "l3_kb": l3,
        "prec_fp32": 1.0 if prec == "fp32" else 0.0,
        "prec_fp16": 1.0 if prec == "fp16" else 0.0,
        "prec_bf16": 1.0 if prec == "bf16" else 0.0,
        "prec_int8": 1.0 if prec == "int8" else 0.0,
        "dtype_bytes": dtype_b,
        "op_matmul": 1.0 if op == "matmul" else 0.0,
        "op_bmm": 1.0 if op == "bmm" else 0.0,
        "op_linear": 1.0 if op == "linear" else 0.0,
        "op_conv2d": 1.0 if op == "conv2d" else 0.0,
        "op_attention": 1.0 if op == "attention" else 0.0,
        "op_quantized_linear": 1.0 if op == "quantized_linear" else 0.0,
        "backend_eager": 1.0 if "eager" in backend else 0.0,
        "backend_compile": 1.0 if "compile" in backend else 0.0,
        "backend_ort": 1.0 if "onnx" in backend or "ort" in backend else 0.0,
    }


def build_feature_matrix(
    records: list[dict[str, Any]],
    *,
    exclude_groups: list[str] | None = None,
) -> tuple[pd.DataFrame, list[str]]:
    excluded_cols: set[str] = set()
    for g in exclude_groups or []:
        excluded_cols.update(FEATURE_GROUPS.get(g, []))
    cols = [c for c in ALL_FEATURE_COLUMNS if c not in excluded_cols]
    rows = [extract_feature_row(r) for r in records]
    df = pd.DataFrame(rows, columns=ALL_FEATURE_COLUMNS)[cols]
    df = df.replace([np.inf, -np.inf], np.nan).fillna(0.0)
    return df, cols
