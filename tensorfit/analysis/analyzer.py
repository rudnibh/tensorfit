"""Automatic PyTorch and safe ONNX model analyzer.

Extracts measured tensor shapes/strides via forward hooks and torch.fx (where traceable),
and analytical estimates for FLOPs and memory. Never loads pickle files or executes uploaded code.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import numpy as np

from tensorfit.config import get_settings


def _alignment_info(dims: list[int], strides: list[int], contiguous: bool, dtype: str) -> dict[str, Any]:
    checked = [d for d in dims if d > 0]
    inner_dim = checked[-1] if checked else 0
    return {
        "inner_dim": inner_dim,
        "mult_8": bool(inner_dim > 0 and inner_dim % 8 == 0),
        "mult_16": bool(inner_dim > 0 and inner_dim % 16 == 0),
        "mult_32": bool(inner_dim > 0 and inner_dim % 32 == 0),
        "mult_64": bool(inner_dim > 0 and inner_dim % 64 == 0),
        "mult_128": bool(inner_dim > 0 and inner_dim % 128 == 0),
        "contiguous": bool(contiguous),
        "strides": strides,
        "avx2_fp32_full_lanes": bool(inner_dim > 0 and inner_dim % 8 == 0) if "32" in dtype else None,
        "tensor_core_candidate": bool(inner_dim > 0 and inner_dim % 8 == 0) if ("16" in dtype) else False,
        "potential_issue": (
            "non_contiguous_layout"
            if not contiguous
            else ("unaligned_inner_dim" if inner_dim >= 32 and inner_dim % 8 != 0 else None)
        ),
    }


def _estimate_layer_flops(module: Any, inp_shape: list[int], out_shape: list[int]) -> float:
    import torch.nn as nn

    if isinstance(module, nn.Linear):
        num_tokens = math.prod(inp_shape[:-1]) if len(inp_shape) >= 2 else 1
        bias_flops = module.out_features if module.bias is not None else 0
        return float(num_tokens * (2 * module.in_features * module.out_features + bias_flops))
    if isinstance(module, nn.Conv2d):
        if len(out_shape) == 4:
            b, c_out, h_out, w_out = out_shape
            kh, kw = module.kernel_size if isinstance(module.kernel_size, tuple) else (module.kernel_size, module.kernel_size)
            c_in_per_group = module.in_channels // module.groups
            macs = b * c_out * h_out * w_out * c_in_per_group * kh * kw
            bias_flops = b * c_out * h_out * w_out if module.bias is not None else 0
            return float(2 * macs + bias_flops)
    if isinstance(module, (nn.BatchNorm2d, nn.BatchNorm1d, nn.LayerNorm)):
        return float(2 * math.prod(out_shape)) if out_shape else 0.0
    if isinstance(module, (nn.ReLU, nn.GELU, nn.SiLU, nn.Sigmoid, nn.Hardswish)):
        return float(math.prod(out_shape)) if out_shape else 0.0
    if isinstance(module, (nn.MaxPool2d, nn.AvgPool2d, nn.AdaptiveAvgPool2d)):
        return float(math.prod(inp_shape)) if inp_shape else 0.0
    if isinstance(module, nn.MultiheadAttention):
        if len(inp_shape) == 3:
            b, s, d = inp_shape
            # 4 projections + QK^T + AV
            return float(4 * 2 * b * s * d * d + 2 * 2 * b * s * s * d)
    return 0.0


def analyze_pytorch_model(
    model: Any,
    input_shape: list[int],
    *,
    name: str = "model",
    family: str = "custom",
    dtype_str: str = "float32",
    try_fx: bool = True,
) -> dict[str, Any]:
    """Inspect a PyTorch module via forward hooks and optional torch.fx tracing."""
    import torch
    import torch.nn as nn

    dtype = {"float32": torch.float32, "fp32": torch.float32, "float16": torch.float16, "fp16": torch.float16, "bfloat16": torch.bfloat16, "bf16": torch.bfloat16}.get(
        dtype_str.lower(), torch.float32
    )
    model_eval = model.eval().to(dtype=dtype)
    dummy = torch.randn(*input_shape, dtype=dtype)

    fx_traceable = False
    fx_node_count: int | None = None
    if try_fx:
        try:
            gm = torch.fx.symbolic_trace(model_eval)
            fx_traceable = True
            fx_node_count = len(list(gm.graph.nodes))
        except Exception:
            fx_traceable = False

    layers: list[dict[str, Any]] = []
    handles: list[Any] = []
    seen_order = 0

    def _make_hook(layer_name: str, mod: nn.Module) -> Any:
        def hook(_m: nn.Module, inputs: tuple[Any, ...], output: Any) -> None:
            nonlocal seen_order
            first_in = inputs[0] if inputs and torch.is_tensor(inputs[0]) else None
            first_out = output[0] if isinstance(output, tuple) and output and torch.is_tensor(output[0]) else (
                output if torch.is_tensor(output) else None
            )
            in_shape = list(first_in.shape) if first_in is not None else []
            out_shape = list(first_out.shape) if first_out is not None else []
            strides = list(first_out.stride()) if first_out is not None else (list(first_in.stride()) if first_in is not None else [])
            contig = bool(first_out.is_contiguous()) if first_out is not None else True
            out_dtype = str(first_out.dtype).replace("torch.", "") if first_out is not None else str(dtype).replace("torch.", "")
            bpe = first_out.element_size() if first_out is not None else 4
            act_bytes = int(first_out.numel() * bpe) if first_out is not None else 0

            weight_shape: list[int] = []
            if hasattr(mod, "weight") and torch.is_tensor(mod.weight):
                weight_shape = list(mod.weight.shape)
            params = sum(p.numel() for p in mod.parameters(recurse=False))
            if isinstance(mod, nn.MultiheadAttention):
                params = sum(p.numel() for p in mod.parameters())
            est_flops = _estimate_layer_flops(mod, in_shape, out_shape)
            weight_bytes = int(params * bpe)
            in_bytes = int(first_in.numel() * first_in.element_size()) if first_in is not None else 0
            total_bytes = in_bytes + act_bytes + weight_bytes
            arith_intensity = (est_flops / total_bytes) if total_bytes > 0 and est_flops > 0 else None

            layers.append(
                {
                    "layer_index": seen_order,
                    "layer_name": layer_name,
                    "layer_type": mod.__class__.__name__,
                    "input_shape": in_shape,
                    "output_shape": out_shape,
                    "weight_shape": weight_shape,
                    "strides": strides,
                    "contiguous": contig,
                    "dtype": out_dtype,
                    "params_count": int(params),
                    "estimated_flops": float(est_flops),
                    "activation_bytes": act_bytes,
                    "arithmetic_intensity": float(arith_intensity) if arith_intensity is not None else None,
                    "alignment_flags": _alignment_info(
                        weight_shape or out_shape, strides, contig, out_dtype
                    ),
                    "measurement_status": {
                        "shapes_and_strides": "measured_forward_hook",
                        "params": "exact_count",
                        "flops": "analytical_estimate",
                        "arithmetic_intensity": "analytical_estimate",
                    },
                }
            )
            seen_order += 1

        return hook

    for layer_name, mod in model_eval.named_modules():
        if not layer_name:
            continue
        is_leaf = len(list(mod.children())) == 0
        if is_leaf or isinstance(mod, nn.MultiheadAttention):
            # Avoid double-counting children inside MultiheadAttention
            handles.append(mod.register_forward_hook(_make_hook(layer_name, mod)))

    try:
        with torch.inference_mode():
            _ = model_eval(dummy)
    finally:
        for h in handles:
            h.remove()

    total_params = sum(p.numel() for p in model_eval.parameters())
    trainable_params = sum(p.numel() for p in model_eval.parameters() if p.requires_grad)
    param_bytes = sum(p.numel() * p.element_size() for p in model_eval.parameters())
    buffer_bytes = sum(b.numel() * b.element_size() for b in model_eval.buffers())
    total_act_bytes = sum(l["activation_bytes"] for l in layers)
    total_flops = sum(l["estimated_flops"] for l in layers)
    unaligned_layers = [
        l["layer_name"]
        for l in layers
        if l["alignment_flags"].get("potential_issue") == "unaligned_inner_dim"
    ]
    non_contig_layers = [l["layer_name"] for l in layers if not l["contiguous"]]

    return {
        "name": name,
        "family": family,
        "source": "pytorch",
        "input_shape": input_shape,
        "dtype": str(dtype).replace("torch.", ""),
        "fx_traceable": fx_traceable,
        "fx_node_count": fx_node_count,
        "total_params": int(total_params),
        "trainable_params": int(trainable_params),
        "estimated_flops": float(total_flops),
        "estimated_param_bytes": int(param_bytes + buffer_bytes),
        "estimated_activation_bytes": int(total_act_bytes),
        "estimated_memory_bytes": int(param_bytes + buffer_bytes + total_act_bytes),
        "layer_count": len(layers),
        "layers": layers,
        "hardware_observations": {
            "unaligned_layer_names": unaligned_layers,
            "non_contiguous_layer_names": non_contig_layers,
            "note": "FLOPs, activation bytes, and arithmetic intensity are analytical estimates; alignment flags indicate candidate dimensions to benchmark rather than confirmed slowdowns.",
        },
    }


def analyze_onnx_model(file_path: str | Path, *, max_size_mb: int | None = None) -> dict[str, Any]:
    """Safely inspect an ONNX graph without executing Python or deserializing pickle."""
    import onnx

    settings = get_settings()
    limit_bytes = int((max_size_mb or settings.max_upload_mb) * 1024 * 1024)
    path = Path(file_path).resolve()
    if not path.exists():
        raise FileNotFoundError(f"ONNX model not found: {path}")
    size_bytes = path.stat().st_size
    if size_bytes > limit_bytes:
        raise ValueError(
            f"Model file ({size_bytes / 1e6:.1f} MB) exceeds configured limit ({limit_bytes / 1e6:.1f} MB)"
        )
    if path.suffix.lower() != ".onnx":
        raise ValueError("Only .onnx model files are accepted for safe graph inspection.")

    model = onnx.load(str(path), load_external_data=False)
    onnx.checker.check_model(model)
    graph = model.graph

    init_map = {init.name: init for init in graph.initializer}
    total_params = 0
    for init in graph.initializer:
        if init.dims:
            total_params += int(np.prod(init.dims))

    def _shape_from_vi(vi: Any) -> list[int]:
        dims: list[int] = []
        tt = vi.type.tensor_type
        if tt.HasField("shape"):
            for d in tt.shape.dim:
                dims.append(int(d.dim_value) if d.HasField("dim_value") else -1)
        return dims

    inputs = [
        {"name": inp.name, "shape": _shape_from_vi(inp)}
        for inp in graph.input
        if inp.name not in init_map
    ]
    outputs = [{"name": out.name, "shape": _shape_from_vi(out)} for out in graph.output]

    layers: list[dict[str, Any]] = []
    for idx, node in enumerate(graph.node):
        weight_shape: list[int] = []
        params = 0
        for inp_name in node.input:
            if inp_name in init_map:
                dims = [int(d) for d in init_map[inp_name].dims]
                if not weight_shape and len(dims) >= 2:
                    weight_shape = dims
                params += int(np.prod(dims)) if dims else 0
        layers.append(
            {
                "layer_index": idx,
                "layer_name": node.name or f"{node.op_type}_{idx}",
                "layer_type": node.op_type,
                "input_shape": inputs[0]["shape"] if idx == 0 and inputs else [],
                "output_shape": outputs[0]["shape"] if idx == len(graph.node) - 1 and outputs else [],
                "weight_shape": weight_shape,
                "strides": [],
                "contiguous": True,
                "dtype": "onnx_graph",
                "params_count": int(params),
                "estimated_flops": 0.0,
                "activation_bytes": 0,
                "arithmetic_intensity": None,
                "alignment_flags": _alignment_info(weight_shape, [], True, "float32"),
                "measurement_status": {
                    "shapes_and_strides": "onnx_static_graph",
                    "params": "exact_initializer_count",
                    "flops": "not_estimated_for_generic_onnx_node",
                },
            }
        )

    return {
        "name": path.stem,
        "family": "onnx",
        "source": "onnx",
        "file_size_bytes": int(size_bytes),
        "opset_version": int(model.opset_import[0].version) if model.opset_import else None,
        "input_shape": inputs[0]["shape"] if inputs else [],
        "inputs": inputs,
        "outputs": outputs,
        "total_params": int(total_params),
        "trainable_params": 0,
        "estimated_flops": 0.0,
        "estimated_memory_bytes": int(size_bytes),
        "layer_count": len(layers),
        "layers": layers,
        "hardware_observations": {
            "note": "ONNX graph parsed safely via protobuf schema without executing code. Run runtime profiling to measure actual latency.",
        },
    }
