"""Configurable built-in neural architectures with clean structural invariants."""

from __future__ import annotations

from typing import Any

import torch
import torch.nn as nn


def _compatible_heads(d_model: int, requested_heads: int) -> int:
    if requested_heads > 0 and d_model % requested_heads == 0:
        return requested_heads
    for h in (requested_heads, 16, 8, 4, 2, 1):
        if h > 0 and h <= d_model and d_model % h == 0:
            return h
    return 1


class ConfigurableMLP(nn.Module):
    """Multi-layer perceptron with configurable widths and activation."""

    def __init__(
        self,
        input_dim: int = 512,
        hidden_dim: int = 497,
        num_layers: int = 3,
        output_dim: int = 10,
        activation: str = "gelu",
    ) -> None:
        super().__init__()
        act_cls = {"relu": nn.ReLU, "gelu": nn.GELU, "silu": nn.SiLU}.get(
            activation.lower(), nn.GELU
        )
        layers: list[nn.Module] = []
        in_d = input_dim
        for _ in range(max(1, num_layers)):
            layers.append(nn.Linear(in_d, hidden_dim))
            layers.append(act_cls())
            in_d = hidden_dim
        layers.append(nn.Linear(in_d, output_dim))
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class ConfigurableCNN(nn.Module):
    """Configurable Conv2d backbone preserving channel dependencies cleanly."""

    def __init__(
        self,
        in_channels: int = 3,
        base_channels: int = 32,
        num_blocks: int = 3,
        num_classes: int = 10,
    ) -> None:
        super().__init__()
        blocks: list[nn.Module] = []
        c_in = in_channels
        c_out = base_channels
        for idx in range(max(1, num_blocks)):
            blocks.append(nn.Conv2d(c_in, c_out, kernel_size=3, padding=1, bias=False))
            blocks.append(nn.BatchNorm2d(c_out))
            blocks.append(nn.ReLU(inplace=True))
            if idx < num_blocks - 1:
                blocks.append(nn.MaxPool2d(2))
            c_in = c_out
            c_out = min(c_out * 2, 512)
        self.features = nn.Sequential(*blocks)
        self.pool = nn.AdaptiveAvgPool2d((1, 1))
        self.classifier = nn.Linear(c_in, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.features(x)
        x = self.pool(x).flatten(1)
        return self.classifier(x)


class ConfigurableTransformerEncoder(nn.Module):
    """Compact Transformer encoder enforcing d_model % num_heads == 0."""

    def __init__(
        self,
        d_model: int = 256,
        num_heads: int = 8,
        ffn_dim: int = 1024,
        num_layers: int = 2,
        num_classes: int = 10,
        input_dim: int | None = None,
    ) -> None:
        super().__init__()
        heads = _compatible_heads(d_model, num_heads)
        self.resolved_num_heads = heads
        self.input_proj = nn.Linear(input_dim or d_model, d_model)
        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=heads,
            dim_feedforward=ffn_dim,
            dropout=0.0,
            activation="gelu",
            batch_first=True,
        )
        self.encoder = nn.TransformerEncoder(enc_layer, num_layers=max(1, num_layers))
        self.norm = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.input_proj(x)
        h = self.encoder(h)
        h = self.norm(h.mean(dim=1))
        return self.head(h)


class ConfigurableAttentionNet(nn.Module):
    """Standalone multi-head self-attention block + gated MLP."""

    def __init__(
        self,
        d_model: int = 256,
        num_heads: int = 8,
        ffn_dim: int = 512,
        num_classes: int = 10,
    ) -> None:
        super().__init__()
        heads = _compatible_heads(d_model, num_heads)
        self.resolved_num_heads = heads
        self.norm1 = nn.LayerNorm(d_model)
        self.attn = nn.MultiheadAttention(d_model, heads, dropout=0.0, batch_first=True)
        self.norm2 = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, ffn_dim),
            nn.GELU(),
            nn.Linear(ffn_dim, d_model),
        )
        self.head = nn.Linear(d_model, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.norm1(x)
        attn_out, _ = self.attn(h, h, h, need_weights=False)
        x = x + attn_out
        x = x + self.ffn(self.norm2(x))
        return self.head(x.mean(dim=1))


MODEL_CATALOG: dict[str, dict[str, Any]] = {
    "mlp": {
        "name": "mlp",
        "display_name": "Multilayer Perceptron (MLP)",
        "family": "mlp",
        "description": "Configurable feed-forward network ideal for testing hidden-dimension alignment cliffs (default hidden=497).",
        "default_config": {
            "input_dim": 512,
            "hidden_dim": 497,
            "num_layers": 3,
            "output_dim": 10,
            "activation": "gelu",
        },
        "default_batch_size": 16,
    },
    "cnn": {
        "name": "cnn",
        "display_name": "Configurable CNN",
        "family": "cnn",
        "description": "Multi-block Conv2d + BatchNorm + ReLU network with configurable base channel width.",
        "default_config": {
            "in_channels": 3,
            "base_channels": 32,
            "num_blocks": 3,
            "num_classes": 10,
            "image_size": 64,
        },
        "default_batch_size": 8,
    },
    "transformer_encoder": {
        "name": "transformer_encoder",
        "display_name": "Small Transformer Encoder",
        "family": "transformer",
        "description": "Batch-first Transformer encoder enforcing attention head divisibility.",
        "default_config": {
            "d_model": 256,
            "num_heads": 8,
            "ffn_dim": 1024,
            "num_layers": 2,
            "seq_len": 32,
            "num_classes": 10,
        },
        "default_batch_size": 8,
    },
    "attention_net": {
        "name": "attention_net",
        "display_name": "Configurable Attention Network",
        "family": "attention",
        "description": "Pre-norm MultiheadAttention block with residual FFN for QKV & head-dim studies.",
        "default_config": {
            "d_model": 256,
            "num_heads": 8,
            "ffn_dim": 512,
            "seq_len": 32,
            "num_classes": 10,
        },
        "default_batch_size": 8,
    },
    "resnet18": {
        "name": "resnet18",
        "display_name": "ResNet-18",
        "family": "cnn",
        "description": "Standard torchvision ResNet-18 initialized without downloading external weights.",
        "default_config": {
            "num_classes": 1000,
            "image_size": 224,
        },
        "default_batch_size": 1,
    },
    "mobilenet_v3_small": {
        "name": "mobilenet_v3_small",
        "display_name": "MobileNetV3-Small",
        "family": "cnn",
        "description": "Lightweight inverted-residual CNN with depthwise separable convolutions.",
        "default_config": {
            "num_classes": 1000,
            "image_size": 224,
        },
        "default_batch_size": 1,
    },
}


def list_builtin_models() -> list[dict[str, Any]]:
    return list(MODEL_CATALOG.values())


def build_builtin_model(
    name: str,
    *,
    batch_size: int | None = None,
    config: dict[str, Any] | None = None,
) -> tuple[nn.Module, list[int], dict[str, Any]]:
    """Construct a built-in model with random init weights (no network download)."""
    if name not in MODEL_CATALOG:
        raise ValueError(f"Unknown model '{name}'. Available: {', '.join(sorted(MODEL_CATALOG))}")

    meta = MODEL_CATALOG[name]
    cfg = {**meta["default_config"], **(config or {})}
    bs = int(batch_size or meta["default_batch_size"])

    if name == "mlp":
        model: nn.Module = ConfigurableMLP(
            input_dim=int(cfg["input_dim"]),
            hidden_dim=int(cfg["hidden_dim"]),
            num_layers=int(cfg["num_layers"]),
            output_dim=int(cfg["output_dim"]),
            activation=str(cfg["activation"]),
        )
        input_shape = [bs, int(cfg["input_dim"])]
    elif name == "cnn":
        model = ConfigurableCNN(
            in_channels=int(cfg["in_channels"]),
            base_channels=int(cfg["base_channels"]),
            num_blocks=int(cfg["num_blocks"]),
            num_classes=int(cfg["num_classes"]),
        )
        img = int(cfg["image_size"])
        input_shape = [bs, int(cfg["in_channels"]), img, img]
    elif name == "transformer_encoder":
        d_model = int(cfg["d_model"])
        seq_len = int(cfg["seq_len"])
        model = ConfigurableTransformerEncoder(
            d_model=d_model,
            num_heads=int(cfg["num_heads"]),
            ffn_dim=int(cfg["ffn_dim"]),
            num_layers=int(cfg["num_layers"]),
            num_classes=int(cfg["num_classes"]),
        )
        cfg["num_heads"] = model.resolved_num_heads
        input_shape = [bs, seq_len, d_model]
    elif name == "attention_net":
        d_model = int(cfg["d_model"])
        seq_len = int(cfg["seq_len"])
        model = ConfigurableAttentionNet(
            d_model=d_model,
            num_heads=int(cfg["num_heads"]),
            ffn_dim=int(cfg["ffn_dim"]),
            num_classes=int(cfg["num_classes"]),
        )
        cfg["num_heads"] = model.resolved_num_heads
        input_shape = [bs, seq_len, d_model]
    elif name == "resnet18":
        import torchvision.models as tvm

        model = tvm.resnet18(weights=None, num_classes=int(cfg["num_classes"]))
        img = int(cfg["image_size"])
        input_shape = [bs, 3, img, img]
    elif name == "mobilenet_v3_small":
        import torchvision.models as tvm

        model = tvm.mobilenet_v3_small(weights=None, num_classes=int(cfg["num_classes"]))
        img = int(cfg["image_size"])
        input_shape = [bs, 3, img, img]
    else:
        raise ValueError(f"Unsupported model '{name}'")

    model.eval()
    return model, input_shape, {
        "name": name,
        "family": meta["family"],
        "display_name": meta["display_name"],
        "config": cfg,
        "input_shape": input_shape,
    }
