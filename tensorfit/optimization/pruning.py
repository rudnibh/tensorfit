"""Experiment G: Conventional vs hardware-aware structured pruning & reshaping benchmark.

Uses Fashion-MNIST when already cached or downloadable; otherwise falls back to a clearly
labeled synthetic classification benchmark (never misrepresenting synthetic metrics as Fashion-MNIST).
"""

from __future__ import annotations

import time
from typing import Any

import numpy as np

from tensorfit.analysis import analyze_pytorch_model
from tensorfit.statistics import summarize_samples


def _make_dataset(dataset_name: str, seed: int) -> tuple[Any, Any, int, int, str]:
    import torch
    from torch.utils.data import DataLoader, TensorDataset

    torch.manual_seed(seed)
    if dataset_name == "fashion_mnist":
        try:
            import torchvision.datasets as tvd
            import torchvision.transforms as tvt

            tfm = tvt.Compose([tvt.ToTensor(), tvt.Lambda(lambda x: x.view(-1))])
            train_ds = tvd.FashionMNIST(root="./results/data", train=True, download=False, transform=tfm)
            test_ds = tvd.FashionMNIST(root="./results/data", train=False, download=False, transform=tfm)
            train_sub = torch.utils.data.Subset(train_ds, range(min(4000, len(train_ds))))
            test_sub = torch.utils.data.Subset(test_ds, range(min(1000, len(test_ds))))
            return (
                DataLoader(train_sub, batch_size=64, shuffle=True),
                DataLoader(test_sub, batch_size=128, shuffle=False),
                784,
                10,
                "Fashion-MNIST (local cache, 4000 train / 1000 test subset)",
            )
        except Exception:
            pass

    # Deterministic structured synthetic multi-class dataset (honestly labeled!)
    rng = np.random.default_rng(seed)
    n_train, n_test, in_dim, n_classes = 2000, 600, 512, 10
    centers = rng.normal(0.0, 1.0, size=(n_classes, in_dim)).astype(np.float32) * 0.45
    y_tr = rng.integers(0, n_classes, size=n_train)
    y_te = rng.integers(0, n_classes, size=n_test)
    X_tr = centers[y_tr] + rng.normal(0.0, 1.0, size=(n_train, in_dim)).astype(np.float32)
    X_te = centers[y_te] + rng.normal(0.0, 1.0, size=(n_test, in_dim)).astype(np.float32)
    return (
        DataLoader(TensorDataset(torch.from_numpy(X_tr), torch.from_numpy(y_tr).long()), batch_size=64, shuffle=True),
        DataLoader(TensorDataset(torch.from_numpy(X_te), torch.from_numpy(y_te).long()), batch_size=128, shuffle=False),
        in_dim,
        n_classes,
        "synthetic_gaussian_clusters (offline fallback; Fashion-MNIST not present in ./results/data)",
    )


def _train_and_eval(
    hidden_dim: int,
    in_dim: int,
    n_classes: int,
    train_loader: Any,
    test_loader: Any,
    *,
    device: str,
    epochs: int,
    measure_iters: int,
    seed: int,
) -> dict[str, Any]:
    import torch
    import torch.nn as nn

    torch.manual_seed(seed)
    model = nn.Sequential(
        nn.Linear(in_dim, hidden_dim),
        nn.GELU(),
        nn.Linear(hidden_dim, hidden_dim),
        nn.GELU(),
        nn.Linear(hidden_dim, n_classes),
    ).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-4)
    crit = nn.CrossEntropyLoss()

    t_train0 = time.perf_counter()
    model.train()
    for _ in range(epochs):
        for xb, yb in train_loader:
            xb, yb = xb.to(device), yb.to(device)
            opt.zero_grad()
            loss = crit(model(xb), yb)
            loss.backward()
            opt.step()
    train_s = time.perf_counter() - t_train0

    model.eval()
    correct = 0
    total = 0
    with torch.inference_mode():
        for xb, yb in test_loader:
            xb, yb = xb.to(device), yb.to(device)
            preds = model(xb).argmax(dim=1)
            correct += int((preds == yb).sum().item())
            total += int(yb.numel())
    acc = correct / max(total, 1)

    batch_size = 64
    x_bench = torch.randn(batch_size, in_dim, device=device)
    with torch.inference_mode():
        for _ in range(10):
            _ = model(x_bench)
        if device == "cuda":
            torch.cuda.synchronize()
        samples_ms: list[float] = []
        for _ in range(measure_iters):
            t0 = time.perf_counter_ns()
            _ = model(x_bench)
            if device == "cuda":
                torch.cuda.synchronize()
            samples_ms.append((time.perf_counter_ns() - t0) / 1e6)

    analysis = analyze_pytorch_model(model.cpu(), [batch_size, in_dim], name=f"mlp_{hidden_dim}")
    summary = summarize_samples(samples_ms, flops=analysis["estimated_flops"], batch_size=batch_size, seed=seed)
    return {
        "hidden_dim": hidden_dim,
        "accuracy": acc,
        "train_time_s": train_s,
        "params": analysis["total_params"],
        "flops": analysis["estimated_flops"],
        "memory_bytes": analysis["estimated_memory_bytes"],
        "median_ms": summary.median_ms,
        "ci95_low_ms": summary.ci95_low_ms,
        "ci95_high_ms": summary.ci95_high_ms,
        "throughput_per_s": summary.throughput_per_s,
    }


def run_pruning_comparison(
    *,
    dataset: str = "fashion_mnist",
    device: str = "cpu",
    epochs: int = 3,
    measure_iters: int = 35,
    seed: int = 42,
) -> dict[str, Any]:
    """Compare baseline, conventional unaligned pruning, hardware-aware pruning, and aligned reshaping."""
    import torch

    target = "cuda" if device == "cuda" and torch.cuda.is_available() else "cpu"
    train_loader, test_loader, in_dim, n_classes, dataset_label = _make_dataset(dataset, seed)

    variants = [
        ("original_unaligned_497", 497, "Original baseline model (unaligned hidden width 497)."),
        ("conventional_pruned_397", 397, "Conventional ~20% width pruning yielding unaligned dimension 397."),
        ("hw_aware_pruned_384", 384, "Hardware-aware structured pruning snapped to multiple of 64/128 (384)."),
        ("hw_aware_reshaped_512", 512, "Hardware-aware upward reshaping/padding from 497 to power-of-two 512."),
    ]
    rows: list[dict[str, Any]] = []
    for label, width, desc in variants:
        res = _train_and_eval(
            width,
            in_dim,
            n_classes,
            train_loader,
            test_loader,
            device=target,
            epochs=epochs,
            measure_iters=measure_iters,
            seed=seed,
        )
        res["variant"] = label
        res["description"] = desc
        rows.append(res)

    base = rows[0]
    for r in rows:
        r["speedup_vs_original"] = base["median_ms"] / r["median_ms"] if r["median_ms"] > 0 else None
        r["accuracy_delta_pp"] = (r["accuracy"] - base["accuracy"]) * 100.0
        r["params_delta_pct"] = (r["params"] - base["params"]) / base["params"] * 100.0

    return {
        "dataset_requested": dataset,
        "dataset_used": dataset_label,
        "device": target,
        "epochs_per_variant": epochs,
        "variants": rows,
        "note": "All variants trained from scratch with identical optimizer, seed, and epoch budget.",
    }
