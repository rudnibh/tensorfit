"""Reproduce publication-quality PNG/SVG figures directly from exported TensorFit CSV data."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# Accessible pastel scientific palette
LAVENDER = "#7C5CE6"
BLUE = "#3B82F6"
MINT = "#10B981"
PEACH = "#F59E0B"
ROSE = "#EC4899"
SLATE = "#20243A"
MUTED = "#667085"
GRID = "#E5E7EF"


def _style_ax(ax: plt.Axes) -> None:
    ax.set_facecolor("#FFFFFF")
    ax.grid(True, color=GRID, linestyle="--", linewidth=0.8, alpha=0.9)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color(GRID)
    ax.spines["bottom"].set_color(GRID)
    ax.tick_params(colors=MUTED, labelsize=9)


def generate_figures(csv_path: Path, out_dir: Path) -> list[Path]:
    df = pd.read_csv(csv_path)
    df = df[df["status"] == "completed"].copy()
    if df.empty:
        raise ValueError("No completed measurement rows found in CSV.")
    out_dir.mkdir(parents=True, exist_ok=True)
    generated: list[Path] = []

    plt.rcParams.update({"font.family": "DejaVu Sans", "figure.facecolor": "#F7F8FC"})

    # 1. Latency vs hidden dimension with 95% CI error bars
    lin = df[df["operation"] == "linear"]
    if not lin.empty:
        fig, ax = plt.subplots(figsize=(9, 4.8), dpi=160)
        _style_ax(ax)
        palette = [LAVENDER, BLUE, MINT, PEACH, ROSE]
        for idx, (bs, grp) in enumerate(sorted(lin.groupby("batch_size"), key=lambda x: x[0])):
            grp = grp.sort_values("n")
            med = grp["median_ms"].to_numpy()
            yerr_low = np.clip(med - grp["ci95_low_ms"].fillna(grp["median_ms"]).to_numpy(), 0, None)
            yerr_high = np.clip(grp["ci95_high_ms"].fillna(grp["median_ms"]).to_numpy() - med, 0, None)
            ax.errorbar(
                grp["n"], med, yerr=[yerr_low, yerr_high],
                marker="o", markersize=4.5, linewidth=1.8, capsize=2.5,
                color=palette[idx % len(palette)], label=f"Batch {bs}",
            )
        ax.set_xlabel("Hidden Dimension N", color=SLATE, fontweight="bold")
        ax.set_ylabel("Median Latency (ms)", color=SLATE, fontweight="bold")
        ax.set_title("Linear Layer Latency vs. Dimension (95% Bootstrap CI)", color=SLATE, fontweight="bold")
        ax.legend(frameon=True, facecolor="#FFFFFF", edgecolor=GRID)
        fig.tight_layout()
        for ext in ("png", "svg"):
            p = out_dir / f"latency_vs_dimension.{ext}"
            fig.savefig(p)
            generated.append(p)
        plt.close(fig)

        # 2. Batch size vs dimension heatmap (median latency)
        pivot = lin.pivot_table(index="batch_size", columns="n", values="median_ms", aggfunc="median")
        if pivot.shape[0] >= 2 and pivot.shape[1] >= 2:
            fig, ax = plt.subplots(figsize=(10, 4.2), dpi=160)
            im = ax.imshow(np.log10(np.clip(pivot.to_numpy(), 1e-6, None)), aspect="auto", cmap="PuBu")
            ax.set_xticks(range(len(pivot.columns)))
            ax.set_xticklabels([str(c) for c in pivot.columns], rotation=45, ha="right", fontsize=8)
            ax.set_yticks(range(len(pivot.index)))
            ax.set_yticklabels([str(i) for i in pivot.index], fontsize=9)
            ax.set_xlabel("Dimension N", color=SLATE, fontweight="bold")
            ax.set_ylabel("Batch Size", color=SLATE, fontweight="bold")
            ax.set_title("log₁₀(Median Latency in ms) — Batch Size × Dimension", color=SLATE, fontweight="bold")
            cbar = fig.colorbar(im, ax=ax)
            cbar.set_label("log₁₀(ms)", color=SLATE)
            fig.tight_layout()
            for ext in ("png", "svg"):
                p = out_dir / f"batch_dim_heatmap.{ext}"
                fig.savefig(p)
                generated.append(p)
            plt.close(fig)

    # 3. FLOPs vs measured latency scatter
    if "flops_estimate" in df.columns and df["flops_estimate"].notna().any():
        fig, ax = plt.subplots(figsize=(7.5, 4.8), dpi=160)
        _style_ax(ax)
        for idx, (op, grp) in enumerate(df.groupby("operation")):
            ax.scatter(
                grp["flops_estimate"], grp["median_ms"],
                s=34, alpha=0.8, label=op,
                color=[LAVENDER, BLUE, MINT, PEACH, ROSE][idx % 5],
                edgecolors="#FFFFFF", linewidths=0.4,
            )
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlabel("Estimated FLOPs (log scale)", color=SLATE, fontweight="bold")
        ax.set_ylabel("Measured Median Latency (ms, log scale)", color=SLATE, fontweight="bold")
        ax.set_title("FLOPs vs. Measured Execution Latency", color=SLATE, fontweight="bold")
        ax.legend(frameon=True, facecolor="#FFFFFF", edgecolor=GRID)
        fig.tight_layout()
        for ext in ("png", "svg"):
            p = out_dir / f"flops_vs_latency.{ext}"
            fig.savefig(p)
            generated.append(p)
        plt.close(fig)

    return generated


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate TensorFit figures from CSV.")
    parser.add_argument("--input", type=Path, required=True, help="Exported experiment CSV path.")
    parser.add_argument("--out-dir", type=Path, default=Path("results/figures"))
    args = parser.parse_args()
    paths = generate_figures(args.input, args.out_dir)
    for p in paths:
        print(f"Saved: {p}")


if __name__ == "__main__":
    main()
