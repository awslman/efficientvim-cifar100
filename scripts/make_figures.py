"""由原始 JSON 自动生成报告全套定量图表（CPU 即可运行，无需 GPU）。

输出到 ``results/figures/``：
- ``training_curves.png``：训练/验证 loss 与 acc 的三种子均值±s 带；
- ``pareto_params_acc.png`` / ``pareto_flops_acc.png``：带误差条散点+真实前沿；
- ``latency_b1.png``：batch-1 FP32 延迟柱状图（带 std 误差条）；
- ``latency_vs_batch.png``：不同 batch 下延迟与吞吐随 batch 的变化。

用法：
    python scripts/make_figures.py --metrics-dir results/metrics \
        --bench results/tables/bench_all.json --out-dir results/figures
"""

import argparse
import json
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from evim.experiments import MAIN_MATRIX
from evim.stats import mean_std

LABELS = {
    "resnet18": "ResNet-18",
    "resnet18_w65": "ResNet-18 w0.65",
    "evim_m1": "EfficientViM-M1",
    "evim_m1_ablate_hsm": "EfficientViM (ConvMixer)",
    "mobilenetv3": "MobileNetV3-S",
    "mobilenetv3_large": "MobileNetV3-L",
}

COLORS = {
    "resnet18": "#4C72B0",
    "resnet18_w65": "#55A868",
    "evim_m1": "#C44E52",
    "evim_m1_ablate_hsm": "#DD8452",
    "mobilenetv3": "#8172B3",
    "mobilenetv3_large": "#937860",
}


def _load_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _histories(metrics_dir: Path, key: str, seeds: tuple[int, ...]):
    runs = []
    for seed in seeds:
        p = metrics_dir / key / f"seed{seed}" / "metrics.json"
        runs.append(_load_json(p)["history"])
    epochs = [r["epoch"] for r in runs[0]]
    arrays = {}
    for field in ("train_loss", "val_loss", "train_acc", "val_acc"):
        mat = np.array([[r[field] for r in h] for h in runs], dtype=float)
        mean_v = mat.mean(axis=0)
        std_v = (
            mat.std(axis=0, ddof=1) if len(runs) > 1 else np.zeros_like(mean_v)
        )
        arrays[field] = (mean_v, std_v)
    return epochs, arrays


def make_training_curves(metrics_dir: Path, out_dir: Path) -> Path:
    """Plot mean ± sample-std training/val curves from all matrix runs."""
    fig, axes = plt.subplots(2, 2, figsize=(11, 8), sharex=True)
    panels = [
        ("train_loss", "Train loss", 1.0, "Loss"),
        ("val_loss", "Val loss", 1.0, "Loss"),
        ("train_acc", "Train Top-1 accuracy (%)", 100.0, "Accuracy (%)"),
        ("val_acc", "Validation Top-1 accuracy (%)", 100.0, "Accuracy (%)"),
    ]
    for ax, (field, title, scale, ylabel) in zip(
        axes.flat, panels, strict=True
    ):
        for spec in MAIN_MATRIX:
            ep, arr = _histories(metrics_dir, spec.key, spec.seeds)
            mean_v, std_v = arr[field]
            mean_v, std_v = mean_v * scale, std_v * scale
            color = COLORS.get(spec.key)
            ax.plot(
                ep, mean_v, color=color, linewidth=1.8, label=LABELS[spec.key]
            )
            ax.fill_between(
                ep, mean_v - std_v, mean_v + std_v, color=color, alpha=0.12
            )
        ax.set_title(title, fontsize=11)
        ax.set_xlabel("Epoch")
        ax.set_ylabel(ylabel)
        ax.grid(alpha=0.3)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(
        handles, labels, loc="lower center", ncol=3, fontsize=9, frameon=False
    )
    fig.suptitle(
        "Training curves on CIFAR-100 (mean ± sample std, n=3 seeds, ddof=1)",
        fontsize=12,
        y=0.995,
    )
    fig.tight_layout(rect=(0, 0.07, 1, 0.98))
    path = out_dir / "training_curves.png"
    fig.savefig(path, dpi=180)
    plt.close(fig)
    return path


def _pareto_frontier(
    xs: list[float], ys: list[float]
) -> list[tuple[float, float]]:
    """Non-dominated frontier (smaller x better, larger y better)."""
    points = sorted(zip(xs, ys, strict=True), key=lambda p: p[0])
    frontier = []
    best_y = float("-inf")
    for x, y in points:
        if y > best_y + 1e-9:
            frontier.append((x, y))
            best_y = y
    return frontier


def make_pareto_plot(
    metrics_dir: Path,
    bench: dict,
    out_dir: Path,
    x_field: str,
    filename: str,
    xlabel: str,
) -> Path:
    """Plot accuracy (%) vs cost with ddof=1 yerr and Pareto line."""
    xs, ys, yerr, labels = [], [], [], []
    for spec in MAIN_MATRIX:
        accs = [
            _load_json(
                metrics_dir / spec.key / f"seed{s}" / "test_metrics.json"
            )["test_acc"]
            * 100.0
            for s in spec.seeds
        ]
        m, s = mean_std(accs, ddof=1)
        xs.append(float(bench[spec.key][x_field]))
        ys.append(m)
        yerr.append(s)
        labels.append(LABELS[spec.key])

    fig, ax = plt.subplots(figsize=(7.6, 5.4))
    for i, spec in enumerate(MAIN_MATRIX):
        color = COLORS.get(spec.key)
        ax.errorbar(
            xs[i],
            ys[i],
            yerr=yerr[i],
            fmt="o",
            markersize=7,
            capsize=4,
            elinewidth=1.3,
            color=color,
            label=labels[i],
        )
        offsets = {
            "resnet18": (-8, 8),
            "resnet18_w65": (10, -14),
            "evim_m1": (14, -22),
            "evim_m1_ablate_hsm": (10, 26),
            "mobilenetv3": (10, -16),
            "mobilenetv3_large": (12, -20),
        }
        dx, dy = offsets.get(spec.key, (8, 6))
        ax.annotate(
            labels[i],
            (xs[i], ys[i]),
            textcoords="offset points",
            xytext=(dx, dy),
            ha="right" if dx < 0 else "left",
            fontsize=8.5,
            color=color,
            bbox={
                "facecolor": "white",
                "edgecolor": "none",
                "alpha": 0.85,
                "pad": 1.5,
            },
        )

    frontier_pts = _pareto_frontier(xs, ys)
    fx = [p[0] for p in frontier_pts]
    fy = [p[1] for p in frontier_pts]
    ax.plot(
        fx,
        fy,
        "--",
        color="black",
        linewidth=1.3,
        alpha=0.75,
        label="Pareto frontier",
    )
    ax.set_xlabel(xlabel)
    ax.set_ylabel("Test accuracy (%)")
    ax.set_title(
        f"Accuracy vs cost ({xlabel}) with Pareto frontier\n"
        "(test mean ± s, n=3, ddof=1)"
    )
    ax.grid(alpha=0.3)
    # place legend in area away from upper-left frontier points
    ax.legend(fontsize=8, loc="lower right")
    ax.margins(x=0.16, y=0.18)
    fig.tight_layout()
    path = out_dir / filename
    fig.savefig(path, dpi=180)
    plt.close(fig)
    return path


def make_latency_plots(bench: dict, out_dir: Path) -> list[Path]:
    """Plot b1 latency bars with std error bars and batch curves."""
    keys = [s.key for s in MAIN_MATRIX]
    labels = [LABELS[k] for k in keys]
    b1_med = []
    b1_std = []
    for k in keys:
        entry = next(
            x for x in bench[k]["latency"] if x["batch"] == 1 and not x["amp"]
        )
        b1_med.append(entry["median_ms"])
        b1_std.append(entry["std_ms"])

    fig, ax = plt.subplots(figsize=(8, 4.8))
    bars = ax.bar(
        range(len(keys)),
        b1_med,
        yerr=b1_std,
        capsize=5,
        color=[COLORS[k] for k in keys],
        alpha=0.85,
    )
    ax.bar_label(bars, fmt="%.2f", padding=4, fontsize=8)
    ax.set_xticks(range(len(keys)))
    ax.set_xticklabels(labels, rotation=20, ha="right", fontsize=9)
    ax.set_ylabel("Batch-1 latency (ms, FP32)")
    ax.set_title(
        "Batch-1 FP32 median latency (error bars: sample std of timed iters)"
    )
    ax.set_ylim(
        0, max(m + s for m, s in zip(b1_med, b1_std, strict=True)) * 1.25
    )
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    p1 = out_dir / "latency_b1.png"
    fig.savefig(p1, dpi=180)
    plt.close(fig)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.4))
    for k in keys:
        lat = bench[k]["latency"]
        batches = [x["batch"] for x in lat if not x["amp"]]
        fp32_ms = [x["median_ms"] for x in lat if not x["amp"]]
        amp_batches = [x["batch"] for x in lat if x["amp"]]
        amp_thr = [x["img_per_s"] for x in lat if x["amp"]]
        ax1.plot(
            batches, fp32_ms, marker="o", label=LABELS[k], color=COLORS[k]
        )
        ax2.plot(
            amp_batches,
            amp_thr,
            marker="s",
            label=LABELS[k],
            color=COLORS[k],
        )
    ax1.set_xscale("log", base=2)
    ax1.set_yscale("log")
    ax2.set_xscale("log", base=2)
    ax1.set_xticks([1, 8, 32, 128], labels=["1", "8", "32", "128"])
    ax2.set_xticks([1, 8, 32, 128], labels=["1", "8", "32", "128"])
    ax1.set_xlabel("Batch size")
    ax1.set_ylabel("Median latency (ms, log scale)")
    ax1.set_title("FP32 latency vs batch size")
    ax2.set_xlabel("Batch size")
    ax2.set_ylabel("Throughput (img/s, AMP)")
    ax2.set_title("AMP throughput vs batch size")
    for a in (ax1, ax2):
        a.grid(alpha=0.3, which="both")
        a.legend(fontsize=7.5)
    fig.tight_layout()
    p2 = out_dir / "latency_vs_batch.png"
    fig.savefig(p2, dpi=180)
    plt.close(fig)
    return [p1, p2]


def main() -> None:
    """CLI entry point for generating quantitative figures."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--metrics-dir", default="results/metrics")
    parser.add_argument("--bench", default="results/tables/bench_all.json")
    parser.add_argument("--out-dir", default="results/figures")
    args = parser.parse_args()

    metrics_dir = Path(args.metrics_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    bench = _load_json(Path(args.bench))

    paths = [
        make_training_curves(metrics_dir, out_dir),
        make_pareto_plot(
            metrics_dir,
            bench,
            out_dir,
            "params_M",
            "pareto_params_acc.png",
            "Params (M)",
        ),
        make_pareto_plot(
            metrics_dir,
            bench,
            out_dir,
            "flops_M",
            "pareto_flops_acc.png",
            "FLOPs (M)",
        ),
        *make_latency_plots(bench, out_dir),
    ]
    for p in paths:
        print("saved figure:", p)


if __name__ == "__main__":
    main()
