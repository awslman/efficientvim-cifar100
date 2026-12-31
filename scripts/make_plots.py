"""生成报告用图：Pareto 散点与 batch-1 延迟柱状图。"""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

RAW = Path("results/raw")
BENCH = json.loads(
    Path("results/tables/bench_all.json").read_text(encoding="utf-8")
)
LABEL = {
    "resnet18": "ResNet-18",
    "resnet18_w65": "ResNet-18 w0.65",
    "evim_m1": "EfficientViM-M1",
    "evim_m1_ablate_hsm": "EfficientViM (no HSM)",
    "mobilenetv3": "MobileNetV3-S",
    "mobilenetv3_large": "MobileNetV3-L",
}
ORDER = list(LABEL)


def test_acc(exp):
    accs = []
    for seed in (0, 1, 2):
        m = RAW / exp / f"seed{seed}" / "test_metrics.json"
        accs.append(json.loads(m.read_text(encoding="utf-8"))["test_acc"])
    return float(np.mean(accs)), float(np.std(accs))


def main():
    out = Path("results/figures")
    out.mkdir(parents=True, exist_ok=True)

    params = [BENCH[e]["params_M"] for e in ORDER]
    flops = [BENCH[e]["flops_M"] for e in ORDER]
    accs = [test_acc(e) for e in ORDER]
    labels = [LABEL[e] for e in ORDER]

    # Pareto：参数 - 准确率
    fig, ax = plt.subplots(figsize=(7, 5))
    for i, _key in enumerate(ORDER):
        ax.scatter(params[i], accs[i][0], s=60, label=labels[i])
        ax.errorbar(
            params[i],
            accs[i][0],
            yerr=accs[i][1],
            capsize=3,
            color="gray",
            alpha=0.6,
        )
    ax.set_xlabel("Params (M)")
    ax.set_ylabel("Test accuracy")
    ax.set_title("Accuracy vs Params (CIFAR-100)")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out / "pareto_params_acc.png", dpi=150)
    plt.close(fig)

    # Pareto：FLOPs - 准确率
    fig, ax = plt.subplots(figsize=(7, 5))
    for i, _key in enumerate(ORDER):
        ax.scatter(flops[i], accs[i][0], s=60, label=labels[i])
    ax.set_xlabel("FLOPs (M)")
    ax.set_ylabel("Test accuracy")
    ax.set_title("Accuracy vs FLOPs (CIFAR-100)")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out / "pareto_flops_acc.png", dpi=150)
    plt.close(fig)

    # batch-1 延迟
    lats = [BENCH[e]["latency"][0]["median_ms"] for e in ORDER]
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.bar(range(len(ORDER)), lats)
    ax.set_xticks(range(len(ORDER)))
    ax.set_xticklabels(labels, rotation=25, ha="right", fontsize=8)
    ax.set_ylabel("batch-1 latency (ms)")
    ax.set_title("Batch-1 latency (FP32)")
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(out / "latency_b1.png", dpi=150)
    plt.close(fig)

    print("saved figures to", out)


if __name__ == "__main__":
    main()
