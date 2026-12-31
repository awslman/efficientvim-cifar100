"""汇总精度与效率，输出 results/tables/summary.md。"""

import json
from pathlib import Path

import numpy as np

RAW = Path("results/raw")
BENCH = Path("results/tables/bench_all.json")

ORDER = [
    "resnet18",
    "resnet18_w65",
    "evim_m1",
    "evim_m1_ablate_hsm",
    "mobilenetv3",
    "mobilenetv3_large",
]


def collect(exp):
    vals, test = [], []
    for seed in (0, 1, 2):
        run = RAW / exp / f"seed{seed}"
        metrics = json.loads(
            (run / "metrics.json").read_text(encoding="utf-8")
        )
        vals.append(metrics["summary"]["best_val_acc"])
        test_metrics = run / "test_metrics.json"
        if test_metrics.exists():
            test.append(
                json.loads(test_metrics.read_text(encoding="utf-8"))[
                    "test_acc"
                ]
            )
    return np.array(vals), np.array(test)


def main():
    bench = json.loads(BENCH.read_text(encoding="utf-8"))
    lines = [
        "| 模型 | 参数量(M) | FLOPs(M) | val acc | test acc | "
        "| 延迟 b1(ms) | 吞吐 b128 AMP(img/s) | 显存峰值(MiB) |",
        "| --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for exp in ORDER:
        vals, test = collect(exp)
        b = bench[exp]
        lat = [x for x in b["latency"] if x["batch"] == 1 and not x["amp"]][0][
            "median_ms"
        ]
        thr = [x for x in b["latency"] if x["batch"] == 128 and x["amp"]][0][
            "img_per_s"
        ]
        peak = b["peak_mem_MiB"]["128"]
        lines.append(
            f"| {exp} | {b['params_M']} | {b['flops_M']} | "
            f"{vals.mean():.2%}±{vals.std():.2%} | "
            f"{test.mean():.2%}±{test.std():.2%} | "
            f"{lat} | {thr} | {peak} |"
        )
    text = "\n".join(lines)
    print(text)
    out = Path("results/tables/summary.md")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(text + "\n", encoding="utf-8")
    print("saved", out)


if __name__ == "__main__":
    main()
