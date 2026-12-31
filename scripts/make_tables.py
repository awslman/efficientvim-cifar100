"""从 results/raw 汇总主表（mean±std）。"""

import argparse
import json
from pathlib import Path

import numpy as np


def collect(raw_dir):
    """扫描 raw 结果目录。

    Args:
        raw_dir: results/raw 目录。

    Returns:
        行列表：exp、seed、best_val_acc、mean_epoch_s。
    """
    rows = []
    for metrics_path in sorted(Path(raw_dir).glob("*/*/metrics.json")):
        exp = metrics_path.parent.parent.name
        seed = metrics_path.parent.name.replace("seed", "")
        with metrics_path.open(encoding="utf-8") as handle:
            data = json.load(handle)
        summary = data.get("summary", {})
        rows.append(
            {
                "exp": exp,
                "seed": seed,
                "best_val_acc": summary.get("best_val_acc"),
                "mean_epoch_s": summary.get("mean_epoch_s"),
            }
        )
    return rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw-dir", default="results/raw")
    parser.add_argument("--out", default="results/tables/main.md")
    args = parser.parse_args()

    rows = collect(args.raw_dir)
    groups = {}
    for row in rows:
        groups.setdefault(row["exp"], []).append(row)

    lines = [
        "| 实验 | 种子数 | best val acc (mean±std) | 平均每 epoch 秒 |",
        "| --- | --- | --- | --- |",
    ]
    for exp, items in sorted(groups.items()):
        accs = [
            x["best_val_acc"] for x in items if x["best_val_acc"] is not None
        ]
        secs = [
            x["mean_epoch_s"] for x in items if x["mean_epoch_s"] is not None
        ]
        acc_text = f"{np.mean(accs):.4f} ± {np.std(accs):.4f}" if accs else "—"
        sec_text = f"{np.mean(secs):.1f}" if secs else "—"
        lines.append(f"| {exp} | {len(items)} | {acc_text} | {sec_text} |")

    text = "\n".join(lines)
    print(text)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(text + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
