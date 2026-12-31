"""统一汇总入口（合并原 make_tables.py 与旧 summary.py，单一事实来源）。

从入库的轻量指标目录 ``results/metrics/<exp>/seed<s>/`` 读取原始 JSON/YAML，
生成主表（test acc，ddof=1）、配对种子差值表与效率/训练成本表。
无需 GPU 或本地大权重即可在 fresh clone 上重新运行。
"""

import argparse
import csv
import json
from pathlib import Path

import yaml

from evim.experiments import MAIN_MATRIX
from evim.stats import mean_std, paired_diff

LABELS = {
    "resnet18": "ResNet-18",
    "resnet18_w65": "ResNet-18 w0.65",
    "evim_m1": "EfficientViM-M1",
    "evim_m1_ablate_hsm": "EfficientViM (ConvMixer 消融)",
    "mobilenetv3": "MobileNetV3-S",
    "mobilenetv3_large": "MobileNetV3-L",
}


def _read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def load_run_summaries(metrics_dir: str | Path) -> dict[str, list[dict]]:
    """Load per-seed metrics from the exported evidence directory.

    Args:
        metrics_dir: ``<exp>/seed<s>/`` metrics layout root.

    Returns:
        Mapping ``exp_key -> list of per-seed summary dicts`` sorted by seed.

    Raises:
        FileNotFoundError: If a required main-matrix run file is missing.
    """
    root = Path(metrics_dir)
    out: dict[str, list[dict]] = {}
    for spec in MAIN_MATRIX:
        rows = []
        for seed in spec.seeds:
            run_dir = root / spec.key / f"seed{seed}"
            m_path = run_dir / "metrics.json"
            t_path = run_dir / "test_metrics.json"
            if not m_path.exists() or not t_path.exists():
                raise FileNotFoundError(
                    f"missing metrics for {spec.key} seed={seed} "
                    f"under {root}; "
                    "run scripts/export_evidence.py after evaluation"
                )
            m = _read_json(m_path)
            tm = _read_json(t_path)
            cfg_path = run_dir / "config.yaml"
            cfg = (
                yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
                if cfg_path.exists()
                else {}
            )
            hist = m.get("history", [])
            peak_mems = [
                h["peak_mem_MiB"] for h in hist if "peak_mem_MiB" in h
            ]
            s = m["summary"]
            rows.append(
                {
                    "seed": seed,
                    "test_acc": tm["test_acc"],
                    "best_val_acc": s["best_val_acc"],
                    "lr": cfg.get("lr"),
                    "epochs": len(hist),
                    "total_s": s.get("total_s", 0.0),
                    "mean_epoch_s": s.get("mean_epoch_s", 0.0),
                    "train_peak_mem_MiB": (
                        s.get("peak_mem_MiB")
                        if s.get("peak_mem_MiB") is not None
                        else (max(peak_mems) if peak_mems else None)
                    ),
                    "train_commit": tm.get("train_commit") or m.get("commit"),
                }
            )
        out[spec.key] = rows
    return out


def build_tables(
    metrics_dir: str | Path,
    out_dir: str | Path = "results/tables",
    bench_path: str | Path = "results/tables/bench_all.json",
) -> dict:
    """Build main, paired-difference and efficiency tables.

    Returns:
        Machine-readable dict also saved as ``results/tables/summary.json``.
    """
    summaries = load_run_summaries(metrics_dir)
    tables_dir = Path(out_dir)
    tables_dir.mkdir(parents=True, exist_ok=True)

    main_rows = []
    csv_lines = [
        "| 模型 | 种子数 n | Test Top-1 (%) | 最优 Val Top-1 (%) | lr |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    for key, rows in summaries.items():
        test_vals = [r["test_acc"] for r in rows]
        val_vals = [r["best_val_acc"] for r in rows]
        t_mean, t_std = mean_std(test_vals, ddof=1)
        v_mean, v_std = mean_std(val_vals, ddof=1)
        lr = rows[0]["lr"]
        main_rows.append(
            {
                "key": key,
                "label": LABELS.get(key, key),
                "n": len(rows),
                "test_mean_pct": t_mean * 100,
                "test_std_pct": t_std * 100,
                "val_mean_pct": v_mean * 100,
                "val_std_pct": v_std * 100,
                "lr": lr,
            }
        )
        csv_lines.append(
            f"| {LABELS.get(key, key)} | {len(rows)} | "
            f"{t_mean * 100:.2f} ± {t_std * 100:.2f} | "
            f"{v_mean * 100:.2f} ± {v_std * 100:.2f} | {lr} |"
        )

    main_md = (
        "> 注：单位均为 %，数值为 mean ± 样本标准差 s（n=3，ddof=1）。\n\n"
        + "\n".join(csv_lines)
        + "\n"
    )
    (tables_dir / "main.md").write_text(main_md, encoding="utf-8")
    with (tables_dir / "main.csv").open(
        "w", newline="", encoding="utf-8"
    ) as f:
        writer = csv.writer(f)
        writer.writerow(
            [
                "key",
                "label",
                "n",
                "test_mean_pct",
                "test_std_pct",
                "val_mean_pct",
                "val_std_pct",
                "lr",
            ]
        )
        for r in main_rows:
            writer.writerow(
                [
                    r["key"],
                    r["label"],
                    r["n"],
                    f"{r['test_mean_pct']:.4f}",
                    f"{r['test_std_pct']:.4f}",
                    f"{r['val_mean_pct']:.4f}",
                    f"{r['val_std_pct']:.4f}",
                    r["lr"],
                ]
            )

    # 配对种子差值（单位：百分点 pp），种子顺序 [0, 1, 2] 对齐
    pairs = [
        ("resnet18_w65", "evim_m1", "ResNet-18 w0.65 - EfficientViM-M1"),
        (
            "evim_m1_ablate_hsm",
            "evim_m1",
            "ConvMixer 消融 - EfficientViM-M1",
        ),
    ]
    paired_out = {}
    pair_lines = [
        "> 注：按相同种子配对计算 test Top-1 差值，单位百分点（pp）；"
        "标准差为 ddof=1 样本标准差。\n",
        "| 对比 (A - B) | 各配对种子差值 | 均值差 | 样本标准差 (pp) |",
        "| --- | --- | ---: | ---: |",
    ]
    for a_key, b_key, label in pairs:
        a_vals = [r["test_acc"] for r in summaries[a_key]]
        b_vals = [r["test_acc"] for r in summaries[b_key]]
        d = paired_diff(a_vals, b_vals)
        per_pp = [x * 100 for x in d["per_seed_diff"]]
        m_pp, s_pp = d["mean_diff"] * 100, d["std_diff"] * 100
        paired_out[label] = {
            "per_seed_diff_pp": per_pp,
            "mean_diff_pp": m_pp,
            "std_diff_pp": s_pp,
        }
        seeds_str = ", ".join(f"{x:+.2f}" for x in per_pp)
        pair_lines.append(
            f"| {label} | {seeds_str} | {m_pp:+.2f} | {s_pp:.2f} |"
        )
    (tables_dir / "paired_diffs.md").write_text(
        "\n".join(pair_lines) + "\n", encoding="utf-8"
    )

    # 效率 + 训练成本表（bench JSON 存在时合并）
    bench_file = Path(bench_path)
    eff_written = False
    if bench_file.exists():
        bench = _read_json(bench_file)
        eff_lines = [
            "| 模型 | Test Top-1 (%) | 参数量 (M) | FLOPs (M) | "
            "b1 延迟 FP32 (ms) | b128 吞吐 AMP (img/s) | "
            "训练总时长 (h) | 平均 epoch (s) | "
            "训练峰值显存 (MiB) | 推理显存 FP32 b128 (MiB) |",
            "| --- | ---: | ---: | ---: | ---: | "
            "| ---: | ---: | ---: | ---: | ---: |",
        ]
        eff_csv = [
            [
                "key",
                "test_acc_pct",
                "params_M",
                "flops_M",
                "b1_median_ms",
                "b1_std_ms",
                "b128_amp_img_per_s",
                "train_total_h_mean",
                "train_total_h_std",
                "mean_epoch_s",
                "train_peak_mem_MiB",
                "infer_peak_fp32_b128_MiB",
            ]
        ]
        for key, rows in summaries.items():
            b = bench.get(key)
            if not b:
                continue
            lat1 = next(
                x for x in b["latency"] if x["batch"] == 1 and not x["amp"]
            )
            thr128 = next(
                x for x in b["latency"] if x["batch"] == 128 and x["amp"]
            )
            th, ts = mean_std([r["total_s"] / 3600 for r in rows])
            ep, _ = mean_std([r["mean_epoch_s"] for r in rows])
            peaks = [
                r["train_peak_mem_MiB"]
                for r in rows
                if r["train_peak_mem_MiB"] is not None
            ]
            t_peak = f"{max(peaks):.1f}" if peaks else "—"
            t_top1 = next(
                x["test_mean_pct"] for x in main_rows if x["key"] == key
            )
            b1_ms, b1_sd = lat1["median_ms"], lat1["std_ms"]
            thr_s = thr128["img_per_s"]
            infer_peak = b.get("peak_mem_MiB", {}).get("128", "—")
            eff_lines.append(
                f"| {LABELS.get(key, key)} | {t_top1:.2f} | {b['params_M']} | "
                f"{b['flops_M']} | {b1_ms:.2f} ± {b1_sd:.2f} | "
                f"{thr_s:.1f} | {th:.2f} ± {ts:.2f} | {ep:.1f} | "
                f"{t_peak} | {infer_peak} |"
            )
            eff_csv.append(
                [
                    key,
                    f"{t_top1:.4f}",
                    b["params_M"],
                    b["flops_M"],
                    b1_ms,
                    b1_sd,
                    thr_s,
                    round(th, 4),
                    round(ts, 4),
                    round(ep, 2),
                    t_peak,
                    infer_peak,
                ]
            )
        note = (
            "> 注：b1 延迟误差为跨次计时样本标准差（bench 内 ddof=1）；"
            "训练总时长与平均 epoch 为 3 种子 mean ± s（ddof=1）；"
            "训练峰值显存取 3 种子最大值（max_memory_allocated）；"
            "推理显存为 FP32 b128（AMP 见 bench_all.json）。\n\n"
        )
        (tables_dir / "efficiency.md").write_text(
            note + "\n".join(eff_lines) + "\n", encoding="utf-8"
        )
        with (tables_dir / "efficiency.csv").open(
            "w", newline="", encoding="utf-8"
        ) as f:
            csv.writer(f).writerows(eff_csv)
        eff_written = True

    summary_payload = {
        "metrics_dir": str(metrics_dir),
        "ddof": 1,
        "main": main_rows,
        "paired_diffs": paired_out,
        "efficiency_table_written": eff_written,
    }
    (tables_dir / "summary.json").write_text(
        json.dumps(summary_payload, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(main_md)
    print(f"tables written -> {tables_dir}")
    return summary_payload


def main() -> None:
    """CLI wrapper for ``build_tables``."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--metrics-dir", default="results/metrics")
    parser.add_argument("--out-dir", default="results/tables")
    parser.add_argument("--bench", default="results/tables/bench_all.json")
    args = parser.parse_args()
    build_tables(args.metrics_dir, args.out_dir, args.bench)


if __name__ == "__main__":
    main()
