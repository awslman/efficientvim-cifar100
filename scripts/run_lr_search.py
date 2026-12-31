"""等调参预算学习率探针（seed 0，仅按 val 选择，绝不评估测试集）。

默认给主方法 Evim-M1 与基线 ResNet-18、MobileNetV3-S 完全相同的学习率候选
``{3e-4, 1e-3, 2e-3}`` 预算（与主配置相比只改 lr、seed 与输出目录）。
用 ``--reuse-main`` 时，lr 等于主配置 lr（1e-3）的探针直接读取已完成的主
run 的验证集指标，避免重复训练且保持超参完全一致。

用法：
    python scripts/run_lr_search.py --output-root results/lr_probes_v2
        --reuse-main results/runs_v2
"""

import argparse
import json
from pathlib import Path

from evim.config import load_config
from evim.experiments import (
    LR_PROBE_MODEL_KEYS,
    LR_SEARCH_CANDIDATES,
    MAIN_MATRIX,
)
from evim.train import run_training


def main() -> None:
    """Run seed-0 val-only lr probes and save selection summary JSON."""
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--models", nargs="*", default=list(LR_PROBE_MODEL_KEYS)
    )
    parser.add_argument(
        "--lrs", nargs="*", type=float, default=list(LR_SEARCH_CANDIDATES)
    )
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--output-root", default="results/lr_probes")
    parser.add_argument(
        "--reuse-main",
        default=None,
        help="reuse completed main runs at <root>/<model_key>/seed<s> for "
        "candidate lr equal to main config lr",
    )
    args = parser.parse_args()

    base_by_key = {spec.key: spec for spec in MAIN_MATRIX}
    summary: dict = {
        "selection_metric": "best_val_acc (seed 0 only; test never evaluated)",
        "candidate_lrs": list(args.lrs),
        "models": {},
    }

    for key in args.models:
        if key not in base_by_key:
            raise SystemExit(f"unknown probe model key: {key}")
        spec = base_by_key[key]
        base_cfg = load_config(spec.config_path)
        lr_results = {}
        for lr in args.lrs:
            reused_from = None
            if args.reuse_main and lr == base_cfg["lr"]:
                main_run = Path(args.reuse_main) / key / f"seed{args.seed}"
                metrics_file = main_run / "metrics.json"
                if metrics_file.exists():
                    metrics = json.loads(
                        metrics_file.read_text(encoding="utf-8")
                    )
                    best_val = metrics["summary"]["best_val_acc"]
                    reused_from = str(main_run)
            if reused_from is None:
                lr_tag = f"{lr:.0e}".replace("e-0", "e-").replace("e+0", "e")
                probe_root = Path(args.output_root) / f"{key}_{lr_tag}"
                cfg = load_config(
                    spec.config_path,
                    {
                        "lr": float(lr),
                        "seed": args.seed,
                        "output_dir": str(probe_root),
                    },
                )
                run_dir = run_training(cfg, config_file=spec.config_path)
                metrics = json.loads(
                    (run_dir / "metrics.json").read_text(encoding="utf-8")
                )
                best_val = metrics["summary"]["best_val_acc"]
            lr_results[str(lr)] = {
                "best_val_acc": best_val,
                "reused_from": reused_from,
            }
            print(
                f"[lr-probe] {key} lr={lr:g} seed={args.seed} "
                f"best_val_acc={best_val:.4f} reused={bool(reused_from)}",
                flush=True,
            )

        best_lr_str = max(
            lr_results, key=lambda k: lr_results[k]["best_val_acc"]
        )
        best_lr = float(best_lr_str)
        boundary = best_lr == min(args.lrs) or best_lr == max(args.lrs)
        summary["models"][key] = {
            "candidates": lr_results,
            "best_lr_by_val": best_lr,
            "best_val_acc": lr_results[best_lr_str]["best_val_acc"],
            "at_grid_boundary": boundary,
        }

    out_dir = Path(args.output_root)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "lr_probe_summary.json"
    out_path.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"lr probe summary -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
