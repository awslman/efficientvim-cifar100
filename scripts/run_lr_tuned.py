"""ISS-09 增强方案第二阶段：按 val 最优 lr 跑 3 种子并生成调参后对照表。

仅使用 ``run_lr_search.py`` 在验证集上选出的 ``best_lr_by_val``（test 不参与
lr 选择）。若最优 lr 与主配置 lr 相同，直接复用主矩阵 run（配置完全一致）；
否则复用已训好的探针 seed 0 并补训缺失的 seed，输出统一放在
``results/runs_lr_tuned_v2/<key>/seed<s>``，保证目录结构规范。

用法：
    # 1. 训练/归集（test 评估前）
    python scripts/run_lr_tuned.py --phase train
    # 2. 冻结后一次性 test 评估（要求 HEAD == frozen_commit 且跟踪文件干净）
    python scripts/run_lr_tuned.py --phase eval --frozen-commit <SHA>
    # 3. 生成 results/tables/lr_tuned.md 与 lr_tuned.csv（mean ± s, ddof=1）
    python scripts/run_lr_tuned.py --phase report
"""

import argparse
import csv
import json
import shutil
from pathlib import Path
from typing import Any

from evim import evaluate
from evim.config import load_config
from evim.experiments import LR_PROBE_MODEL_KEYS, MAIN_MATRIX
from evim.stats import mean_std
from evim.train import run_training

LABELS = {
    "resnet18": "ResNet-18",
    "resnet18_w65": "ResNet-18 w0.65",
    "evim_m1": "EfficientViM-M1",
    "evim_m1_ablate_hsm": "EfficientViM (ConvMixer)",
    "mobilenetv3": "MobileNetV3-S",
    "mobilenetv3_large": "MobileNetV3-L",
}


def _lr_tag(lr: float) -> str:
    """Format learning rate into compact tag used by run_lr_search.py."""
    return f"{lr:.0e}".replace("e-0", "e-").replace("e+0", "e")


def _is_done(run_dir: Path, epochs: int) -> bool:
    """Return True if run metrics history reached expected epoch count."""
    p = run_dir / "metrics.json"
    if not p.exists():
        return False
    data = json.loads(p.read_text(encoding="utf-8"))
    return len(data.get("history", [])) >= epochs


def build_tuned_plan(
    probe_summary: dict[str, Any],
    main_root: Path,
    output_root: Path,
    seeds: tuple[int, ...] = (0, 1, 2),
) -> dict[str, Any]:
    """Construct deterministic manifest mapping tuned runs to directories."""
    models: dict[str, Any] = {}
    for key in LR_PROBE_MODEL_KEYS:
        info = probe_summary["models"][key]
        tuned_lr = float(info["best_lr_by_val"])
        spec = next(s for s in MAIN_MATRIX if s.key == key)
        base_cfg = load_config(spec.config_path)
        base_lr = float(base_cfg["lr"])
        reused_main = tuned_lr == base_lr
        runs: dict[str, str] = {}
        for s in seeds:
            if reused_main:
                run_dir = main_root / key / f"seed{s}"
            else:
                run_dir = output_root / key / f"seed{s}"
            runs[str(s)] = str(run_dir)
        models[key] = {
            "tuned_lr": tuned_lr,
            "base_lr": base_lr,
            "best_val_acc_seed0": info["best_val_acc"],
            "at_grid_boundary": info["at_grid_boundary"],
            "reused_main": reused_main,
            "runs": runs,
        }
    return {
        "selection_rule": (
            "best lr among {3e-4, 1e-3, 2e-3} by seed-0 best_val_acc "
            "(validation only; test set never used for lr selection)"
        ),
        "models": models,
    }


def run_train_phase(
    probe_summary: dict[str, Any],
    main_root: Path,
    probes_root: Path,
    output_root: Path,
    skip_done: bool = True,
) -> dict[str, Any]:
    """Train missing tuned runs (3 seeds each) and write manifest."""
    manifest = build_tuned_plan(probe_summary, main_root, output_root)
    for key, entry in manifest["models"].items():
        spec = next(s for s in MAIN_MATRIX if s.key == key)
        base_cfg = load_config(spec.config_path)
        epochs = int(base_cfg["epochs"])
        tuned_lr = entry["tuned_lr"]
        lr_tag = _lr_tag(tuned_lr)
        if entry["reused_main"]:
            for _seed_s, path_str in entry["runs"].items():
                rdir = Path(path_str)
                if not _is_done(rdir, epochs):
                    raise FileNotFoundError(
                        f"expected completed main run for lr reuse: {rdir}"
                    )
                print(f"[lr-tuned] reuse main {rdir}", flush=True)
            continue

        for seed_s, path_str in entry["runs"].items():
            seed = int(seed_s)
            rdir = Path(path_str)
            if skip_done and _is_done(rdir, epochs):
                print(f"[lr-tuned] skip done {rdir}", flush=True)
                continue
            # Reuse seed-0 probe run from run_lr_search.py if complete.
            probe_seed0 = probes_root / f"{key}_{lr_tag}" / f"seed{seed}"
            if (
                seed == 0
                and probe_seed0.resolve() != rdir.resolve()
                and _is_done(probe_seed0, epochs)
            ):
                rdir.parent.mkdir(parents=True, exist_ok=True)
                for item in probe_seed0.iterdir():
                    if item.is_file() and item.name != "predictions.npz":
                        shutil.copy2(item, rdir / item.name)
                print(
                    f"[lr-tuned] reused seed0 probe {probe_seed0} -> {rdir}",
                    flush=True,
                )
                continue
            overrides = {
                "lr": float(tuned_lr),
                "seed": seed,
                "output_dir": str(Path(output_root) / key),
            }
            cfg = load_config(spec.config_path, overrides)
            run_training(cfg, config_file=spec.config_path)
            print(f"[lr-tuned] trained {rdir}", flush=True)

    out_path = output_root / "tuned_manifest.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"tuned manifest saved -> {out_path}", flush=True)
    return manifest


def run_eval_phase(manifest: dict[str, Any], frozen_commit: str) -> None:
    """Evaluate each tuned run once on test after freezing."""
    for key, entry in manifest["models"].items():
        spec = next(s for s in MAIN_MATRIX if s.key == key)
        for seed_s, path_str in entry["runs"].items():
            rdir = Path(path_str)
            tm_path = rdir / "test_metrics.json"
            if tm_path.exists():
                print(f"[lr-tuned] eval exists, skip {tm_path}", flush=True)
                continue
            cfg = load_config(
                spec.config_path,
                {
                    "lr": entry["tuned_lr"],
                    "seed": int(seed_s),
                    "output_dir": str(rdir.parent),
                },
            )
            evaluate.run_evaluation(cfg, frozen_commit=frozen_commit)


def write_report(
    manifest: dict[str, Any], main_root: Path, tables_dir: Path
) -> Path:
    """Write tuned-lr test mean±s table and main unified-lr reference."""
    lines = [
        "| 模型 | 统一 lr=1e-3 test (%) | 各自 val 最优 lr | 调参后 test (%) "
        "(mean ± s, n=3, ddof=1) | 网格边界? |",
        "| --- | ---: | ---: | ---: | :---: |",
    ]
    rows_out = []
    for key in LR_PROBE_MODEL_KEYS:
        entry = manifest["models"][key]
        spec = next(s for s in MAIN_MATRIX if s.key == key)
        main_accs = []
        tuned_accs = []
        for s in spec.seeds:
            m_tm = main_root / key / f"seed{s}" / "test_metrics.json"
            main_accs.append(
                json.loads(m_tm.read_text(encoding="utf-8"))["test_acc"]
                * 100.0
            )
            t_tm = Path(entry["runs"][str(s)]) / "test_metrics.json"
            tuned_accs.append(
                json.loads(t_tm.read_text(encoding="utf-8"))["test_acc"]
                * 100.0
            )
        m0, s0 = mean_std(main_accs, ddof=1)
        m1, s1 = mean_std(tuned_accs, ddof=1)
        boundary_str = "是" if entry["at_grid_boundary"] else "否"
        lr_str = f"{entry['tuned_lr']:.0e}"
        lines.append(
            f"| {LABELS[key]} | {m0:.2f} ± {s0:.2f} | {lr_str} "
            f"| {m1:.2f} ± {s1:.2f} | {boundary_str} |"
        )
        rows_out.append(
            {
                "model": key,
                "main_lr": entry["base_lr"],
                "main_test_mean_pct": round(m0, 4),
                "main_test_std_pct": round(s0, 4),
                "tuned_lr": entry["tuned_lr"],
                "tuned_test_mean_pct": round(m1, 4),
                "tuned_test_std_pct": round(s1, 4),
                "at_grid_boundary": entry["at_grid_boundary"],
                "reused_main": entry["reused_main"],
            }
        )
    tables_dir.mkdir(parents=True, exist_ok=True)
    out_md = tables_dir / "lr_tuned.md"
    note = (
        "\n> 注：选择指标仅为 seed 0 的 best val acc（验证集），候选网格 "
        "{3e-4, 1e-3, 2e-3}；test 仅对冻结模型做一次评估。位于网格边界的 lr "
        "未排除更大/更小 lr 继续改善的可能。\n"
    )
    out_md.write_text("\n".join(lines) + "\n" + note, encoding="utf-8")
    csv_path = tables_dir / "lr_tuned.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows_out[0].keys()))
        writer.writeheader()
        writer.writerows(rows_out)
    print(f"lr tuned table saved -> {out_md}", flush=True)
    return out_md


def main(argv: list[str] | None = None) -> None:
    """CLI entry point for tuned-lr training, evaluation and reporting."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--phase", choices=("train", "eval", "report"), default="train"
    )
    parser.add_argument(
        "--probe-summary",
        default="results/lr_probes_v2/lr_probe_summary.json",
    )
    parser.add_argument("--probes-root", default="results/lr_probes_v2")
    parser.add_argument("--main-root", default="results/runs_v2")
    parser.add_argument("--output-root", default="results/runs_lr_tuned_v2")
    parser.add_argument("--tables-dir", default="results/tables")
    parser.add_argument("--frozen-commit", default=None)
    parser.add_argument("--no-skip-done", action="store_true")
    args = parser.parse_args(argv)

    output_root = Path(args.output_root)
    manifest_path = output_root / "tuned_manifest.json"
    if args.phase == "train":
        summary = json.loads(
            Path(args.probe_summary).read_text(encoding="utf-8")
        )
        run_train_phase(
            summary,
            Path(args.main_root),
            Path(args.probes_root),
            output_root,
            skip_done=not args.no_skip_done,
        )
    elif args.phase == "eval":
        if not args.frozen_commit:
            raise SystemExit("--phase eval requires --frozen-commit <SHA>")
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        run_eval_phase(manifest, args.frozen_commit)
    else:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        write_report(manifest, Path(args.main_root), Path(args.tables_dir))


if __name__ == "__main__":
    main()
