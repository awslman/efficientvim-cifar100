"""按统一实验清单串行训练（支持跳过已完成、断点续训与输出根目录隔离）。

用法：
    python scripts/run_matrix.py --skip-done --resume
        --output-root results/runs_v2
"""

import argparse
import json
from pathlib import Path

from evim.config import load_config
from evim.experiments import MAIN_MATRIX
from evim.train import run_training


def _is_done(run_dir: Path, epochs: int) -> bool:
    metrics_path = run_dir / "metrics.json"
    if not metrics_path.exists():
        return False
    data = json.loads(metrics_path.read_text(encoding="utf-8"))
    return len(data.get("history", [])) >= epochs


def main() -> None:
    """Run the main experiment matrix serially."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--skip-done", action="store_true")
    parser.add_argument(
        "--resume",
        action="store_true",
        help="resume incomplete runs from last.pt instead of restarting",
    )
    parser.add_argument("--only", default=None, help="filter by key substring")
    parser.add_argument(
        "--output-root",
        default=None,
        help="override output_dir root (writes <root>/<key>/seed<s>)",
    )
    args = parser.parse_args()

    plan = []
    for spec in MAIN_MATRIX:
        if args.only and args.only not in spec.key:
            continue
        for seed in spec.seeds:
            plan.append((spec, seed))

    for index, (spec, seed) in enumerate(plan, start=1):
        overrides: dict = {"seed": seed}
        if args.output_root:
            overrides["output_dir"] = str(Path(args.output_root) / spec.key)
        config = load_config(spec.config_path, overrides)
        run_dir = Path(config["output_dir"]) / f"seed{seed}"
        done = _is_done(run_dir, int(config["epochs"]))

        if args.skip_done and done:
            print(
                f"[{index}/{len(plan)}] skip done {spec.key} seed={seed}",
                flush=True,
            )
            continue

        last_pt = run_dir / "last.pt"
        do_resume = bool(args.resume and last_pt.exists() and not done)
        print(
            f"[{index}/{len(plan)}] train {spec.key} seed={seed} "
            f"resume={do_resume} -> {run_dir}",
            flush=True,
        )
        run_training(
            config,
            resume=True if do_resume else None,
            config_file=spec.config_path,
        )

    print("all scheduled training runs finished", flush=True)


if __name__ == "__main__":
    main()
