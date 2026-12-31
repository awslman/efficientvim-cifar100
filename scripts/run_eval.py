"""对冻结 commit 后的全部主实验 run 做一次性测试集评估。

用法：
    python scripts/run_eval.py --frozen-commit <commit SHA>
        --output-root results/runs_v2
"""

import argparse
from pathlib import Path

from evim import evaluate
from evim.config import load_config
from evim.experiments import MAIN_MATRIX


def main() -> None:
    """Evaluate all matrix runs against an explicit frozen commit."""
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--frozen-commit",
        required=True,
        help="explicit frozen commit SHA (must equal current git HEAD)",
    )
    parser.add_argument(
        "--output-root",
        default=None,
        help="override runs root (<root>/<key>/seed<s>)",
    )
    parser.add_argument("--only", default=None)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--allow-dirty", action="store_true")
    args = parser.parse_args()

    for spec in MAIN_MATRIX:
        if args.only and args.only not in spec.key:
            continue
        for seed in spec.seeds:
            overrides: dict = {"seed": seed}
            if args.output_root:
                overrides["output_dir"] = str(
                    Path(args.output_root) / spec.key
                )
            cfg = load_config(spec.config_path, overrides)
            print(
                f"evaluate {spec.key} seed={seed} "
                f"at commit {args.frozen_commit}",
                flush=True,
            )
            evaluate.run_evaluation(
                cfg,
                frozen_commit=args.frozen_commit,
                overwrite=args.overwrite,
                allow_dirty=args.allow_dirty,
            )
    print("all frozen test evaluations finished", flush=True)


if __name__ == "__main__":
    main()
