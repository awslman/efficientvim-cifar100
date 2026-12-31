"""效率基准入口逻辑：单配置与全矩阵模式（供 CLI bench 与脚本共用）。"""

import argparse
import json
from pathlib import Path
from typing import Any

from evim.config import load_config
from evim.efficiency import run_benchmark
from evim.experiments import DEFAULT_SEEDS, MAIN_MATRIX


def run_matrix_benchmarks(
    iters: int = 300,
    warmup: int = 100,
    runs_root: str | Path | None = None,
    load_best: bool = False,
) -> dict[str, Any]:
    """Run efficiency benchmarks for every ``MAIN_MATRIX`` model.

    Args:
        iters: Timed iterations per latency point.
        warmup: Warmup iterations per latency point.
        runs_root: Optional experiment root to override ``output_dir`` in
            configs (used to locate ``best.pt`` when ``load_best`` is True).
        load_best: Load ``<runs_root>/<key>/seed0/best.pt`` when it exists
            and record ``checkpoint_loaded`` in each model entry.

    Returns:
        Mapping ``{experiment_key: benchmark_result_dict}``.
    """
    results: dict[str, Any] = {}
    for spec in MAIN_MATRIX:
        overrides: dict[str, Any] = {}
        if runs_root is not None:
            overrides["output_dir"] = str(Path(runs_root) / spec.key)
        cfg = load_config(spec.config_path, overrides)
        ckpt = None
        if load_best:
            root = Path(runs_root) if runs_root else Path(cfg["output_dir"])
            cand = root / spec.key / f"seed{DEFAULT_SEEDS[0]}" / "best.pt"
            if cand.exists():
                ckpt = cand
        results[spec.key] = run_benchmark(
            cfg, warmup=warmup, iters=iters, checkpoint=ckpt
        )
        print(
            f"[bench] {spec.key}: params={results[spec.key]['params_M']}M "
            f"FLOPs={results[spec.key]['flops_M']}M",
            flush=True,
        )
    return results


def main(argv: list[str] | None = None) -> dict[str, Any]:
    """CLI entry point for benchmarking one config or the whole matrix.

    Args:
        argv: Argument list (defaults to ``sys.argv[1:]``).

    Returns:
        Benchmark result mapping (keyed by config model name for single mode,
        by experiment key for ``--all``).

    Raises:
        SystemExit: If neither ``--config`` nor ``--all`` is supplied.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument(
        "--config", default=None, help="single YAML config path"
    )
    group.add_argument(
        "--all", action="store_true", help="benchmark MAIN_MATRIX models"
    )
    parser.add_argument("--out", default=None, help="output JSON file path")
    parser.add_argument("--warmup", type=int, default=100)
    parser.add_argument("--iters", type=int, default=300)
    parser.add_argument("--checkpoint", default=None)
    parser.add_argument(
        "--load-best",
        action="store_true",
        help="with --all, load seed0 best.pt from --runs-root when available",
    )
    parser.add_argument("--runs-root", default=None)
    args = parser.parse_args(argv)

    if args.all:
        results = run_matrix_benchmarks(
            iters=args.iters,
            warmup=args.warmup,
            runs_root=args.runs_root,
            load_best=args.load_best,
        )
        out_path = Path(args.out or "results/tables/bench_all.json")
    else:
        cfg = load_config(args.config)
        results = {
            cfg["model"]: run_benchmark(
                cfg,
                warmup=args.warmup,
                iters=args.iters,
                checkpoint=args.checkpoint,
            )
        }
        out_path = Path(args.out) if args.out else None

    text = json.dumps(results, ensure_ascii=False, indent=2)
    if out_path is not None:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(text + "\n", encoding="utf-8")
        print(f"saved benchmark results -> {out_path}")
    else:
        print(text)
    return results


if __name__ == "__main__":
    main()
