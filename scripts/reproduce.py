"""一键复现总入口（跨平台 Python，内部统一用 ``sys.executable`` 调子进程）。

快速冒烟自检（纯合成数据、纯 CPU 小模型）：
    python scripts/reproduce.py --mode smoke

完整复现（数据划分 -> 训练 -> bench -> 冻结评估 -> 汇总 -> 图表/误差分析）：
    python scripts/reproduce.py --mode full --frozen-commit <SHA>
"""

import argparse
import subprocess
import sys
import time
from pathlib import Path
from unittest import mock

import torch
from torch.utils.data import TensorDataset

import evim.evaluate as evaluate_mod
import evim.train as train_mod

REPO_ROOT = Path(__file__).resolve().parents[1]


def _run_step(script: str, *script_args: str) -> None:
    cmd = [sys.executable, str(REPO_ROOT / "scripts" / script), *script_args]
    print("[reproduce] running:", " ".join(cmd), flush=True)
    subprocess.run(cmd, check=True, cwd=REPO_ROOT)


def run_smoke(output_dir: Path) -> Path:
    """Run a 2-epoch tiny CPU train + evaluation smoke on synthetic tensors.

    Uses random synthetic images/labels to verify pipeline mechanics without
    downloading data or using a GPU; accuracy is expected to be near chance.

    Args:
        output_dir: Output root for the smoke experiment group.

    Returns:
        Smoke run directory ``<output_dir>/seed0``.
    """
    start = time.perf_counter()
    g = torch.Generator().manual_seed(42)
    num_classes = 4
    train_ds = TensorDataset(
        torch.randn(64, 3, 32, 32, generator=g),
        torch.randint(0, num_classes, (64,), generator=g),
    )
    val_ds = TensorDataset(
        torch.randn(32, 3, 32, 32, generator=g),
        torch.randint(0, num_classes, (32,), generator=g),
    )
    test_ds = TensorDataset(
        torch.randn(32, 3, 32, 32, generator=g),
        torch.randint(0, num_classes, (32,), generator=g),
    )
    ds_tuple = (train_ds, val_ds, test_ds)
    cfg = {
        "model": "resnet18_cifar",
        "width": 0.125,
        "num_classes": num_classes,
        "data_root": "unused (synthetic smoke data)",
        "split_file": "unused",
        "stats_file": "unused",
        "epochs": 2,
        "batch_size": 16,
        "num_workers": 0,
        "lr": 1e-3,
        "weight_decay": 0.01,
        "warmup_epochs": 0,
        "label_smoothing": 0.1,
        "amp": False,
        "seed": 0,
        "output_dir": str(output_dir),
    }
    with (
        mock.patch.object(
            train_mod, "build_datasets", lambda *a, **k: ds_tuple
        ),
        mock.patch.object(
            evaluate_mod, "build_datasets", lambda *a, **k: ds_tuple
        ),
    ):
        run_dir = train_mod.run_training(cfg, config_file="reproduce_smoke")
        head = train_mod.git_commit() or "0" * 40
        # Smoke uses synthetic tensors only; pin commit probe to the recorded
        # value so smoke also works when unpacked from a non-git ZIP/archive.
        with mock.patch.object(evaluate_mod, "git_commit", lambda: head):
            test_metrics = evaluate_mod.run_evaluation(
                cfg, frozen_commit=head, allow_dirty=True, overwrite=True
            )

    required = [
        "best.pt",
        "last.pt",
        "metrics.json",
        "config.yaml",
        "run_meta.json",
        "test_metrics.json",
    ]
    for name in required:
        if not (run_dir / name).exists():
            raise RuntimeError(f"smoke artifact missing: {run_dir / name}")
    best_val = test_metrics["val_acc"]
    test_acc = test_metrics["test_acc"]
    elapsed = time.perf_counter() - start
    print(
        f"[reproduce smoke OK] dir={run_dir} best_val_acc={best_val:.4f} "
        f"test_acc={test_acc:.4f} elapsed={elapsed:.1f}s",
        flush=True,
    )
    print(
        "note: smoke uses synthetic random data/labels (chance acc ~0.25); "
        "it verifies code mechanics, not model accuracy.",
        flush=True,
    )
    return run_dir


def run_full(frozen_commit: str, output_root: str) -> None:
    """Execute full pipeline via ``sys.executable`` subprocesses."""
    tar_path = REPO_ROOT / "data/raw/cifar-100-python.tar.gz"
    if not tar_path.exists():
        _run_step("download_data.py", "--root", "data/raw")
    _run_step("make_splits.py", "--seed", "0")
    _run_step(
        "run_matrix.py",
        "--skip-done",
        "--resume",
        "--output-root",
        output_root,
    )
    _run_step(
        "bench.py",
        "--all",
        "--iters",
        "300",
        "--runs-root",
        output_root,
        "--load-best",
        "--out",
        "results/tables/bench_all.json",
    )
    _run_step(
        "run_eval.py",
        "--frozen-commit",
        frozen_commit,
        "--output-root",
        output_root,
    )
    _run_step("export_evidence.py", "--runs-root", output_root)
    _run_step("summary.py", "--metrics-dir", "results/metrics")
    _run_step("make_figures.py")
    _run_step(
        "analyze_errors.py",
        "--metrics-dir",
        "results/metrics",
        "--runs-root",
        output_root,
    )
    _run_step("make_architecture_fig.py")
    _run_step("render_formulas.py")


def main(argv: list[str] | None = None) -> None:
    """Parse reproduce CLI arguments and run smoke or full pipeline."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("smoke", "full"), default="smoke")
    parser.add_argument(
        "--frozen-commit", default=None, help="required for --mode full"
    )
    parser.add_argument("--output-root", default="results/runs_v2")
    parser.add_argument(
        "--smoke-dir", default="results/smoke", help="smoke output root"
    )
    args = parser.parse_args(argv)

    if args.mode == "smoke":
        run_smoke(Path(args.smoke_dir))
        return

    if not args.frozen_commit:
        raise SystemExit("--mode full requires --frozen-commit <commit SHA>")
    run_full(args.frozen_commit, args.output_root)


if __name__ == "__main__":
    main()
