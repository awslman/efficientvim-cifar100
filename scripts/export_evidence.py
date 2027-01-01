"""把每次训练的轻量原始证据收集到 ``results/metrics/`` 供版本控制入库。

只复制小文件（config.yaml、metrics.json、test_metrics.json、run_meta.json、
train.log、confusion.npy），不复制大权重 ``*.pt`` 与 ``predictions.npz``。
"""

import argparse
import json
import shutil
from pathlib import Path

from evim.experiments import MAIN_MATRIX

EVIDENCE_FILES: tuple[str, ...] = (
    "config.yaml",
    "metrics.json",
    "test_metrics.json",
    "run_meta.json",
    "train.log",
    "confusion.npy",
)


def export_evidence(
    runs_root: str | Path,
    out_dir: str | Path = "results/metrics",
    only_test_done: bool = False,
    keys: list[str] | None = None,
) -> dict:
    """Copy lightweight run evidence into a git-trackable directory.

    Args:
        runs_root: Root containing ``<exp_key>/seed<s>/`` run directories.
        out_dir: Destination directory (tracked in Git).
        only_test_done: Only export runs with ``test_metrics.json``.
        keys: Optional subset of experiment keys (defaults to ``MAIN_MATRIX``).

    Returns:
        Summary dict with file counts and per-run metadata.
    """
    root = Path(runs_root)
    dest_root = Path(out_dir)
    exported_runs = []
    copied_files = 0
    total_bytes = 0
    selected = set(keys) if keys is not None else None

    for spec in MAIN_MATRIX:
        if selected is not None and spec.key not in selected:
            continue
        for seed in spec.seeds:
            src_dir = root / spec.key / f"seed{seed}"
            if not src_dir.exists():
                raise FileNotFoundError(
                    f"missing run directory: {src_dir} (run training first)"
                )
            test_json = src_dir / "test_metrics.json"
            if only_test_done and not test_json.exists():
                continue
            dst_dir = dest_root / spec.key / f"seed{seed}"
            dst_dir.mkdir(parents=True, exist_ok=True)
            copied = []
            for fname in EVIDENCE_FILES:
                src_file = src_dir / fname
                if not src_file.exists():
                    if fname in (
                        "config.yaml",
                        "metrics.json",
                        "run_meta.json",
                    ):
                        raise FileNotFoundError(
                            f"missing required evidence: {src_file}"
                        )
                    continue
                shutil.copy2(src_file, dst_dir / fname)
                copied_files += 1
                total_bytes += (dst_dir / fname).stat().st_size
                copied.append(fname)
            meta = json.loads(
                (dst_dir / "run_meta.json").read_text(encoding="utf-8")
            )
            test_acc = None
            if (dst_dir / "test_metrics.json").exists():
                tm = json.loads(
                    (dst_dir / "test_metrics.json").read_text(encoding="utf-8")
                )
                test_acc = tm["test_acc"]
            exported_runs.append(
                {
                    "exp": spec.key,
                    "seed": seed,
                    "commit": meta.get("commit"),
                    "test_acc": test_acc,
                    "files": copied,
                }
            )

    summary = {
        "runs_root": str(runs_root),
        "num_runs": len(exported_runs),
        "num_files": copied_files,
        "total_bytes": total_bytes,
        "runs": exported_runs,
    }
    dest_root.mkdir(parents=True, exist_ok=True)
    (dest_root / "export_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(
        f"exported {len(exported_runs)} runs / {copied_files} files "
        f"({total_bytes / 1024**2:.2f} MB) -> {dest_root}"
    )
    return summary


def main() -> None:
    """CLI wrapper for ``export_evidence``."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--runs-root", default="results/runs_v2")
    parser.add_argument("--out-dir", default="results/metrics")
    parser.add_argument("--only-test-done", action="store_true")
    parser.add_argument(
        "--keys",
        nargs="+",
        default=None,
        help="optional subset of MAIN_MATRIX keys to export",
    )
    args = parser.parse_args()
    export_evidence(
        args.runs_root, args.out_dir, args.only_test_done, keys=args.keys
    )


if __name__ == "__main__":
    main()
