"""生成 CIFAR-100 固定划分与归一化统计量。

用法：
    python scripts/make_splits.py --seed 0
"""

import argparse
import json
import random
from pathlib import Path

import numpy as np

from evim.cifar_tar import CIFAR100Tar
from evim.data import compute_normalization_stats


def main() -> None:
    """生成 train/val/test 划分 JSON 与全训练子集通道统计量。"""
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", default="data/raw")
    parser.add_argument("--out-dir", default="data/splits")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--val-ratio", type=float, default=0.1)
    args = parser.parse_args()

    root = Path(args.root)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    tar_path = root / "cifar-100-python.tar.gz"
    if not tar_path.exists():
        raise SystemExit(f"missing dataset: {tar_path}")
    base = CIFAR100Tar(tar_path)
    train_data = base.train[b"data"]
    train_targets = np.asarray(base.train[b"fine_labels"])
    n_test = len(base.test[b"fine_labels"])

    rng = random.Random(args.seed)
    all_indices = list(range(len(train_targets)))
    rng.shuffle(all_indices)
    n_val = int(len(all_indices) * args.val_ratio)
    val_indices = sorted(all_indices[:n_val])
    train_indices = sorted(all_indices[n_val:])

    val_targets = train_targets[val_indices]
    unique_val = set(np.unique(val_targets).tolist())
    assert unique_val == set(range(100)), "val 未覆盖全部类别"
    assert not set(train_indices) & set(val_indices), "train/val 重叠"

    split = {
        "seed": args.seed,
        "train": train_indices,
        "val": val_indices,
        "test": list(range(n_test)),
    }
    split_path = out_dir / f"cifar100_seed{args.seed}.json"
    with split_path.open("w", encoding="utf-8") as handle:
        json.dump(split, handle)

    # 使用全部训练子集索引（45,000）估计每通道统计量，不触碰 val/test。
    mean, std = compute_normalization_stats(train_data, train_indices)
    stats_path = out_dir / "cifar100_stats.json"
    with stats_path.open("w", encoding="utf-8") as handle:
        json.dump(
            {
                "mean": mean,
                "std": std,
                "num_samples": len(train_indices),
                "split_seed": args.seed,
                "ddof": 0,
            },
            handle,
            indent=2,
        )

    print(f"train={len(train_indices)} val={len(val_indices)} test={n_test}")
    print(f"mean={mean} std={std}")
    print(f"split -> {split_path}")
    print(f"stats -> {stats_path}")


if __name__ == "__main__":
    main()
