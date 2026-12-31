"""划分与归一化统计模块测试。"""

import json
from pathlib import Path

import numpy as np
import pytest

from evim.data import compute_normalization_stats, load_split

REPO_ROOT = Path(__file__).resolve().parents[2]


def test_split_file_balances() -> None:
    split_path = REPO_ROOT / "data/splits/cifar100_seed0.json"
    split = load_split(split_path)
    assert len(split["train"]) == 45000
    assert len(split["val"]) == 5000
    assert len(split["test"]) == 10000
    assert not set(split["train"]) & set(split["val"])
    assert len(set(split["train"] + split["val"])) == 50000
    # test 为官方测试集索引 0..9999，与训练/验证使用的官方训练集索引空间分离
    assert split["test"] == list(range(10000))
    assert all(0 <= i < 50000 for i in split["val"])


def test_normalization_stats_channel_order_sensitive() -> None:
    # 构造 2 张 CIFAR 扁平布局 (N, 3072) 图像：图0 纯 R=255，图1 R=0,G=255,B=0
    img0 = np.concatenate(
        [
            np.full(1024, 255, dtype=np.uint8),
            np.zeros(1024, dtype=np.uint8),
            np.zeros(1024, dtype=np.uint8),
        ]
    )
    img1 = np.concatenate(
        [
            np.zeros(1024, dtype=np.uint8),
            np.full(1024, 255, dtype=np.uint8),
            np.zeros(1024, dtype=np.uint8),
        ]
    )
    data = np.stack([img0, img1])

    mean, std = compute_normalization_stats(data, [0])
    assert mean == pytest.approx([1.0, 0.0, 0.0], abs=1e-6)
    assert std == pytest.approx([0.0, 0.0, 0.0], abs=1e-6)

    mean, std = compute_normalization_stats(data, [0, 1])
    assert mean == pytest.approx([0.5, 0.5, 0.0], abs=1e-6)
    assert std == pytest.approx([0.5, 0.5, 0.0], abs=1e-6)


def test_saved_stats_use_full_train_and_rgb_channels() -> None:
    stats_path = REPO_ROOT / "data/splits/cifar100_stats.json"
    stats = json.loads(stats_path.read_text(encoding="utf-8"))
    mean, std = stats["mean"], stats["std"]
    assert stats["num_samples"] == 45000
    assert mean[0] > mean[1] > mean[2], f"RGB channel order wrong: {mean}"
    assert mean == pytest.approx([0.50746, 0.48698, 0.44109], abs=2e-4)
    assert std == pytest.approx([0.26729, 0.25639, 0.27620], abs=2e-4)
