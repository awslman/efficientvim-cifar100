"""CIFAR-100 数据加载与固定划分。

优先从 data/raw/cifar-100-python.tar.gz 直接读入内存
（Windows 解压受限时可用）。
"""

import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset
from torchvision import datasets, transforms

from evim.cifar_tar import CIFAR100Tar, CIFAR100TarDataset


def compute_normalization_stats(
    images_uint8: np.ndarray, indices: list[int] | np.ndarray
) -> tuple[list[float], list[float]]:
    """Compute per-channel RGB mean and std on training indices only.

    CIFAR-100 raw rows have shape (N, 3072) laid out as 1024 R, 1024 G,
    1024 B values, so they must be reshaped to (N, 3, 32, 32) before
    averaging over spatial dimensions (never ``reshape(-1, 3)``).

    Args:
        images_uint8: Raw image array of shape (N, 3072) or (N, 3, 32, 32).
        indices: Training sample indices used to fit statistics (only train
            split indices may be passed; never val or test indices).

    Returns:
        Tuple ``(mean, std)`` of three-element lists in R, G, B order. ``std``
        is the population standard deviation across selected pixels.

    Raises:
        ValueError: If ``indices`` is empty or image layout is unsupported.
    """
    if len(indices) == 0:
        raise ValueError("indices must be non-empty for normalization stats")
    selected = np.asarray(images_uint8)[indices]
    if selected.ndim == 2 and selected.shape[1] == 3072:
        chw = selected.reshape(-1, 3, 32, 32)
    elif selected.ndim == 4 and selected.shape[1] == 3:
        chw = selected
    else:
        raise ValueError(f"unsupported image shape: {selected.shape}")
    sample = chw.astype(np.float32) / 255.0
    mean = sample.mean(axis=(0, 2, 3)).tolist()
    std = sample.std(axis=(0, 2, 3)).tolist()
    return mean, std


def load_split(split_path):
    """读取划分文件。

    Args:
        split_path: 划分 JSON 路径。

    Returns:
        包含 train/val/test 索引的字典。
    """
    with Path(split_path).open(encoding="utf-8") as handle:
        return json.load(handle)


def load_stats(stats_path):
    """读取训练集归一化统计量。

    Args:
        stats_path: 统计量 JSON 路径。

    Returns:
        (mean, std) 两个三元组。
    """
    with Path(stats_path).open(encoding="utf-8") as handle:
        stats = json.load(handle)
    return tuple(stats["mean"]), tuple(stats["std"])


class IndexedDataset(Dataset):
    """按索引从基础数据集取样本，并应用 transform。"""

    def __init__(self, base, indices, transform):
        self.base = base
        self.indices = list(indices)
        self.transform = transform

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, item):
        image, label = self.base[self.indices[item]]
        return self.transform(image), label


def build_transforms(mean, std):
    """构建训练/评估 transform。

    Args:
        mean: 归一化均值。
        std: 归一化标准差。

    Returns:
        (train_transform, eval_transform)。
    """
    train_tf = transforms.Compose(
        [
            transforms.RandomCrop(32, padding=4),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
            transforms.Normalize(mean, std),
        ]
    )
    eval_tf = transforms.Compose(
        [
            transforms.ToTensor(),
            transforms.Normalize(mean, std),
        ]
    )
    return train_tf, eval_tf


def _build_base(root):
    """构建 train/test 基础数据集。

    Args:
        root: 数据根目录（data/raw）。

    Returns:
        (train_dataset, test_dataset)。
    """
    tar_path = Path(root) / "cifar-100-python.tar.gz"
    if tar_path.exists():
        base = CIFAR100Tar(tar_path)
        return CIFAR100TarDataset(
            base.train[b"data"], base.train[b"fine_labels"]
        ), (CIFAR100TarDataset(base.test[b"data"], base.test[b"fine_labels"]))
    train_full = datasets.CIFAR100(root, train=True, download=False)
    test_full = datasets.CIFAR100(root, train=False, download=False)
    return train_full, test_full


def build_datasets(root, split_path, stats_path):
    """构建 train/val/test 数据集。

    Args:
        root: CIFAR-100 数据根目录。
        split_path: 划分文件路径。
        stats_path: 归一化统计量路径。

    Returns:
        (train_dataset, val_dataset, test_dataset)。
    """
    split = load_split(split_path)
    mean, std = load_stats(stats_path)
    train_tf, eval_tf = build_transforms(mean, std)
    train_base, test_base = _build_base(root)
    train_ds = IndexedDataset(train_base, split["train"], train_tf)
    val_ds = IndexedDataset(train_base, split["val"], eval_tf)
    test_ds = IndexedDataset(test_base, split["test"], eval_tf)
    return train_ds, val_ds, test_ds


def build_loaders(datasets_, batch_size, num_workers=2, pin_memory=None):
    """构建 DataLoader。

    Args:
        datasets_: (train, val, test) 数据集三元组。
        batch_size: 批大小。
        num_workers: DataLoader 进程数。
        pin_memory: 是否锁页内存，None 表示自动判断。

    Returns:
        (train_loader, val_loader, test_loader)。
    """
    train_ds, val_ds, test_ds = datasets_
    if pin_memory is None:
        pin_memory = torch.cuda.is_available()
    common = {
        "batch_size": batch_size,
        "num_workers": num_workers,
        "pin_memory": pin_memory,
    }
    return (
        DataLoader(train_ds, shuffle=True, drop_last=True, **common),
        DataLoader(val_ds, shuffle=False, **common),
        DataLoader(test_ds, shuffle=False, **common),
    )
