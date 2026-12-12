"""CIFAR-100 数据加载与固定划分。"""

import json
from pathlib import Path

import torch
from torch.utils.data import DataLoader, Dataset
from torchvision import datasets, transforms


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


def build_datasets(root, split_path, stats_path):
    """构建 train/val/test 数据集。

    Args:
        root: CIFAR-100 原始数据目录。
        split_path: 划分文件路径。
        stats_path: 归一化统计量路径。

    Returns:
        (train_dataset, val_dataset, test_dataset)。
    """
    split = load_split(split_path)
    mean, std = load_stats(stats_path)
    train_tf, eval_tf = build_transforms(mean, std)
    train_full = datasets.CIFAR100(root, train=True, download=False)
    test_full = datasets.CIFAR100(root, train=False, download=False)
    train_ds = IndexedDataset(train_full, split["train"], train_tf)
    val_ds = IndexedDataset(train_full, split["val"], eval_tf)
    test_ds = IndexedDataset(test_full, split["test"], eval_tf)
    return train_ds, val_ds, test_ds


def build_loaders(
    datasets_,
    batch_size,
    num_workers=2,
    pin_memory=None,
):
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
    common = {"batch_size": batch_size, "num_workers": num_workers, "pin_memory": pin_memory}
    return (
        DataLoader(train_ds, shuffle=True, drop_last=True, **common),
        DataLoader(val_ds, shuffle=False, **common),
        DataLoader(test_ds, shuffle=False, **common),
    )
