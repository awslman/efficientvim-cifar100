"""CIFAR-100 数据加载、固定划分、通道归一化与 DataLoader 构建。"""

import json
from pathlib import Path
from typing import Any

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


def load_split(split_path: str | Path) -> dict[str, Any]:
    """Read a split JSON containing train/val/test index lists.

    Args:
        split_path: Path to split JSON file.

    Returns:
        Dict with keys ``train``, ``val``, ``test`` (and ``seed``).
    """
    with Path(split_path).open(encoding="utf-8") as handle:
        return json.load(handle)


def load_stats(
    stats_path: str | Path,
) -> tuple[tuple[float, ...], tuple[float, ...]]:
    """Read channel mean/std tuple pair (ignores extra metadata keys).

    Args:
        stats_path: Path to normalization stats JSON file.

    Returns:
        ``(mean, std)`` as two 3-tuples.
    """
    with Path(stats_path).open(encoding="utf-8") as handle:
        stats = json.load(handle)
    return tuple(stats["mean"]), tuple(stats["std"])


class IndexedDataset(Dataset):
    """Subset view selecting fixed ``indices`` from a base dataset.

    Args:
        base: Underlying dataset returning ``(image, label)``.
        indices: Fixed list of sample indices into ``base``.
        transform: Callable transforming each image.
    """

    def __init__(
        self, base: Dataset, indices: list[int], transform: Any
    ) -> None:
        self.base = base
        self.indices = list(indices)
        self.transform = transform

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, item: int) -> tuple[Any, int]:
        """Return transformed item at ``indices[item]``."""
        image, label = self.base[self.indices[item]]
        return self.transform(image), label


def build_transforms(
    mean: tuple[float, ...] | list[float],
    std: tuple[float, ...] | list[float],
) -> tuple[transforms.Compose, transforms.Compose]:
    """Build train (random crop/flip + normalize) and eval transforms.

    Args:
        mean: Per-channel normalization mean.
        std: Per-channel normalization std.

    Returns:
        ``(train_transform, eval_transform)``.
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


def _build_base(root: str | Path) -> tuple[Dataset, Dataset]:
    """Build full official train (50k) and test (10k) base datasets."""
    tar_path = Path(root) / "cifar-100-python.tar.gz"
    if tar_path.exists():
        base = CIFAR100Tar(tar_path)
        train_ds = CIFAR100TarDataset(
            base.train[b"data"], base.train[b"fine_labels"]
        )
        test_ds = CIFAR100TarDataset(
            base.test[b"data"], base.test[b"fine_labels"]
        )
        return train_ds, test_ds
    train_full = datasets.CIFAR100(root, train=True, download=False)
    test_full = datasets.CIFAR100(root, train=False, download=False)
    return train_full, test_full


def build_datasets(
    root: str | Path, split_path: str | Path, stats_path: str | Path
) -> tuple[Dataset, Dataset, Dataset]:
    """Build ``(train, val, test)`` datasets using fixed split and stats.

    Args:
        root: CIFAR-100 data directory (reads tar.gz if present).
        split_path: Fixed train/val/test split JSON path.
        stats_path: Train-fitted normalization stats JSON path.

    Returns:
        Tuple of train, validation and official test datasets.
    """
    split = load_split(split_path)
    mean, std = load_stats(stats_path)
    train_tf, eval_tf = build_transforms(mean, std)
    train_base, test_base = _build_base(root)
    train_ds = IndexedDataset(train_base, split["train"], train_tf)
    val_ds = IndexedDataset(train_base, split["val"], eval_tf)
    test_ds = IndexedDataset(test_base, split["test"], eval_tf)
    return train_ds, val_ds, test_ds


def build_loaders(
    datasets_: tuple[Dataset, Dataset, Dataset],
    batch_size: int,
    num_workers: int = 2,
    pin_memory: bool | None = None,
) -> tuple[DataLoader, DataLoader, DataLoader]:
    """Build DataLoaders for (train, val, test) datasets.

    Args:
        datasets_: Tuple ``(train_ds, val_ds, test_ds)``.
        batch_size: Mini-batch size (train uses ``drop_last=True``).
        num_workers: DataLoader worker processes (0 = main process).
        pin_memory: Pin host memory for faster H2D copy (defaults to CUDA
            availability).

    Returns:
        Tuple ``(train_loader, val_loader, test_loader)``.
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
