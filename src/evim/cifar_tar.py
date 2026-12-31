"""从 tar.gz 直接读取 CIFAR-100，绕过 Windows 解压权限问题。"""

import pickle
import tarfile
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms


class CIFAR100Tar:
    """In-memory view of CIFAR-100 stored inside its official tar.gz archive.

    Args:
        tar_path: Path to ``cifar-100-python.tar.gz``.
    """

    train: dict[Any, Any]
    test: dict[Any, Any]
    meta: dict[Any, Any]

    def __init__(self, tar_path: str | Path) -> None:
        self.tar_path = str(tar_path)
        with tarfile.open(self.tar_path) as tar:
            self.train = self._load(tar, "cifar-100-python/train")
            self.test = self._load(tar, "cifar-100-python/test")
            self.meta = self._load(tar, "cifar-100-python/meta")

    @staticmethod
    def _load(tar: tarfile.TarFile, name: str) -> dict[Any, Any]:
        member = tar.extractfile(name)
        if member is None:
            raise KeyError(f"archive member missing: {name}")
        return pickle.load(member, encoding="bytes")


class CIFAR100TarDataset(Dataset):
    """Dataset over flat CIFAR-100 arrays reshaped to 32x32 RGB PIL images.

    Args:
        images: Image array of shape (N, 3072) in CIFAR R-then-G-then-B order.
        labels: Integer fine labels of length N.
        transform: Optional torchvision transform applied to PIL images.
    """

    def __init__(
        self,
        images: np.ndarray,
        labels: list[int] | np.ndarray,
        transform: transforms.Compose | None = None,
    ) -> None:
        self.images = images
        self.labels = labels
        self.transform = transform

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, index: int) -> tuple[Any, int]:
        """Return ``(transform(image), label)`` for sample ``index``."""
        image = self.images[index].reshape(3, 32, 32).transpose(1, 2, 0)
        pil_img = Image.fromarray(image)
        out: Any = (
            self.transform(pil_img) if self.transform is not None else pil_img
        )
        return out, int(self.labels[index])
