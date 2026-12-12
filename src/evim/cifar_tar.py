"""从 tar.gz 直接读取 CIFAR-100，绕过 Windows 解压权限问题。"""

import pickle
import tarfile

from PIL import Image
from torch.utils.data import Dataset


class CIFAR100Tar:
    """CIFAR-100 tar.gz 的内存视图。"""

    def __init__(self, tar_path):
        self.tar_path = str(tar_path)
        with tarfile.open(self.tar_path) as tar:
            self.train = self._load(tar, "cifar-100-python/train")
            self.test = self._load(tar, "cifar-100-python/test")
            self.meta = self._load(tar, "cifar-100-python/meta")

    @staticmethod
    def _load(tar, name):
        return pickle.load(tar.extractfile(name), encoding="bytes")


class CIFAR100TarDataset(Dataset):
    """基于内存数组的 CIFAR-100 数据集。"""

    def __init__(self, images, labels, transform=None):
        self.images = images
        self.labels = labels
        self.transform = transform

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, index):
        image = self.images[index].reshape(3, 32, 32).transpose(1, 2, 0)
        image = Image.fromarray(image)
        if self.transform is not None:
            image = self.transform(image)
        return image, int(self.labels[index])
