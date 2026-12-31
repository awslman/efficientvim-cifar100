"""CIFAR-100 tar.gz 内存读取与图像通道还原测试（构造微型 tar）。"""

import io
import pickle
import tarfile
from pathlib import Path

import numpy as np
from PIL import Image

from evim.cifar_tar import CIFAR100Tar, CIFAR100TarDataset


def _make_mini_cifar_tar(path: Path) -> None:
    train_data = np.zeros((2, 3072), dtype=np.uint8)
    # 第 0 张 R 平面全 255（第 0~1023 列），第 1 张 G 平面全 255
    train_data[0, :1024] = 255
    train_data[1, 1024:2048] = 255
    test_data = np.zeros((1, 3072), dtype=np.uint8)

    members = {
        "cifar-100-python/train": {
            b"data": train_data,
            b"fine_labels": [0, 1],
            b"coarse_labels": [0, 1],
        },
        "cifar-100-python/test": {
            b"data": test_data,
            b"fine_labels": [0],
            b"coarse_labels": [0],
        },
        "cifar-100-python/meta": {
            b"coarse_label_names": [f"sup{i}".encode() for i in range(20)],
            b"fine_label_names": [f"cls{i}".encode() for i in range(100)],
        },
    }
    with tarfile.open(path, "w:gz") as tar:
        for name, obj in members.items():
            raw = pickle.dumps(obj)
            info = tarfile.TarInfo(name=name)
            info.size = len(raw)
            tar.addfile(info, io.BytesIO(raw))


def test_cifar_tar_reads_and_reshapes_rgb(tmp_path: Path) -> None:
    tar_path = tmp_path / "mini-cifar.tar.gz"
    _make_mini_cifar_tar(tar_path)
    base = CIFAR100Tar(tar_path)
    assert len(base.train[b"fine_labels"]) == 2
    assert len(base.test[b"fine_labels"]) == 1
    assert base.meta[b"coarse_label_names"][0] == b"sup0"

    ds = CIFAR100TarDataset(base.train[b"data"], base.train[b"fine_labels"])
    assert len(ds) == 2
    img0, label0 = ds[0]
    assert isinstance(img0, Image.Image) and label0 == 0
    # R 通道像素必须为 255，验证 NCHW 还原无通道错位
    assert img0.getpixel((0, 0)) == (255, 0, 0)
    img1, label1 = ds[1]
    assert img1.getpixel((0, 0)) == (0, 255, 0) and label1 == 1


def test_build_datasets_from_mini_tar(tmp_path: Path) -> None:
    import json

    from evim.data import build_datasets, build_loaders

    tar_path = tmp_path / "raw" / "cifar-100-python.tar.gz"
    tar_path.parent.mkdir(parents=True)
    _make_mini_cifar_tar(tar_path)
    split_path = tmp_path / "split.json"
    split_path.write_text(
        json.dumps({"train": [0], "val": [1], "test": [0]}),
        encoding="utf-8",
    )
    stats_path = tmp_path / "stats.json"
    stats_path.write_text(
        json.dumps({"mean": [0.5, 0.5, 0.5], "std": [0.5, 0.5, 0.5]}),
        encoding="utf-8",
    )
    train_ds, val_ds, test_ds = build_datasets(
        tmp_path / "raw", split_path, stats_path
    )
    assert len(train_ds) == 1 and len(val_ds) == 1 and len(test_ds) == 1
    t_loader, v_loader, s_loader = build_loaders(
        (train_ds, val_ds, test_ds), batch_size=1, num_workers=0
    )
    x, y = next(iter(t_loader))
    assert x.shape == (1, 3, 32, 32) and int(y[0]) == 0
    assert len(v_loader) == 1 and len(s_loader) == 1
