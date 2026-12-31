"""混淆矩阵、指标累积、随机种子、归一化变换等核心逻辑单测。"""

from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image

from evim.data import build_transforms, load_stats
from evim.evaluate import confusion_matrix
from evim.utils import AverageMeter, seed_everything

REPO_ROOT = Path(__file__).resolve().parents[2]


def test_confusion_matrix_exact_and_invariants() -> None:
    preds = np.array([0, 0, 1, 2, 2])
    labels = np.array([0, 1, 1, 2, 0])
    mat = confusion_matrix(preds, labels, 3)
    # labels 行：label=0 出现 2 次，其中 pred=0 一次、pred=2 一次
    expected = np.zeros((3, 3), dtype=np.int64)
    expected[0, 0] = 1
    expected[0, 2] = 1
    expected[1, 0] = 1
    expected[1, 1] = 1
    expected[2, 2] = 1
    np.testing.assert_array_equal(mat, expected)
    assert (mat.sum(axis=1) == np.bincount(labels, minlength=3)).all()
    assert (mat >= 0).all()


def test_average_meter_weighted_average() -> None:
    meter = AverageMeter()
    assert meter.avg == 0.0
    meter.update(1.0, n=2)
    meter.update(3.0, n=4)
    assert meter.avg == pytest.approx(14.0 / 6.0)


def test_seed_everything_reproducible() -> None:
    seed_everything(1234)
    seq1 = (float(torch.rand(1)), float(np.random.rand()))
    seed_everything(1234)
    seq2 = (float(torch.rand(1)), float(np.random.rand()))
    assert seq1 == seq2


def test_build_transforms_and_load_stats() -> None:
    mean, std = load_stats(REPO_ROOT / "data/splits/cifar100_stats.json")
    assert len(mean) == 3 and len(std) == 3
    train_tf, eval_tf = build_transforms(mean, std)
    pil = Image.fromarray(
        np.random.randint(0, 255, (32, 32, 3), dtype=np.uint8)
    )
    x_train = train_tf(pil)
    x_eval = eval_tf(pil)
    assert tuple(x_train.shape) == (3, 32, 32)
    assert tuple(x_eval.shape) == (3, 32, 32)
    assert torch.allclose(x_eval, eval_tf(pil))
