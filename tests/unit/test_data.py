"""划分与数据模块测试。"""

import pytest

from evim.data import load_split


def test_split_file_balances():
    try:
        split = load_split("data/splits/cifar100_seed0.json")
    except FileNotFoundError:
        pytest.skip("split file not generated yet")
    assert len(split["train"]) == 45000
    assert len(split["val"]) == 5000
    assert len(split["test"]) == 10000
    assert not set(split["train"]) & set(split["val"])
    assert len(set(split["train"] + split["val"])) == 50000
