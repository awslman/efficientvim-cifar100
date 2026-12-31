"""配置白名单与范围校验测试。"""

from pathlib import Path

import pytest
import yaml

from evim.config import load_config, validate_config

REPO_ROOT = Path(__file__).resolve().parents[2]


def _base_config() -> dict:
    return {
        "model": "efficientvim_m1",
        "num_classes": 100,
        "data_root": "data/raw",
        "split_file": "data/splits/cifar100_seed0.json",
        "stats_file": "data/splits/cifar100_stats.json",
        "epochs": 100,
        "batch_size": 128,
        "lr": 1e-3,
        "weight_decay": 0.05,
        "seed": 0,
        "output_dir": "results/raw/demo",
        "ablate_hsm": True,
    }


def test_valid_config_fills_defaults() -> None:
    cfg = validate_config(_base_config(), overrides={"seed": 2})
    assert cfg["seed"] == 2
    assert cfg["ablate_hsm"] is True
    assert cfg["label_smoothing"] == 0.1


def test_unknown_key_raises_and_lists_name() -> None:
    bad = _base_config()
    bad["ablate_hsm_typo"] = True
    with pytest.raises(ValueError, match="ablate_hsm_typo"):
        validate_config(bad)


def test_missing_required_key_raises() -> None:
    bad = _base_config()
    del bad["lr"]
    with pytest.raises(ValueError, match="missing required"):
        validate_config(bad)


@pytest.mark.parametrize(
    ("key", "value"),
    [("lr", 0), ("epochs", 0), ("label_smoothing", 1.0), ("batch_size", -1)],
)
def test_invalid_ranges_raise(key: str, value: float) -> None:
    bad = _base_config()
    bad[key] = value
    with pytest.raises(ValueError):
        validate_config(bad)


def test_load_real_yaml_config() -> None:
    path = REPO_ROOT / "configs/cifar100_efficientvim_m1.yaml"
    cfg = load_config(path, {"seed": 5})
    assert cfg["stem_strides"] == [2, 2]
    assert cfg["seed"] == 5
    dumped = yaml.safe_dump(cfg, sort_keys=False)
    assert "model:" in dumped and yaml.safe_load(dumped) == cfg
