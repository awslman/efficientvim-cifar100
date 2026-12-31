"""训练断点恢复、配置落盘与冻结测试评估防呆测试（纯 CPU 小模型）。"""

import json
from pathlib import Path

import pytest
import torch
import yaml
from torch.utils.data import TensorDataset

import evim.evaluate as evaluate_mod
import evim.train as train_mod

NUM_CLASSES = 4


@pytest.fixture()
def tiny_data(monkeypatch: pytest.MonkeyPatch) -> tuple:
    generator = torch.Generator().manual_seed(123)
    train_ds = TensorDataset(
        torch.randn(24, 3, 32, 32, generator=generator),
        torch.randint(0, NUM_CLASSES, (24,), generator=generator),
    )
    val_ds = TensorDataset(
        torch.randn(8, 3, 32, 32, generator=generator),
        torch.randint(0, NUM_CLASSES, (8,), generator=generator),
    )
    test_ds = TensorDataset(
        torch.randn(8, 3, 32, 32, generator=generator),
        torch.randint(0, NUM_CLASSES, (8,), generator=generator),
    )
    ds_tuple = (train_ds, val_ds, test_ds)
    monkeypatch.setattr(train_mod, "build_datasets", lambda *a, **k: ds_tuple)
    monkeypatch.setattr(
        evaluate_mod, "build_datasets", lambda *a, **k: ds_tuple
    )
    return ds_tuple


def _cfg(tmp_path: Path, epochs: int, tag: str = "part") -> dict:
    return {
        "model": "resnet18_cifar",
        "width": 0.125,
        "num_classes": NUM_CLASSES,
        "data_root": "unused",
        "split_file": "unused",
        "stats_file": "unused",
        "epochs": epochs,
        "batch_size": 8,
        "lr": 1e-3,
        "weight_decay": 0.01,
        "warmup_epochs": 1,
        "label_smoothing": 0.0,
        "amp": False,
        "num_workers": 0,
        "seed": 0,
        "output_dir": str(tmp_path / tag),
    }


def test_resume_checkpoint_matches_uninterrupted(
    tmp_path: Path, tiny_data: tuple
) -> None:
    full_root = train_mod.run_training(
        _cfg(tmp_path, 2, "full"), config_file="full.yaml"
    )
    part_cfg = _cfg(tmp_path, 1, "part")
    run_dir = train_mod.run_training(part_cfg, config_file="part.yaml")
    part_cfg["epochs"] = 2
    train_mod.run_training(part_cfg, resume=True, config_file="part.yaml")

    full_metrics = json.loads(
        (full_root / "metrics.json").read_text(encoding="utf-8")
    )
    part_metrics = json.loads(
        (run_dir / "metrics.json").read_text(encoding="utf-8")
    )
    assert len(part_metrics["history"]) == 2
    assert part_metrics["history"][1]["train_loss"] == pytest.approx(
        full_metrics["history"][1]["train_loss"], abs=2e-3
    )

    last_state = torch.load(
        run_dir / "last.pt", map_location="cpu", weights_only=False
    )
    assert last_state["epoch"] == 1
    for key in ("optimizer", "scheduler", "rng_states", "history"):
        assert key in last_state

    saved_cfg = yaml.safe_load(
        (run_dir / "config.yaml").read_text(encoding="utf-8")
    )
    assert isinstance(saved_cfg, dict) and saved_cfg["epochs"] == 2

    meta = json.loads((run_dir / "run_meta.json").read_text(encoding="utf-8"))
    assert "part.yaml" in meta["command"]
    assert "python" in meta and "cudnn" in meta

    # best.pt 可被 weights_only=True 安全加载
    best_state = torch.load(
        run_dir / "best.pt", map_location="cpu", weights_only=True
    )
    assert "model" in best_state

    with pytest.raises(ValueError, match="finished"):
        train_mod.run_training(part_cfg, resume=True)


def test_frozen_eval_guards(
    tmp_path: Path, tiny_data: tuple, monkeypatch: pytest.MonkeyPatch
) -> None:
    train_mod.run_training(_cfg(tmp_path, 1), config_file="c.yaml")
    cfg = _cfg(tmp_path, 1)
    fake_commit = "deadbeefcafebabe1234567890abcdef12345678"
    monkeypatch.setattr(evaluate_mod, "git_commit", lambda: fake_commit)
    monkeypatch.setattr(evaluate_mod, "_tracked_files_dirty", lambda: False)

    metrics = evaluate_mod.run_evaluation(cfg, frozen_commit=fake_commit)
    assert 0.0 <= metrics["test_acc"] <= 1.0
    assert len(metrics["checkpoint_sha256"]) == 16
    assert metrics["dirty_worktree"] is False
    metrics_path = tmp_path / "part" / "seed0" / "test_metrics.json"
    first_text = metrics_path.read_text(encoding="utf-8")

    # 默认拒绝重复评估覆盖
    with pytest.raises(SystemExit, match="already exists"):
        evaluate_mod.run_evaluation(cfg, frozen_commit=fake_commit)
    assert metrics_path.read_text(encoding="utf-8") == first_text

    # 脏工作区默认拒绝评估且不覆盖已有结果
    monkeypatch.setattr(evaluate_mod, "_tracked_files_dirty", lambda: True)
    with pytest.raises(SystemExit, match="dirty"):
        evaluate_mod.run_evaluation(cfg, frozen_commit=fake_commit)
    assert metrics_path.read_text(encoding="utf-8") == first_text

    # --allow-dirty + --overwrite 显式确认后写入告警
    dirty_metrics = evaluate_mod.run_evaluation(
        cfg, frozen_commit=fake_commit, allow_dirty=True, overwrite=True
    )
    assert dirty_metrics["dirty_worktree"] is True

    # commit 不匹配直接拒绝
    with pytest.raises(SystemExit, match="mismatch"):
        evaluate_mod.run_evaluation(cfg, frozen_commit="0" * 40)
