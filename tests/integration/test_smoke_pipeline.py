"""端到端集成冒烟测试：纯 CPU、内存合成数据、不联网、数秒至数十秒内完成。"""

import json
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F
from torch.utils.data import TensorDataset

import evim.evaluate as evaluate_mod
import evim.train as train_mod
from evim.models import build_model
from evim.models.ablation import replace_hsm

NUM_CLASSES = 4


def test_end_to_end_cpu_smoke(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Tiny CPU 1-epoch train + frozen test evaluation pipeline smoke test."""
    # 强制在 CPU 上跑冒烟测试（与 CI ubuntu CPU 环境一致，且不依赖 GPU）
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)

    g = torch.Generator().manual_seed(7)
    train_ds = TensorDataset(
        torch.randn(64, 3, 32, 32, generator=g),
        torch.randint(0, NUM_CLASSES, (64,), generator=g),
    )
    val_ds = TensorDataset(
        torch.randn(32, 3, 32, 32, generator=g),
        torch.randint(0, NUM_CLASSES, (32,), generator=g),
    )
    test_ds = TensorDataset(
        torch.randn(32, 3, 32, 32, generator=g),
        torch.randint(0, NUM_CLASSES, (32,), generator=g),
    )
    ds_tuple = (train_ds, val_ds, test_ds)
    monkeypatch.setattr(train_mod, "build_datasets", lambda *a, **k: ds_tuple)
    monkeypatch.setattr(
        evaluate_mod, "build_datasets", lambda *a, **k: ds_tuple
    )
    monkeypatch.setattr(evaluate_mod, "git_commit", lambda: "f" * 40)
    monkeypatch.setattr(evaluate_mod, "_tracked_files_dirty", lambda: False)

    cfg = {
        "model": "resnet18_cifar",
        "width": 0.125,
        "num_classes": NUM_CLASSES,
        "data_root": "unused",
        "split_file": "unused",
        "stats_file": "unused",
        "epochs": 1,
        "batch_size": 16,
        "num_workers": 0,
        "lr": 1e-3,
        "weight_decay": 0.01,
        "warmup_epochs": 0,
        "label_smoothing": 0.1,
        "amp": False,
        "seed": 0,
        "output_dir": str(tmp_path / "runs"),
    }

    run_dir = train_mod.run_training(
        cfg, output_dir=tmp_path / "runs", config_file="smoke.yaml"
    )
    for name in (
        "best.pt",
        "last.pt",
        "metrics.json",
        "config.yaml",
        "run_meta.json",
        "train.log",
    ):
        assert (run_dir / name).exists(), f"missing artifact: {name}"

    metrics = json.loads(
        (run_dir / "metrics.json").read_text(encoding="utf-8")
    )
    assert len(metrics["history"]) == 1
    assert 0.0 <= metrics["summary"]["best_val_acc"] <= 1.0

    test_metrics = evaluate_mod.run_evaluation(cfg, frozen_commit="f" * 40)
    assert 0.0 <= test_metrics["val_acc"] <= 1.0
    assert 0.0 <= test_metrics["test_acc"] <= 1.0
    assert (run_dir / "test_metrics.json").exists()
    assert (run_dir / "confusion.npy").exists()
    assert (run_dir / "predictions.npz").exists()


def test_efficientvim_and_ablation_forward_backward_integration() -> None:
    """EfficientViM and ablated model forward+backward on synthetic batch."""
    for ablate in (False, True):
        model = build_model(
            "efficientvim_m1", num_classes=100, stem_strides=(2, 2)
        )
        if ablate:
            assert replace_hsm(model) == 6
        model.train()
        images = torch.randn(2, 3, 32, 32)
        labels = torch.tensor([1, 50])
        logits = model(images)
        assert logits.shape == (2, 100)
        loss = F.cross_entropy(logits, labels)
        assert torch.isfinite(loss)
        loss.backward()
        has_grad = any(
            p.grad is not None and torch.isfinite(p.grad).all()
            for p in model.parameters()
            if p.grad is not None
        )
        assert has_grad
