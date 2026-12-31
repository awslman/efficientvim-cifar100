"""效率模块单测（CPU 可跑部分与参数/文件校验）。"""

from pathlib import Path

import pytest
import torch
from torch import nn

from evim.efficiency import (
    count_flops,
    count_params,
    measure_latency,
    peak_memory,
    run_benchmark,
)
from evim.models import build_model


def test_count_params_and_flops_cpu() -> None:
    lin = nn.Linear(4, 3)
    assert count_params(lin) == 15
    conv = nn.Conv2d(3, 4, 3, padding=1, bias=False)
    f1 = count_flops(conv, size=8, device="cpu")
    f2 = count_flops(conv, size=8, device="cpu")
    assert isinstance(f1, int) and f1 > 0 and f1 == f2


def test_measure_latency_cpu_and_peak_memory_guard() -> None:
    conv = nn.Conv2d(3, 4, 3, padding=1)
    stats = measure_latency(
        conv, size=32, batch=2, warmup=1, iters=5, device="cpu", amp=False
    )
    assert stats["median_ms"] > 0
    assert stats["std_ms"] >= 0 and stats["std_ddof"] == 1
    assert stats["img_per_s"] > 0
    with pytest.raises(RuntimeError, match="CUDA"):
        peak_memory(conv, size=32, batch=2, device="cpu")


def test_run_benchmark_cpu_with_and_without_checkpoint(
    tmp_path: Path,
) -> None:
    cfg = {
        "model": "resnet18_cifar",
        "width": 0.125,
        "num_classes": 4,
        "data_root": "d",
        "split_file": "s",
        "stats_file": "t",
        "epochs": 1,
        "batch_size": 4,
        "lr": 1e-3,
        "weight_decay": 0.0,
        "seed": 0,
        "output_dir": str(tmp_path / "out"),
        "input_size": 32,
    }
    res = run_benchmark(cfg, warmup=1, iters=3, cooldown_s=0, batches=(1,))
    assert res["params_M"] > 0 and res["flops_M"] > 0
    assert res["checkpoint_loaded"] is False
    assert len(res["latency"]) == 2

    ckpt_path = tmp_path / "ckpt.pt"
    model = build_model("resnet18_cifar", num_classes=4, width=0.125)
    torch.save({"model": model.state_dict()}, ckpt_path)
    res2 = run_benchmark(
        cfg,
        warmup=1,
        iters=3,
        checkpoint=ckpt_path,
        cooldown_s=0,
        batches=(1,),
    )
    assert res2["checkpoint_loaded"] is True

    with pytest.raises(FileNotFoundError):
        run_benchmark(
            cfg,
            warmup=1,
            iters=3,
            checkpoint=tmp_path / "missing.pt",
            batches=(1,),
        )
