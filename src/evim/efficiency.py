"""效率测量：参数量、FLOPs、延迟、吞吐、显存峰值。"""

import statistics
import time

import torch
from torch.utils.flop_counter import FlopCounterMode


def count_params(model):
    """统计参数量。

    Args:
        model: 模型。

    Returns:
        参数总数。
    """
    return sum(p.numel() for p in model.parameters())


def count_flops(model, size=32, device="cuda"):
    """用 FlopCounterMode 统计单样本 FLOPs。

    Args:
        model: 模型。
        size: 输入边长。
        device: 设备。

    Returns:
        FLOPs（int）。
    """
    model.eval()
    x = torch.randn(1, 3, size, size, device=device)
    with torch.no_grad(), FlopCounterMode(display=False) as counter:
        model(x)
    return counter.get_total_flops()


def measure_latency(
    model,
    size,
    batch,
    warmup=100,
    iters=100,
    device="cuda",
    amp=False,
):
    """测量推理延迟。

    Args:
        model: 模型。
        size: 输入边长。
        batch: 批大小。
        warmup: 预热次数。
        iters: 计时次数。
        device: 设备。
        amp: 是否使用 AMP。

    Returns:
        延迟统计字典（毫秒）。
    """
    model.eval()
    x = torch.randn(batch, 3, size, size, device=device)
    with torch.no_grad():
        for _ in range(warmup):
            with torch.amp.autocast("cuda", enabled=amp):
                model(x)
        torch.cuda.synchronize()
        times = []
        for _ in range(iters):
            start = time.perf_counter()
            with torch.amp.autocast("cuda", enabled=amp):
                model(x)
            torch.cuda.synchronize()
            times.append((time.perf_counter() - start) * 1e3)
    median = statistics.median(times)
    return {
        "batch": batch,
        "amp": amp,
        "median_ms": round(median, 2),
        "mean_ms": round(statistics.mean(times), 2),
        "std_ms": round(statistics.pstdev(times), 2),
        "img_per_s": round(batch / median * 1e3, 1),
    }


def peak_memory(model, size, batch, device="cuda"):
    """测量推理显存峰值。

    Args:
        model: 模型。
        size: 输入边长。
        batch: 批大小。
        device: 设备。

    Returns:
        显存峰值（MiB）。
    """
    model.eval()
    torch.cuda.reset_peak_memory_stats()
    x = torch.randn(batch, 3, size, size, device=device)
    with torch.no_grad():
        model(x)
    return round(torch.cuda.max_memory_allocated() / 2**20, 1)
