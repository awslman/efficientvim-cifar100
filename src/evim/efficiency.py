"""效率测量：参数量、FLOPs、延迟、吞吐与 FP32/AMP 推理显存峰值。"""

import statistics
import time
from pathlib import Path
from typing import Any

import torch
from torch import nn
from torch.utils.flop_counter import FlopCounterMode

from evim.config import validate_config
from evim.models import build_model_from_config


def _is_cuda(device: str | torch.device) -> bool:
    return str(device).startswith("cuda") and torch.cuda.is_available()


def _sync(device: str | torch.device) -> None:
    if _is_cuda(device):
        torch.cuda.synchronize()


def count_params(model: nn.Module) -> int:
    """Count total model parameters.

    Args:
        model: PyTorch module.

    Returns:
        Total number of parameters (``numel`` sum).
    """
    return sum(p.numel() for p in model.parameters())


def count_flops(
    model: nn.Module, size: int = 32, device: str | torch.device = "cuda"
) -> int:
    """Count single-sample forward FLOPs via ``FlopCounterMode``.

    Convention: ``torch.utils.flop_counter.FlopCounterMode`` counts a multiply
    -accumulate (MAC) as 2 FLOPs; measured for input shape (1, 3, size, size)
    on one forward pass (not MACs). This is the project's single FLOPs source.

    Args:
        model: Model in eval or train mode (set to eval inside).
        size: Input spatial side length (32 for CIFAR-100).
        device: Device on which to run the dummy input.

    Returns:
        Integer FLOPs count.
    """
    model.eval()
    x = torch.randn(1, 3, size, size, device=device)
    with torch.no_grad(), FlopCounterMode(display=False) as counter:
        model(x)
    return counter.get_total_flops()


def measure_latency(
    model: nn.Module,
    size: int,
    batch: int,
    warmup: int = 100,
    iters: int = 300,
    device: str | torch.device = "cuda",
    amp: bool = False,
) -> dict[str, Any]:
    """Measure single-batch inference latency (median and sample std).

    Args:
        model: Model to benchmark.
        size: Input spatial size (H = W = ``size``).
        batch: Batch size.
        warmup: Number of untimed warmup iterations.
        iters: Number of timed iterations.
        device: Target device string (``cuda`` or ``cpu``).
        amp: Enable ``torch.amp.autocast('cuda', enabled=amp)``.

    Returns:
        Dict with ``batch``, ``amp``, ``median_ms``, ``mean_ms``, ``std_ms``
        (sample standard deviation, ``ddof=1``) and ``img_per_s``.
    """
    model.eval()
    x = torch.randn(batch, 3, size, size, device=device)
    with torch.no_grad():
        for _ in range(warmup):
            with torch.amp.autocast("cuda", enabled=amp):
                model(x)
        _sync(device)
        times: list[float] = []
        for _ in range(iters):
            start = time.perf_counter()
            with torch.amp.autocast("cuda", enabled=amp):
                model(x)
            _sync(device)
            times.append((time.perf_counter() - start) * 1e3)
    median = statistics.median(times)
    std_ms = statistics.stdev(times) if len(times) > 1 else 0.0
    return {
        "batch": batch,
        "amp": amp,
        "median_ms": round(median, 2),
        "mean_ms": round(statistics.mean(times), 2),
        "std_ms": round(std_ms, 2),
        "std_ddof": 1,
        "img_per_s": round(batch / median * 1e3, 1),
    }


def peak_memory(
    model: nn.Module,
    size: int,
    batch: int,
    device: str | torch.device = "cuda",
    amp: bool = False,
) -> float:
    """Measure peak allocated CUDA memory (MiB) for a forward pass.

    Protocol: FP32 (or AMP autocast when ``amp=True``), ``torch.no_grad()``,
    ``torch.cuda.max_memory_allocated`` after resetting peak stats before
    allocating the input tensor. Does not include optimizer/grad state.

    Args:
        model: Model to measure.
        size: Input spatial size.
        batch: Batch size.
        device: Must be a CUDA device (CUDA allocator metric).
        amp: Enable CUDA autocast during forward.

    Returns:
        Peak allocated memory in MiB (rounded to 0.1).

    Raises:
        RuntimeError: If CUDA is not available for ``device``.
    """
    if not _is_cuda(device):
        raise RuntimeError("peak_memory requires a CUDA device")
    model.eval()
    torch.cuda.reset_peak_memory_stats()
    x = torch.randn(batch, 3, size, size, device=device)
    with torch.no_grad(), torch.amp.autocast("cuda", enabled=amp):
        model(x)
    _sync(device)
    return round(torch.cuda.max_memory_allocated() / 2**20, 1)


def run_benchmark(
    config: dict[str, Any],
    warmup: int = 100,
    iters: int = 300,
    checkpoint: str | Path | None = None,
    cooldown_s: float = 0.2,
    batches: tuple[int, ...] = (1, 8, 32, 128),
) -> dict[str, Any]:
    """Benchmark one config and return a JSON-serializable summary.

    Args:
        config: Model/training config dict (model construction keys used).
        warmup: Warmup iterations per (batch, amp) point.
        iters: Timed iterations per point (300 recommended for stability).
        checkpoint: Optional trained ``best.pt`` path to load before timing
            (architecture latency is weight-independent, recorded for rigor).
        cooldown_s: Short pause between batch sizes to reduce thermal/load
            bursts on shared laptop GPUs.
        batches: Batch sizes to evaluate.

    Returns:
        Dict containing ``params_M``, ``flops_M``, FLOPs convention note,
        ``checkpoint_loaded``, ``weights_source``, ``latency``, FP32 and AMP
        ``peak_mem_*_MiB`` maps, and hardware/software metadata.
    """
    cfg = validate_config(config)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = build_model_from_config(cfg).to(device)
    checkpoint_loaded = False
    weights_source = "random_init (architecture identical to trained)"
    if checkpoint is not None:
        ckpt_path = Path(checkpoint)
        if not ckpt_path.exists():
            raise FileNotFoundError(f"checkpoint not found: {ckpt_path}")
        state = torch.load(ckpt_path, map_location=device, weights_only=True)
        model.load_state_dict(state["model"])
        checkpoint_loaded = True
        weights_source = str(ckpt_path)

    size = int(cfg.get("input_size", 32))
    latency: list[dict[str, Any]] = []
    for batch in batches:
        for amp in (False, True):
            latency.append(
                measure_latency(model, size, batch, warmup, iters, device, amp)
            )
        if cooldown_s > 0 and device == "cuda":
            time.sleep(cooldown_s)

    result: dict[str, Any] = {
        "model": cfg["model"],
        "params_M": round(count_params(model) / 1e6, 2),
        "flops_M": round(count_flops(model, size, device) / 1e6, 1),
        "flops_convention": (
            "FlopCounterMode single-sample forward (MAC=2 FLOPs)"
        ),
        "input_size": size,
        "iters": iters,
        "warmup": warmup,
        "checkpoint_loaded": checkpoint_loaded,
        "weights_source": weights_source,
        "device": device,
        "gpu": (
            torch.cuda.get_device_name(0)
            if torch.cuda.is_available()
            else "cpu"
        ),
        "torch": torch.__version__,
        "latency": latency,
        "peak_mem_MiB": {},
        "peak_mem_amp_MiB": {},
    }
    if _is_cuda(device):
        for batch in batches:
            result["peak_mem_MiB"][str(batch)] = peak_memory(
                model, size, batch, device, amp=False
            )
            result["peak_mem_amp_MiB"][str(batch)] = peak_memory(
                model, size, batch, device, amp=True
            )
    return result
