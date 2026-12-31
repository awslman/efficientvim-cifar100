"""通用工具：随机种子固定、指标累积器与日志器。"""

import logging
import os
import random
import sys
from pathlib import Path

import numpy as np
import torch


def seed_everything(seed: int) -> int:
    """Seed Python, NumPy, PyTorch and CUDA for reproducible runs.

    Also sets ``PYTHONHASHSEED``, enables cuDNN deterministic algorithms and
    disables cuDNN autotuning benchmark.

    Args:
        seed: Non-negative random seed.

    Returns:
        The seed that was set.
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    return seed


class AverageMeter:
    """Running sample-weighted average accumulator."""

    def __init__(self) -> None:
        self.total = 0.0
        self.count = 0

    def update(self, value: float, n: int = 1) -> None:
        """Accumulate ``value`` with sample weight ``n``.

        Args:
            value: Mean metric value over the batch of size ``n``.
            n: Number of samples in the batch.
        """
        self.total += float(value) * n
        self.count += n

    @property
    def avg(self) -> float:
        """Weighted average so far (0.0 when no samples seen)."""
        return self.total / self.count if self.count else 0.0


def get_logger(
    name: str, log_file: str | Path | None = None
) -> logging.Logger:
    """Build a logger writing UTF-8 to console and optionally to a file.

    Args:
        name: Logger name (existing handlers are replaced to avoid duplicates).
        log_file: Optional file path for UTF-8 log output.

    Returns:
        Configured ``logging.Logger`` instance.
    """
    logger = logging.getLogger(name)
    logger.setLevel(logging.INFO)
    logger.handlers.clear()
    formatter = logging.Formatter("%(asctime)s | %(levelname)s | %(message)s")
    stream = logging.StreamHandler(sys.stdout)
    stream.setFormatter(formatter)
    logger.addHandler(stream)
    if log_file is not None:
        Path(log_file).parent.mkdir(parents=True, exist_ok=True)
        file_handler = logging.FileHandler(log_file, encoding="utf-8")
        file_handler.setFormatter(formatter)
        logger.addHandler(file_handler)
    logger.propagate = False
    return logger
