"""通用工具：可复现性、日志、指标累积。"""

import logging
import os
import random
import sys
from pathlib import Path

import numpy as np
import torch


def seed_everything(seed):
    """固定 Python/NumPy/Torch/CUDA 随机种子。

    Args:
        seed: 随机种子。

    Returns:
        实际使用的种子。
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
    """滑动窗口均值统计。"""

    def __init__(self):
        self.total = 0.0
        self.count = 0

    def update(self, value, n=1):
        self.total += float(value) * n
        self.count += n

    @property
    def avg(self):
        return self.total / self.count if self.count else 0.0


def get_logger(name, log_file=None):
    """构建同时输出到控制台与文件的 logger。

    Args:
        name: logger 名称。
        log_file: 日志文件路径，None 表示只输出到控制台。

    Returns:
        logging.Logger 实例。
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
