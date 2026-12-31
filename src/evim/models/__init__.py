"""模型实现：EfficientViM（课程适配版）、CIFAR 基线与 HSM 消融。"""

from typing import Any

import torch.nn as nn

from .ablation import ConvMixer, replace_hsm
from .baselines import (
    MobileNetV3LargeCIFAR,
    MobileNetV3SmallCIFAR,
    ResNet18CIFAR,
    build_model,
)
from .efficientvim import (
    EfficientViM,
    efficientvim_m1,
    efficientvim_m2,
    efficientvim_m3,
    efficientvim_m4,
)

__all__ = [
    "EfficientViM",
    "efficientvim_m1",
    "efficientvim_m2",
    "efficientvim_m3",
    "efficientvim_m4",
    "ResNet18CIFAR",
    "MobileNetV3SmallCIFAR",
    "MobileNetV3LargeCIFAR",
    "build_model",
    "build_model_from_config",
    "ConvMixer",
    "replace_hsm",
]


def build_model_from_config(config: dict[str, Any]) -> nn.Module:
    """Build a model (and optional HSM ablation) from a validated config.

    Centralizes ``stem_strides``/``width`` extraction and ``ablate_hsm``
    replacement so training, evaluation and benchmarking share one builder.

    Args:
        config: Validated configuration mapping.

    Returns:
        Instantiated ``nn.Module`` on CPU (caller moves to target device).
    """
    model_kwargs: dict[str, Any] = {}
    if "stem_strides" in config:
        model_kwargs["stem_strides"] = tuple(config["stem_strides"])
    if "width" in config:
        model_kwargs["width"] = config["width"]
    model = build_model(
        config["model"],
        num_classes=int(config["num_classes"]),
        **model_kwargs,
    )
    if config.get("ablate_hsm"):
        replace_hsm(model)
    return model
