"""模型实现：EfficientViM（课程适配版）、CIFAR 基线与 HSM 消融。"""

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
    "ConvMixer",
    "replace_hsm",
]
