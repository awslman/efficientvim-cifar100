"""CIFAR-100 基线模型：ResNet-18、MobileNetV3-Small / Large 与模型注册表。"""

from typing import Any

import timm
import torch
import torch.nn as nn


class BasicBlock(nn.Module):
    """ResNet basic residual block with two 3x3 convolutions.

    Args:
        in_planes: Input channels.
        planes: Output / bottleneck channels.
        stride: Stride of the first convolution.
    """

    expansion = 1

    def __init__(self, in_planes: int, planes: int, stride: int = 1) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(
            in_planes,
            planes,
            kernel_size=3,
            stride=stride,
            padding=1,
            bias=False,
        )
        self.bn1 = nn.BatchNorm2d(planes)
        self.conv2 = nn.Conv2d(
            planes,
            planes,
            kernel_size=3,
            stride=1,
            padding=1,
            bias=False,
        )
        self.bn2 = nn.BatchNorm2d(planes)
        self.relu = nn.ReLU(inplace=True)
        self.shortcut = nn.Sequential()
        if stride != 1 or in_planes != planes:
            self.shortcut = nn.Sequential(
                nn.Conv2d(
                    in_planes,
                    planes,
                    kernel_size=1,
                    stride=stride,
                    bias=False,
                ),
                nn.BatchNorm2d(planes),
            )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Apply residual block on input feature map."""
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        out = out + self.shortcut(x)
        return self.relu(out)


class ResNet18CIFAR(nn.Module):
    """CIFAR-style ResNet-18: 3x3 stem, no maxpool, first stage stride 1.

    Args:
        num_classes: Number of output classes.
        width: Channel multiplier applied to base widths (64, 128, 256, 512).
    """

    def __init__(self, num_classes: int = 100, width: float = 1.0) -> None:
        super().__init__()
        base = [
            int(64 * width),
            int(128 * width),
            int(256 * width),
            int(512 * width),
        ]
        self.in_planes = base[0]
        self.stem = nn.Sequential(
            nn.Conv2d(
                3, base[0], kernel_size=3, stride=1, padding=1, bias=False
            ),
            nn.BatchNorm2d(base[0]),
            nn.ReLU(inplace=True),
        )
        self.layer1 = self._make_layer(base[0], 2, stride=1)
        self.layer2 = self._make_layer(base[1], 2, stride=2)
        self.layer3 = self._make_layer(base[2], 2, stride=2)
        self.layer4 = self._make_layer(base[3], 2, stride=2)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Linear(base[3], num_classes)

    def _make_layer(
        self, planes: int, blocks: int, stride: int
    ) -> nn.Sequential:
        layers = [BasicBlock(self.in_planes, planes, stride)]
        self.in_planes = planes
        for _ in range(1, blocks):
            layers.append(BasicBlock(planes, planes, 1))
        return nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Compute logits (B, 3, 32, 32) -> (B, num_classes)."""
        x = self.stem(x)
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)
        x = self.pool(x).flatten(1)
        return self.fc(x)


class MobileNetV3SmallCIFAR(nn.Module):
    """MobileNetV3-Small adapted for CIFAR via stride-1 conv stem (timm).

    Args:
        num_classes: Number of output classes.
        width: Must be 1.0 (timm Small has fixed width multiplier).

    Raises:
        ValueError: If ``width != 1.0``.
    """

    def __init__(self, num_classes: int = 100, width: float = 1.0) -> None:
        super().__init__()
        if width != 1.0:
            raise ValueError(
                "MobileNetV3-Small only supports width=1.0 (timm)"
            )
        self.net = timm.create_model(
            "mobilenetv3_small_100",
            pretrained=False,
            num_classes=num_classes,
        )
        self.net.conv_stem.stride = (1, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Compute logits (B, 3, 32, 32) -> (B, num_classes)."""
        return self.net(x)


class MobileNetV3LargeCIFAR(nn.Module):
    """MobileNetV3-Large CIFAR adaptation (~4.33M params capacity control).

    Args:
        num_classes: Number of output classes.
        width: Must be 1.0 (fixed timm backbone).

    Raises:
        ValueError: If ``width != 1.0``.
    """

    def __init__(self, num_classes: int = 100, width: float = 1.0) -> None:
        super().__init__()
        if width != 1.0:
            raise ValueError(
                "MobileNetV3-Large only supports width=1.0 (timm)"
            )
        self.net = timm.create_model(
            "mobilenetv3_large_100",
            pretrained=False,
            num_classes=num_classes,
        )
        self.net.conv_stem.stride = (1, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Compute logits (B, 3, 32, 32) -> (B, num_classes)."""
        return self.net(x)


def build_model(name: str, num_classes: int = 100, **kwargs: Any) -> nn.Module:
    """Build a model by registry key.

    Args:
        name: Model key (e.g. ``efficientvim_m1``, ``resnet18_cifar``,
            ``mobilenetv3_small_cifar``, ``mobilenetv3_large_cifar``).
        num_classes: Number of output classes.
        **kwargs: Forwarded constructor kwargs (``stem_strides``, ``width``).

    Returns:
        Instantiated ``nn.Module`` (untrained, ``pretrained=False``).

    Raises:
        ValueError: If ``name`` is not in the model registry.
    """
    from evim.models.efficientvim import (
        efficientvim_m1,
        efficientvim_m2,
        efficientvim_m3,
        efficientvim_m4,
    )

    registry = {
        "efficientvim_m1": efficientvim_m1,
        "efficientvim_m2": efficientvim_m2,
        "efficientvim_m3": efficientvim_m3,
        "efficientvim_m4": efficientvim_m4,
        "resnet18_cifar": ResNet18CIFAR,
        "mobilenetv3_small_cifar": MobileNetV3SmallCIFAR,
        "mobilenetv3_large_cifar": MobileNetV3LargeCIFAR,
    }
    if name not in registry:
        raise ValueError(f"unknown model: {name}")
    return registry[name](num_classes=num_classes, **kwargs)
