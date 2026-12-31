"""CIFAR-100 基线：CIFAR 版 ResNet-18 与 MobileNetV3-Small。"""

import torch.nn as nn

try:
    import timm
except ImportError:  # pragma: no cover - 仅 MobileNetV3 需要
    timm = None


class BasicBlock(nn.Module):
    """ResNet 基本残差块。"""

    expansion = 1

    def __init__(self, in_planes, planes, stride=1):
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
            planes, planes, kernel_size=3, stride=1, padding=1, bias=False
        )
        self.bn2 = nn.BatchNorm2d(planes)
        self.relu = nn.ReLU(inplace=True)
        self.shortcut = nn.Sequential()
        if stride != 1 or in_planes != planes:
            self.shortcut = nn.Sequential(
                nn.Conv2d(
                    in_planes, planes, kernel_size=1, stride=stride, bias=False
                ),
                nn.BatchNorm2d(planes),
            )

    def forward(self, x):
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        out = out + self.shortcut(x)
        return self.relu(out)


class ResNet18CIFAR(nn.Module):
    """CIFAR 版 ResNet-18：3x3 stem、无 maxpool、首层不降采样。"""

    def __init__(self, num_classes=100, width=1.0):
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

    def _make_layer(self, planes, blocks, stride):
        layers = [BasicBlock(self.in_planes, planes, stride)]
        self.in_planes = planes
        for _ in range(1, blocks):
            layers.append(BasicBlock(planes, planes, 1))
        return nn.Sequential(*layers)

    def forward(self, x):
        x = self.stem(x)
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)
        x = self.pool(x).flatten(1)
        return self.fc(x)


class MobileNetV3SmallCIFAR(nn.Module):
    """MobileNetV3-Small 的 CIFAR 版：timm 主干 + stem stride=1。"""

    def __init__(self, num_classes=100, width=1.0):
        super().__init__()
        if timm is None:  # pragma: no cover
            raise ImportError("timm is required for MobileNetV3SmallCIFAR")
        if width != 1.0:
            raise ValueError(
                "MobileNetV3-Small 仅支持 width=1.0（timm 无 small_125）"
            )
        self.net = timm.create_model(
            "mobilenetv3_small_100", pretrained=False, num_classes=num_classes
        )
        self.net.conv_stem.stride = (1, 1)

    def forward(self, x):
        return self.net(x)


class MobileNetV3LargeCIFAR(nn.Module):
    """MobileNetV3-Large 的 CIFAR 版（约 4.3M 参数，等容量对照）。"""

    def __init__(self, num_classes=100):
        super().__init__()
        if timm is None:  # pragma: no cover
            raise ImportError("timm is required for MobileNetV3LargeCIFAR")
        self.net = timm.create_model(
            "mobilenetv3_large_100", pretrained=False, num_classes=num_classes
        )
        self.net.conv_stem.stride = (1, 1)

    def forward(self, x):
        return self.net(x)


def build_model(name, num_classes=100, **kwargs):
    """按名称构建模型。

    Args:
        name: 模型名（如 efficientvim_m1、resnet18_cifar、
            mobilenetv3_small_cifar 等）。
        num_classes: 分类数。
        **kwargs: 透传给模型构造器（如 stem_strides、width）。

    Returns:
        未初始化的 nn.Module。

    Raises:
        ValueError: 未知模型名。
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
