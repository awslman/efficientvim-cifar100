"""EfficientViM building blocks adapted from official EfficientViM utils.

Source: https://github.com/mlvlab/EfficientViM
File: classification/models/utils.py
File SHA256: 367c4d7d308d1c5981dd91d95c51110944547ef0c2edf5259df19c942f1546ce
Upstream commit: 304340cb9c339b61669250d058525c9cdadd5e93
Upstream commit date: 2025-04-22 (branch main)
License: MIT License, Copyright (c) 2024 MLVLab
Full license text: LICENSES/EfficientViM-LICENSE.txt

Local modifications relative to upstream:
1. ``Stem`` gained ``stem_strides`` parameter: official ``(2, 2, 2, 2)`` branch
   unchanged; added course ``(2, 2)`` branch with channel sequence
   ``in_dim -> dim//4 -> dim`` (instead of 4-stage ``dim//8 -> dim//4 -> dim//2
   -> dim``).
2. ``super()`` Python 3 style, Ruff 79-column formatting, type annotations
   and Google-style docstrings. All module names, parameter shapes and
   forward formulas are unchanged.
"""

import torch
import torch.nn as nn
from timm.layers import SqueezeExcite


class LayerNorm2D(nn.Module):
    """LayerNorm over channels of a 4D tensor (B, C, H, W).

    Args:
        num_channels: Number of input channels C.
        eps: Variance epsilon for numerical stability.
        affine: Whether to use learnable affine scale and shift.
    """

    def __init__(
        self, num_channels: int, eps: float = 1e-5, affine: bool = True
    ) -> None:
        super().__init__()
        self.num_channels = num_channels
        self.eps = eps
        self.affine = affine

        if self.affine:
            self.weight = nn.Parameter(torch.ones(1, num_channels, 1, 1))
            self.bias = nn.Parameter(torch.zeros(1, num_channels, 1, 1))
        else:
            self.register_parameter("weight", None)
            self.register_parameter("bias", None)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Normalize channels of (B, C, H, W) tensor."""
        mean = x.mean(dim=1, keepdim=True)
        var = x.var(dim=1, keepdim=True, unbiased=False)
        x_normalized = (x - mean) / torch.sqrt(var + self.eps)
        if self.affine:
            x_normalized = x_normalized * self.weight + self.bias
        return x_normalized


class LayerNorm1D(nn.Module):
    """LayerNorm over channels of a 3D tensor (B, C, L).

    Args:
        num_channels: Number of input channels C.
        eps: Variance epsilon for numerical stability.
        affine: Whether to use learnable affine scale and shift.
    """

    def __init__(
        self, num_channels: int, eps: float = 1e-5, affine: bool = True
    ) -> None:
        super().__init__()
        self.num_channels = num_channels
        self.eps = eps
        self.affine = affine

        if self.affine:
            self.weight = nn.Parameter(torch.ones(1, num_channels, 1))
            self.bias = nn.Parameter(torch.zeros(1, num_channels, 1))
        else:
            self.register_parameter("weight", None)
            self.register_parameter("bias", None)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Normalize channels of ``x`` of shape (B, C, L) -> (B, C, L)."""
        mean = x.mean(dim=1, keepdim=True)
        var = x.var(dim=1, keepdim=True, unbiased=False)
        x_normalized = (x - mean) / torch.sqrt(var + self.eps)
        if self.affine:
            x_normalized = x_normalized * self.weight + self.bias
        return x_normalized


class ConvLayer2D(nn.Module):
    """2D convolution with optional normalization and activation.

    Args:
        in_dim: Input channels.
        out_dim: Output channels.
        kernel_size: Kernel size (square).
        stride: Convolution stride.
        padding: Zero padding.
        dilation: Dilation factor.
        groups: Convolution groups (``groups=out_dim`` gives depthwise).
        norm: Normalization layer class (``None`` to disable).
        act_layer: Activation layer class (``None`` to disable).
        bn_weight_init: Initial constant value for normalization weight.

    Note:
        Convolution ``bias`` is disabled (``bias=False``).
    """

    def __init__(
        self,
        in_dim: int,
        out_dim: int,
        kernel_size: int = 3,
        stride: int = 1,
        padding: int = 0,
        dilation: int = 1,
        groups: int = 1,
        norm: type[nn.Module] | None = nn.BatchNorm2d,
        act_layer: type[nn.Module] | None = nn.ReLU,
        bn_weight_init: float = 1,
    ) -> None:
        super().__init__()
        self.conv = nn.Conv2d(
            in_dim,
            out_dim,
            kernel_size=(kernel_size, kernel_size),
            stride=(stride, stride),
            padding=(padding, padding),
            dilation=(dilation, dilation),
            groups=groups,
            bias=False,
        )
        self.norm = norm(num_features=out_dim) if norm else None
        self.act = act_layer() if act_layer else None

        if self.norm is not None:
            torch.nn.init.constant_(self.norm.weight, bn_weight_init)
            torch.nn.init.constant_(self.norm.bias, 0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Apply conv, optional norm and act to (B, C_in, H, W) tensor."""
        x = self.conv(x)
        if self.norm is not None:
            x = self.norm(x)
        if self.act is not None:
            x = self.act(x)
        return x


class ConvLayer1D(nn.Module):
    """1D convolution with optional normalization and activation.

    Args:
        in_dim: Input channels.
        out_dim: Output channels.
        kernel_size: Kernel size.
        stride: Convolution stride.
        padding: Zero padding.
        dilation: Dilation factor.
        groups: Convolution groups.
        norm: Normalization layer class (``None`` to disable).
        act_layer: Activation layer class (``None`` to disable).
        bn_weight_init: Initial constant value for normalization weight.
    """

    def __init__(
        self,
        in_dim: int,
        out_dim: int,
        kernel_size: int = 3,
        stride: int = 1,
        padding: int = 0,
        dilation: int = 1,
        groups: int = 1,
        norm: type[nn.Module] | None = nn.BatchNorm1d,
        act_layer: type[nn.Module] | None = nn.ReLU,
        bn_weight_init: float = 1,
    ) -> None:
        super().__init__()
        self.conv = nn.Conv1d(
            in_dim,
            out_dim,
            kernel_size=kernel_size,
            stride=stride,
            padding=padding,
            dilation=dilation,
            groups=groups,
            bias=False,
        )
        self.norm = norm(num_features=out_dim) if norm else None
        self.act = act_layer() if act_layer else None

        if self.norm is not None:
            torch.nn.init.constant_(self.norm.weight, bn_weight_init)
            torch.nn.init.constant_(self.norm.bias, 0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Apply conv, optional norm and act to (B, C_in, L) tensor."""
        x = self.conv(x)
        if self.norm is not None:
            x = self.norm(x)
        if self.act is not None:
            x = self.act(x)
        return x


class FFN(nn.Module):
    """Two-layer 1x1 convolutional feed-forward network.

    Args:
        in_dim: Input and output channel count.
        dim: Hidden channel width of the bottleneck expansion.
    """

    def __init__(self, in_dim: int, dim: int) -> None:
        super().__init__()
        self.fc1 = ConvLayer2D(in_dim, dim, 1)
        self.fc2 = ConvLayer2D(
            dim, in_dim, 1, act_layer=None, bn_weight_init=0
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Apply FFN to feature map (B, C, H, W) -> (B, C, H, W)."""
        return self.fc2(self.fc1(x))


class Stem(nn.Module):
    """Configurable-stride convolutional stem.

    Args:
        in_dim: Input image channels.
        dim: Output channel dimension.
        stem_strides: Stride tuple. Default ``(2, 2, 2, 2)`` is the official
            16x downsampling; course CIFAR setting uses ``(2, 2)`` (4x
            downsampling) so stage 0 input resolution is 8x8.

    Raises:
        ValueError: If ``stem_strides`` is not one of the supported tuples.
    """

    def __init__(
        self,
        in_dim: int = 3,
        dim: int = 96,
        stem_strides: tuple[int, ...] = (2, 2, 2, 2),
    ) -> None:
        super().__init__()
        strides = tuple(stem_strides)
        if strides == (2, 2, 2, 2):
            self.conv = nn.Sequential(
                ConvLayer2D(
                    in_dim, dim // 8, kernel_size=3, stride=2, padding=1
                ),
                ConvLayer2D(
                    dim // 8,
                    dim // 4,
                    kernel_size=3,
                    stride=2,
                    padding=1,
                ),
                ConvLayer2D(
                    dim // 4,
                    dim // 2,
                    kernel_size=3,
                    stride=2,
                    padding=1,
                ),
                ConvLayer2D(
                    dim // 2,
                    dim,
                    kernel_size=3,
                    stride=2,
                    padding=1,
                    act_layer=None,
                ),
            )
        elif strides == (2, 2):
            self.conv = nn.Sequential(
                ConvLayer2D(
                    in_dim, dim // 4, kernel_size=3, stride=2, padding=1
                ),
                ConvLayer2D(
                    dim // 4,
                    dim,
                    kernel_size=3,
                    stride=2,
                    padding=1,
                    act_layer=None,
                ),
            )
        else:
            raise ValueError(f"unsupported stem_strides: {stem_strides}")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Apply stem convolutions to (B, in_dim, H, W) images."""
        return self.conv(x)


class PatchMerging(nn.Module):
    """Downsampling module combining depthwise residuals and SE conv path.

    Args:
        in_dim: Input channels.
        out_dim: Output channels (spatial size halves via stride-2 conv).
        ratio: Hidden expansion ratio of the pointwise projection path.
    """

    def __init__(self, in_dim: int, out_dim: int, ratio: float = 4.0) -> None:
        super().__init__()
        hidden_dim = int(out_dim * ratio)
        self.conv = nn.Sequential(
            ConvLayer2D(in_dim, hidden_dim, kernel_size=1),
            ConvLayer2D(
                hidden_dim,
                hidden_dim,
                kernel_size=3,
                stride=2,
                padding=1,
                groups=hidden_dim,
            ),
            SqueezeExcite(hidden_dim, 0.25),
            ConvLayer2D(hidden_dim, out_dim, kernel_size=1, act_layer=None),
        )

        self.dwconv1 = ConvLayer2D(
            in_dim, in_dim, 3, padding=1, groups=in_dim, act_layer=None
        )
        self.dwconv2 = ConvLayer2D(
            out_dim, out_dim, 3, padding=1, groups=out_dim, act_layer=None
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Downsample (B, in_dim, H, W) to (B, out_dim, H/2, W/2)."""
        x = x + self.dwconv1(x)
        x = self.conv(x)
        return x + self.dwconv2(x)
