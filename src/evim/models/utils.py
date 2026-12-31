import torch
import torch.nn as nn
from timm.layers import SqueezeExcite


class LayerNorm2D(nn.Module):
    """LayerNorm for channels of 2D tensor(B C H W)"""

    def __init__(self, num_channels, eps=1e-5, affine=True):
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

    def forward(self, x):
        mean = x.mean(dim=1, keepdim=True)  # (B, 1, H, W)
        var = x.var(dim=1, keepdim=True, unbiased=False)  # (B, 1, H, W)

        x_normalized = (x - mean) / torch.sqrt(var + self.eps)  # (B, C, H, W)

        if self.affine:
            x_normalized = x_normalized * self.weight + self.bias

        return x_normalized


class LayerNorm1D(nn.Module):
    """LayerNorm for channels of 1D tensor(B C L)"""

    def __init__(self, num_channels, eps=1e-5, affine=True):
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

    def forward(self, x):
        mean = x.mean(dim=1, keepdim=True)  # (B, 1, H, W)
        var = x.var(dim=1, keepdim=True, unbiased=False)  # (B, 1, H, W)

        x_normalized = (x - mean) / torch.sqrt(var + self.eps)  # (B, C, H, W)

        if self.affine:
            x_normalized = x_normalized * self.weight + self.bias

        return x_normalized


class ConvLayer2D(nn.Module):
    def __init__(
        self,
        in_dim,
        out_dim,
        kernel_size=3,
        stride=1,
        padding=0,
        dilation=1,
        groups=1,
        norm=nn.BatchNorm2d,
        act_layer=nn.ReLU,
        bn_weight_init=1,
    ):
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

        if self.norm:
            torch.nn.init.constant_(self.norm.weight, bn_weight_init)
            torch.nn.init.constant_(self.norm.bias, 0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.conv(x)
        if self.norm:
            x = self.norm(x)
        if self.act:
            x = self.act(x)
        return x


class ConvLayer1D(nn.Module):
    def __init__(
        self,
        in_dim,
        out_dim,
        kernel_size=3,
        stride=1,
        padding=0,
        dilation=1,
        groups=1,
        norm=nn.BatchNorm1d,
        act_layer=nn.ReLU,
        bn_weight_init=1,
    ):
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

        if self.norm:
            torch.nn.init.constant_(self.norm.weight, bn_weight_init)
            torch.nn.init.constant_(self.norm.bias, 0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.conv(x)
        if self.norm:
            x = self.norm(x)
        if self.act:
            x = self.act(x)
        return x


class FFN(nn.Module):
    def __init__(self, in_dim, dim):
        super().__init__()
        self.fc1 = ConvLayer2D(in_dim, dim, 1)
        self.fc2 = ConvLayer2D(
            dim, in_dim, 1, act_layer=None, bn_weight_init=0
        )

    def forward(self, x):
        x = self.fc2(self.fc1(x))
        return x


class Stem(nn.Module):
    """可配置下采样的卷积 stem。

    Args:
        in_dim: 输入通道数。
        dim: 输出通道数。
        stem_strides: 各段卷积 stride 元组。默认 (2, 2, 2, 2) 对应官方
            16x 下采样；(2, 2) 为课程设置（4x 下采样，stage0 输入 8x8）。

    Raises:
        ValueError: stem_strides 不是支持的两种配置之一。
    """

    def __init__(self, in_dim=3, dim=96, stem_strides=(2, 2, 2, 2)):
        super().__init__()
        strides = tuple(stem_strides)
        if strides == (2, 2, 2, 2):
            self.conv = nn.Sequential(
                ConvLayer2D(
                    in_dim, dim // 8, kernel_size=3, stride=2, padding=1
                ),
                ConvLayer2D(
                    dim // 8, dim // 4, kernel_size=3, stride=2, padding=1
                ),
                ConvLayer2D(
                    dim // 4, dim // 2, kernel_size=3, stride=2, padding=1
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

    def forward(self, x):
        return self.conv(x)


class PatchMerging(nn.Module):
    def __init__(self, in_dim, out_dim, ratio=4.0):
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

    def forward(self, x):
        x = x + self.dwconv1(x)
        x = self.conv(x)
        x = x + self.dwconv2(x)
        return x
