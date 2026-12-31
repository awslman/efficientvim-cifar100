"""HSM 消融：用等容量局部卷积分支替代 HSM-SSD 的全局状态混合。"""

import math

import torch
import torch.nn as nn

from evim.models.utils import ConvLayer1D, ConvLayer2D


class ConvMixer(nn.Module):
    """局部卷积混合器，参数量与 HSMSSD 对齐（±5%）。"""

    def __init__(self, d_model, state_dim=64, ssd_expand=1):
        super().__init__()
        self.state_dim = state_dim
        self.d_inner = int(ssd_expand * d_model)
        self.dw = ConvLayer2D(
            d_model,
            d_model,
            3,
            padding=1,
            groups=d_model,
            norm=None,
            act_layer=None,
        )
        self.pw = ConvLayer2D(d_model, d_model, 1, norm=None, act_layer=None)
        self.hz_proj = ConvLayer1D(
            d_model, 2 * self.d_inner, 1, norm=None, act_layer=None
        )
        self.out_proj = ConvLayer1D(
            self.d_inner,
            d_model,
            1,
            norm=None,
            act_layer=None,
            bn_weight_init=0,
        )
        self.act = nn.SiLU()
        self.D = nn.Parameter(torch.ones(1))

    def forward(self, x):
        batch, _, length = x.shape
        height = int(math.sqrt(length))
        x4 = x.view(batch, -1, height, height)
        y = self.dw(x4).flatten(2) + self.pw(x4).flatten(2)
        h, z = torch.split(
            self.hz_proj(y), [self.d_inner, self.d_inner], dim=1
        )
        y = self.out_proj(h * self.act(z) + h * self.D)
        return y.view(batch, -1, height, height), h


def replace_hsm(model):
    """把模型中所有 HSMSSD 换成等容量 ConvMixer。

    Args:
        model: EfficientViM 实例。

    Returns:
        替换数量。
    """
    count = 0
    for stage in model.stages:
        for block in stage.blocks:
            old = block.mixer
            block.mixer = ConvMixer(
                d_model=block.dim,
                state_dim=old.state_dim,
                ssd_expand=old.ssd_expand,
            )
            count += 1
    return count
