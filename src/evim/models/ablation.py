"""HSM 消融：用等模块容量的局部卷积分支替代 HSM-SSD 的全局状态混合。"""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from evim.models.utils import ConvLayer1D, ConvLayer2D


class ConvMixer(nn.Module):
    """局部卷积混合器，逐模块参数量与 HSMSSD 对齐（±5% 内）。

    结构：仅保留 3×3 深度卷积做局部空间混合，去掉并联的额外 1×1 分支；
    通道混合沿用与 HSMSSD 完全相同的 ``hz_proj`` → SiLU 门控（+ ``D`` 残差）
    → ``out_proj`` 管线（空间输出与隐状态读出走同一份权重）。
    ``h_state`` 通过对局部特征自适应池化到 ``state_dim`` 个槽位后再经同一
    ``out_proj`` 得到，形状与“经过 out_proj 之后”的语义均与 HSMSSD 对齐。

    ``d_inner`` 由 HSMSSD 参数量解析推导（不根据精度调参）：
    ``P_hsm = 3*d_inner_hsm*d + 3*N*d + 28*N + 1``，而本模块参数量为
    ``P_conv = 3*d*d_inner + 9*d + 1``，令两者相等并四舍五入 ``d_inner``。

    在 ``ssd_expand=1`` 下三个 stage 的实测模块参数误差均 < 0.3%：
    - (d=128, state_dim=49): d_inner=178，+0.24%（69,505 vs 69,341）
    - (d=192, state_dim=25): d_inner=215，-0.10%（125,569 vs 125,693）
    - (d=320, state_dim=9):  d_inner=326，-0.08%（315,841 vs 316,093）

    Args:
        d_model: 输入与输出通道数。
        state_dim: 隐状态槽位数 N（前三个融合头池化的维度）。
        ssd_expand: 与对应 HSMSSD 保持一致的扩展系数，仅用于推算目标参数量。
    """

    def __init__(
        self, d_model: int, state_dim: int = 64, ssd_expand: float = 1
    ) -> None:
        super().__init__()
        self.d_model = d_model
        self.state_dim = state_dim
        self.ssd_expand = ssd_expand

        d_inner_hsm = int(ssd_expand * d_model)
        p_hsm_target = (
            3 * d_inner_hsm * d_model
            + 3 * state_dim * d_model
            + 28 * state_dim
            + 1
        )
        self.d_inner = max(
            1, round((p_hsm_target - 9 * d_model - 1) / (3 * d_model))
        )

        self.dw = ConvLayer2D(
            d_model,
            d_model,
            3,
            padding=1,
            groups=d_model,
            norm=None,
            act_layer=None,
        )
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

    def _mix_tokens(self, tokens: torch.Tensor) -> torch.Tensor:
        """Apply shared hz_proj / gating / out_proj along token positions."""
        h, z = torch.split(
            self.hz_proj(tokens), [self.d_inner, self.d_inner], dim=1
        )
        return self.out_proj(h * self.act(z) + h * self.D)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Local conv mixing with aligned hidden-state head interface.

        Args:
            x: Normalized block input of shape (B, d_model, L), L = H * W.

        Returns:
            Tuple ``(y, h_state)`` where ``y`` is the locally mixed spatial
            feature map of shape (B, d_model, H, W) and ``h_state`` is the
            post-``out_proj`` hidden state of shape (B, d_model, state_dim).
        """
        batch, _, length = x.shape
        height = int(math.sqrt(length))
        if height * height != length:
            raise ValueError(f"token length {length} is not a square grid")
        x4 = x.view(batch, self.d_model, height, height)
        local = self.dw(x4).flatten(2)
        y = self._mix_tokens(local)
        h_pool = F.adaptive_avg_pool1d(local, self.state_dim)
        h_state = self._mix_tokens(h_pool)
        return y.view(
            batch, self.d_model, height, height
        ).contiguous(), h_state


def replace_hsm(model: nn.Module) -> int:
    """把模型中所有 HSMSSD 换成逐模块等容量的 ConvMixer。

    Args:
        model: EfficientViM 实例（含 ``stages`` 与 ``blocks``）。

    Returns:
        本次新替换的模块数量（重复调用幂等，返回 0）。
    """
    count = 0
    for stage in model.stages:
        for block in stage.blocks:
            old = block.mixer
            if isinstance(old, ConvMixer):
                continue
            block.mixer = ConvMixer(
                d_model=block.dim,
                state_dim=old.state_dim,
                ssd_expand=old.ssd_expand,
            )
            count += 1
    return count
