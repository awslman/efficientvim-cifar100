"""EfficientViM model architecture (course-adapted implementation).

Source: https://github.com/mlvlab/EfficientViM
File: classification/models/EfficientViM.py
File SHA256: c8f1830473b0d6d410fc9345840ea963720964c04a35ee1290fb462772382444
Upstream commit: 304340cb9c339b61669250d058525c9cdadd5e93
Upstream commit date: 2025-04-22 (branch main)
License: MIT License, Copyright (c) 2024 MLVLab
Full license text: LICENSES/EfficientViM-LICENSE.txt

Local modifications relative to upstream:
1. ``stem_strides`` plumbed through constructors; course CIFAR setting uses
   ``(2, 2)`` (4x downsampling) instead of official ``(2, 2, 2, 2)`` (16x).
   In ``Stem`` the ``(2, 2)`` branch uses hidden channels ``dim // 4`` (=32)
   rather than an exact halving of official width progression (official first
   conv width is ``dim // 8`` = 16).
2. Factories renamed to PEP 8 ``efficientvim_m1``..``efficientvim_m4`` (config
   model keys remain ``efficientvim_m1`` etc.); ``pretrained=True`` raises
   ``ValueError`` (course reproduces from scratch only).
3. Removed unused fvcore-based ``flops()`` method (FLOPs counted solely via
   ``evim.efficiency.count_flops`` / ``FlopCounterMode``) and removed timm
   ``@register_model`` global registry side effects.
4. Ruff formatting at 79 columns, type annotations and Google-style docstrings;
   ``HSMSSD`` math and module names kept identical to upstream (verified:
   307/307 state_dict keys match upstream with stem_strides=(2,2,2,2)).
"""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from timm.layers import trunc_normal_

from .utils import (
    FFN,
    ConvLayer1D,
    ConvLayer2D,
    LayerNorm1D,
    LayerNorm2D,
    PatchMerging,
    Stem,
)


class HSMSSD(nn.Module):
    """Hidden State Mixer based State Space Duality block.

    Args:
        d_model: Input channel dimension.
        ssd_expand: Channel expansion ratio for internal gating channels.
        A_init_range: Uniform initialization range for learnable A parameter.
        state_dim: Compressed hidden state dimension N (number of state slots).
    """

    def __init__(
        self,
        d_model: int,
        ssd_expand: float = 1,
        A_init_range: tuple[float, float] = (1, 16),
        state_dim: int = 64,
    ) -> None:
        super().__init__()
        self.ssd_expand = ssd_expand
        self.d_inner = int(ssd_expand * d_model)
        self.state_dim = state_dim

        self.BCdt_proj = ConvLayer1D(
            d_model, 3 * state_dim, 1, norm=None, act_layer=None
        )
        conv_dim = self.state_dim * 3
        self.dw = ConvLayer2D(
            conv_dim,
            conv_dim,
            3,
            1,
            1,
            groups=conv_dim,
            norm=None,
            act_layer=None,
            bn_weight_init=0,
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

        A = torch.empty(self.state_dim, dtype=torch.float32).uniform_(
            *A_init_range
        )
        self.A = nn.Parameter(A)
        self.act = nn.SiLU()
        self.D = nn.Parameter(torch.ones(1))
        self.D._no_weight_decay = True

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Mix spatial tokens through the compressed hidden state.

        Args:
            x: Input tensor of shape (B, d_model, L) with L = H * W.

        Returns:
            Tuple of ``y`` of shape (B, d_model, H, W) and hidden state
            ``h`` (after ``out_proj``) of shape (B, d_model, state_dim).
        """
        batch, _, length = x.shape
        height = int(math.sqrt(length))

        bc_dt = self.dw(
            self.BCdt_proj(x).view(batch, -1, height, height)
        ).flatten(2)
        b_mat, c_mat, dt = torch.split(
            bc_dt, [self.state_dim, self.state_dim, self.state_dim], dim=1
        )
        a_mat = (dt + self.A.view(1, -1, 1)).softmax(-1)

        ab = a_mat * b_mat
        h = x @ ab.transpose(-2, -1)

        h, z = torch.split(
            self.hz_proj(h), [self.d_inner, self.d_inner], dim=1
        )
        h = self.out_proj(h * self.act(z) + h * self.D)
        y = h @ c_mat

        y = y.view(batch, -1, height, height).contiguous()
        return y, h


class EfficientViMBlock(nn.Module):
    """EfficientViM block with LayerScale residuals and HSM-SSD mixer."""

    def __init__(
        self,
        dim: int,
        mlp_ratio: float = 4.0,
        ssd_expand: float = 1,
        state_dim: int = 64,
    ) -> None:
        super().__init__()
        self.dim = dim
        self.mlp_ratio = mlp_ratio

        self.mixer = HSMSSD(
            d_model=dim, ssd_expand=ssd_expand, state_dim=state_dim
        )
        self.norm = LayerNorm1D(dim)

        self.dwconv1 = ConvLayer2D(
            dim,
            dim,
            3,
            padding=1,
            groups=dim,
            bn_weight_init=0,
            act_layer=None,
        )
        self.dwconv2 = ConvLayer2D(
            dim,
            dim,
            3,
            padding=1,
            groups=dim,
            bn_weight_init=0,
            act_layer=None,
        )

        self.ffn = FFN(in_dim=dim, dim=int(dim * mlp_ratio))

        # LayerScale
        self.alpha = nn.Parameter(
            1e-4 * torch.ones(4, dim), requires_grad=True
        )

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Run DWConv1, mixer, DWConv2 and FFN residual sublayers.

        Args:
            x: Input feature map of shape (B, dim, H, W).

        Returns:
            Tuple of updated feature map ``x`` (B, dim, H, W) and block hidden
            state ``h`` of shape (B, dim, state_dim).
        """
        alpha = torch.sigmoid(self.alpha).view(4, -1, 1, 1)

        x = (1 - alpha[0]) * x + alpha[0] * self.dwconv1(x)

        x_prev = x
        mixed, h = self.mixer(self.norm(x.flatten(2)))
        x = (1 - alpha[1]) * x_prev + alpha[1] * mixed

        x = (1 - alpha[2]) * x + alpha[2] * self.dwconv2(x)
        x = (1 - alpha[3]) * x + alpha[3] * self.ffn(x)
        return x, h


class EfficientViMStage(nn.Module):
    """Stage consisting of stacked EfficientViM blocks and PatchMerging."""

    def __init__(
        self,
        in_dim: int,
        out_dim: int | None,
        depth: int,
        mlp_ratio: float = 4.0,
        downsample: type[nn.Module] | None = None,
        ssd_expand: float = 1,
        state_dim: int = 64,
    ) -> None:
        super().__init__()
        self.depth = depth
        self.blocks = nn.ModuleList(
            [
                EfficientViMBlock(
                    dim=in_dim,
                    mlp_ratio=mlp_ratio,
                    ssd_expand=ssd_expand,
                    state_dim=state_dim,
                )
                for _ in range(depth)
            ]
        )
        self.downsample = (
            downsample(in_dim=in_dim, out_dim=out_dim)
            if downsample is not None and out_dim is not None
            else None
        )

    def forward(
        self, x: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Run stage blocks and optional downsampling.

        Args:
            x: Stage input feature map (B, in_dim, H_in, W_in).

        Returns:
            ``(x_next, x_out, h)`` where ``x_next`` is the (optionally
            downsampled) output feature map, ``x_out`` is the pre-downsample
            feature map, and ``h`` is the last block's hidden state.
        """
        for blk in self.blocks:
            x, h = blk(x)

        x_out = x
        if self.downsample is not None:
            x = self.downsample(x)
        return x, x_out, h


class EfficientViM(nn.Module):
    """EfficientViM backbone with 4-way hidden/feature head fusion.

    Heads 0-2 pool the SSD hidden states ``h`` (last dimension is state_dim),
    and head 3 pools the final feature map ``x``.

    Args:
        in_dim: Number of input image channels.
        num_classes: Number of classification classes.
        embed_dim: Per-stage channel dimensions (len 3).
        depths: Per-stage block counts (len 3).
        mlp_ratio: FFN expansion ratio.
        ssd_expand: HSM-SSD internal expansion ratio.
        state_dim: Per-stage hidden state dimensions (len 3).
        distillation: Whether to build auxiliary distillation heads.
        stem_strides: Stem stride tuple, ``(2, 2, 2, 2)`` (official) or
            ``(2, 2)`` (CIFAR-100 adaptation).

    Raises:
        ValueError: If ``pretrained=True`` is passed via extra kwargs.
    """

    def __init__(
        self,
        in_dim: int = 3,
        num_classes: int = 1000,
        embed_dim: list[int] | tuple[int, ...] | None = None,
        depths: list[int] | tuple[int, ...] | None = None,
        mlp_ratio: float = 4.0,
        ssd_expand: float = 1,
        state_dim: list[int] | tuple[int, ...] | None = None,
        distillation: bool = False,
        stem_strides: tuple[int, ...] = (2, 2, 2, 2),
        **kwargs: object,
    ) -> None:
        super().__init__()
        if kwargs.get("pretrained"):
            raise ValueError(
                "course implementation supports pretrained=False only"
            )
        embed_dim = (
            list(embed_dim) if embed_dim is not None else [128, 256, 512]
        )
        depths = list(depths) if depths is not None else [2, 2, 2]
        state_dim = list(state_dim) if state_dim is not None else [49, 25, 9]
        self.num_layers = len(depths)
        self.num_classes = num_classes
        self.distillation = distillation
        self.stem_strides = tuple(stem_strides)
        self.patch_embed = Stem(
            in_dim=in_dim, dim=embed_dim[0], stem_strides=self.stem_strides
        )

        self.stages = nn.ModuleList()
        for i_layer in range(self.num_layers):
            is_last = i_layer == self.num_layers - 1
            stage = EfficientViMStage(
                in_dim=int(embed_dim[i_layer]),
                out_dim=int(embed_dim[i_layer + 1]) if not is_last else None,
                depth=depths[i_layer],
                mlp_ratio=mlp_ratio,
                downsample=None if is_last else PatchMerging,
                ssd_expand=ssd_expand,
                state_dim=state_dim[i_layer],
            )
            self.stages.append(stage)

        # Weights for multi-stage hidden-state fusion
        self.weights = nn.Parameter(torch.ones(4))
        self.norm = nn.ModuleList(
            [
                LayerNorm1D(embed_dim[0]),
                LayerNorm1D(embed_dim[1]),
                LayerNorm1D(embed_dim[2]),
                LayerNorm2D(embed_dim[2]),
            ]
        )
        self.heads = nn.ModuleList(
            [
                nn.Linear(embed_dim[0], num_classes),
                nn.Linear(embed_dim[1], num_classes),
                nn.Linear(embed_dim[2], num_classes),
                nn.Linear(embed_dim[2], num_classes),
            ]
            if num_classes > 0
            else [nn.Identity() for _ in range(4)]
        )

        if distillation:
            self.weights_dist = nn.Parameter(torch.ones(4))
            self.heads_dist = nn.ModuleList(
                [
                    nn.Linear(d, num_classes)
                    if num_classes > 0
                    else nn.Identity()
                    for d in embed_dim[:2] + [embed_dim[2], embed_dim[2]]
                ]
            )

        self.apply(self._init_weights)

    def _init_weights(self, m: nn.Module) -> None:
        if isinstance(m, nn.Linear):
            trunc_normal_(m.weight, std=0.02)
            if m.bias is not None:
                nn.init.constant_(m.bias, 0)
        elif isinstance(
            m, LayerNorm2D | LayerNorm1D | nn.BatchNorm2d | nn.BatchNorm1d
        ):
            if m.bias is not None:
                nn.init.constant_(m.bias, 0)
            if m.weight is not None:
                nn.init.constant_(m.weight, 1.0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass producing fused classification logits.

        Args:
            x: Input images of shape (B, 3, H, W).

        Returns:
            Logits tensor of shape (B, num_classes).
        """
        x = self.patch_embed(x)

        weights = self.weights.softmax(-1)
        z = torch.zeros((x.shape[0], self.num_classes), device=x.device)
        if self.distillation:
            weights_dist = self.weights_dist.softmax(-1)
            z_dist = torch.zeros(
                (x.shape[0], self.num_classes), device=x.device
            )

        for i, stage in enumerate(self.stages):
            x, _x_out, h = stage(x)

            h = self.norm[i](h)
            h = F.adaptive_avg_pool1d(h, 1).flatten(1)
            z = z + weights[i] * self.heads[i](h)
            if self.distillation:
                z_dist = z_dist + weights_dist[i] * self.heads_dist[i](h)

        x = self.norm[3](x)
        x = F.adaptive_avg_pool2d(x, 1).flatten(1)
        z = z + weights[3] * self.heads[3](x)

        if self.distillation:
            z_dist = z_dist + weights_dist[3] * self.heads_dist[3](x)
            z_out: tuple[torch.Tensor, torch.Tensor] | torch.Tensor = (
                z,
                z_dist,
            )
            if not self.training:
                z_out = (z + z_dist) / 2
            return z_out  # type: ignore[return-value]
        return z


def _reject_pretrained(pretrained: bool) -> None:
    if pretrained:
        raise ValueError(
            "course implementation supports pretrained=False only"
        )


def efficientvim_m1(
    pretrained: bool = False, **kwargs: object
) -> EfficientViM:
    """Build EfficientViM-M1 (course CIFAR channels 128/192/320)."""
    _reject_pretrained(pretrained)
    kwargs.setdefault("in_dim", 3)
    kwargs.setdefault("embed_dim", [128, 192, 320])
    kwargs.setdefault("depths", [2, 2, 2])
    kwargs.setdefault("mlp_ratio", 4.0)
    kwargs.setdefault("ssd_expand", 1.0)
    kwargs.setdefault("state_dim", [49, 25, 9])
    return EfficientViM(**kwargs)


def efficientvim_m2(
    pretrained: bool = False, **kwargs: object
) -> EfficientViM:
    """Build EfficientViM-M2."""
    _reject_pretrained(pretrained)
    kwargs.setdefault("in_dim", 3)
    kwargs.setdefault("embed_dim", [128, 256, 512])
    kwargs.setdefault("depths", [2, 2, 2])
    kwargs.setdefault("mlp_ratio", 4.0)
    kwargs.setdefault("ssd_expand", 1.0)
    kwargs.setdefault("state_dim", [49, 25, 9])
    return EfficientViM(**kwargs)


def efficientvim_m3(
    pretrained: bool = False, **kwargs: object
) -> EfficientViM:
    """Build EfficientViM-M3."""
    _reject_pretrained(pretrained)
    kwargs.setdefault("in_dim", 3)
    kwargs.setdefault("embed_dim", [224, 320, 512])
    kwargs.setdefault("depths", [2, 2, 2])
    kwargs.setdefault("mlp_ratio", 4.0)
    kwargs.setdefault("ssd_expand", 1.0)
    kwargs.setdefault("state_dim", [49, 25, 9])
    return EfficientViM(**kwargs)


def efficientvim_m4(
    pretrained: bool = False, **kwargs: object
) -> EfficientViM:
    """Build EfficientViM-M4."""
    _reject_pretrained(pretrained)
    kwargs.setdefault("in_dim", 3)
    kwargs.setdefault("embed_dim", [224, 320, 512])
    kwargs.setdefault("depths", [3, 4, 2])
    kwargs.setdefault("mlp_ratio", 4.0)
    kwargs.setdefault("ssd_expand", 1.0)
    kwargs.setdefault("state_dim", [64, 32, 16])
    return EfficientViM(**kwargs)
