"""HSM 消融逐模块参数量对齐、形状与梯度测试。"""

import pytest
import torch
import torch.nn.functional as F

from evim.models import build_model
from evim.models.ablation import ConvMixer, replace_hsm
from evim.models.efficientvim import HSMSSD


def _params(module: torch.nn.Module) -> int:
    return sum(p.numel() for p in module.parameters())


@pytest.mark.parametrize(
    ("d_model", "state_dim"),
    [(128, 49), (192, 25), (320, 9)],
)
def test_single_module_params_within_five_percent(
    d_model: int, state_dim: int
) -> None:
    hsm = HSMSSD(d_model, state_dim=state_dim)
    conv = ConvMixer(d_model, state_dim=state_dim)
    p_hsm, p_conv = _params(hsm), _params(conv)
    ratio = abs(p_conv - p_hsm) / p_hsm
    assert ratio < 0.05, (
        f"module params mismatch at d={d_model}: "
        f"HSM={p_hsm}, Conv={p_conv} ({ratio:.2%})"
    )


def test_ablation_params_within_five_percent() -> None:
    base = build_model("efficientvim_m1", num_classes=100, stem_strides=(2, 2))
    n_base = sum(p.numel() for p in base.parameters())
    replaced = replace_hsm(base)
    assert replaced == 6
    for stage in base.stages:
        for block in stage.blocks:
            assert isinstance(block.mixer, ConvMixer)
    n_abl = sum(p.numel() for p in base.parameters())
    ratio = abs(n_abl - n_base) / n_base
    assert ratio < 0.05, ratio
    # 幂等性：重复调用不应再次替换或改变数量
    assert replace_hsm(base) == 0


def test_ablation_forward_shape() -> None:
    model = build_model(
        "efficientvim_m1", num_classes=100, stem_strides=(2, 2)
    )
    replace_hsm(model)
    model.eval()
    with torch.no_grad():
        out = model(torch.randn(2, 3, 32, 32))
    assert tuple(out.shape) == (2, 100)


@pytest.mark.parametrize(
    ("d_model", "state_dim"), [(128, 49), (192, 25), (320, 9)]
)
def test_conv_mixer_output_and_hidden_state_contract(
    d_model: int, state_dim: int
) -> None:
    mixer = ConvMixer(d_model, state_dim=state_dim)
    length = {49: 64, 25: 16, 9: 4}[state_dim]
    side = int(length**0.5)
    y, h_state = mixer(torch.randn(2, d_model, length))
    assert tuple(y.shape) == (2, d_model, side, side)
    assert tuple(h_state.shape) == (2, d_model, state_dim)


def test_ablation_backward_gradients_finite() -> None:
    model = build_model(
        "efficientvim_m1", num_classes=100, stem_strides=(2, 2)
    )
    replace_hsm(model)
    model.train()
    out = model(torch.randn(2, 3, 32, 32))
    loss = F.cross_entropy(out, torch.tensor([3, 17]))
    loss.backward()
    for name, param in model.named_parameters():
        assert param.grad is not None, f"missing grad: {name}"
        assert torch.isfinite(param.grad).all(), f"non-finite grad: {name}"
