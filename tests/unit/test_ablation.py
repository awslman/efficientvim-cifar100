"""HSM 消融参数量对齐测试。"""

import torch

from evim.models import build_model
from evim.models.ablation import replace_hsm


def test_ablation_params_within_five_percent():
    base = build_model("efficientvim_m1", num_classes=100, stem_strides=(2, 2))
    n_base = sum(p.numel() for p in base.parameters())
    replaced = replace_hsm(base)
    assert replaced == 6
    n_abl = sum(p.numel() for p in base.parameters())
    ratio = abs(n_abl - n_base) / n_base
    assert ratio < 0.05, ratio


def test_ablation_forward_shape():
    model = build_model(
        "efficientvim_m1", num_classes=100, stem_strides=(2, 2)
    )
    replace_hsm(model)
    model.eval()
    with torch.no_grad():
        out = model(torch.randn(2, 3, 32, 32))
    assert tuple(out.shape) == (2, 100)
