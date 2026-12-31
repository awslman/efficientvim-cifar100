"""模型工厂边界与官方 stem / 蒸馏分支测试（小型维度保证快速）。"""

import pytest
import torch

from evim.models import build_model
from evim.models.efficientvim import EfficientViM, efficientvim_m1


def test_unknown_model_key_raises() -> None:
    with pytest.raises(ValueError, match="unknown model"):
        build_model("not_a_model", num_classes=10)


def test_pretrained_true_rejected() -> None:
    with pytest.raises(ValueError, match="pretrained=False"):
        efficientvim_m1(pretrained=True, num_classes=100)
    with pytest.raises(ValueError, match="pretrained=False"):
        EfficientViM(pretrained=True)


def test_official_stem_strides_and_distillation_forward() -> None:
    # 官方 16x 下采样 stem 与蒸馏分支在小维度上验证前向契约
    model = EfficientViM(
        num_classes=10,
        embed_dim=[16, 24, 32],
        depths=[1, 1, 1],
        state_dim=[4, 4, 4],
        stem_strides=(2, 2, 2, 2),
        distillation=True,
    )
    model.train()
    out_train = model(torch.randn(2, 3, 32, 32))
    assert isinstance(out_train, tuple) and len(out_train) == 2
    assert out_train[0].shape == (2, 10) and out_train[1].shape == (2, 10)

    model.eval()
    with torch.no_grad():
        out_eval = model(torch.randn(2, 3, 32, 32))
    assert out_eval.shape == (2, 10)


def test_stem_invalid_strides_direct() -> None:
    with pytest.raises(ValueError, match="stem_strides"):
        build_model("efficientvim_m1", num_classes=100, stem_strides=(2, 2, 2))
