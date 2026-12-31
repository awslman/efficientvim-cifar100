"""模型形状与参数量测试。"""

import pytest
import torch

from evim.models import build_model
from evim.models.baselines import ResNet18CIFAR


def _params_m(model):
    return sum(p.numel() for p in model.parameters()) / 1e6


@pytest.mark.parametrize(
    ("name", "kwargs", "expected_out"),
    [
        ("efficientvim_m1", {"stem_strides": (2, 2)}, (2, 100)),
        ("resnet18_cifar", {}, (2, 100)),
        ("mobilenetv3_small_cifar", {}, (2, 100)),
        ("mobilenetv3_large_cifar", {}, (2, 100)),
        ("resnet18_cifar", {"width": 0.65}, (2, 100)),
    ],
)
def test_forward_shape(name, kwargs, expected_out):
    model = build_model(name, num_classes=100, **kwargs).eval()
    with torch.no_grad():
        out = model(torch.randn(2, 3, 32, 32))
    assert tuple(out.shape) == expected_out


def test_efficientvim_course_params():
    model = build_model(
        "efficientvim_m1", num_classes=100, stem_strides=(2, 2)
    )
    assert 5.0 < _params_m(model) < 6.5


def test_resnet18_cifar_params():
    model = ResNet18CIFAR(num_classes=100)
    assert 10.5 < _params_m(model) < 12.0


def test_stem_strides_invalid():
    with pytest.raises(ValueError):
        build_model("efficientvim_m1", num_classes=100, stem_strides=(2, 2, 2))


def test_efficientvim_stage_shapes():
    from evim.models.efficientvim import efficientvim_m1

    model = efficientvim_m1(num_classes=100, stem_strides=(2, 2)).eval()
    shapes = []
    for stage in model.stages:
        stage.register_forward_hook(
            lambda m, inp, out, shapes=shapes: shapes.append(
                tuple(out[0].shape)
            )
        )
    with torch.no_grad():
        model(torch.randn(1, 3, 32, 32))
    assert [s[2:] for s in shapes] == [(4, 4), (2, 2), (2, 2)]
