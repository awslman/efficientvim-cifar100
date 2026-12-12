# -*- coding: utf-8 -*-
import sys
import torch

sys.path.insert(0, r"C:\Users\wepro\Desktop\作业\大三\深度学习\efficientvim-cifar100\src")
sys.path.insert(0, r"C:\Users\wepro\Desktop\作业\大三\深度学习\_spike\.torch_env")

from evim.models import EfficientViM_M1

for strides, size in [((2, 2), 32), ((2, 2, 2, 2), 224)]:
    m = EfficientViM_M1(num_classes=100, stem_strides=strides).eval()
    x = torch.randn(2, 3, size, size)
    with torch.no_grad():
        y = m(x)
    print("strides", strides, "size", size, "out", tuple(y.shape),
          "params_M", round(sum(p.numel() for p in m.parameters()) / 1e6, 2))
