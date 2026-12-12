# 论文设置 vs 课程设置

| 项 | 论文（EfficientViM, CVPR 2025） | 本课程设置 |
| --- | --- | --- |
| 数据 | ImageNet-1K（1.28M 图，1000 类） | CIFAR-100（50k 训练图，100 类） |
| 输入分辨率 | 224×224 | 32×32 |
| Stem | 4 段 stride-2（16× 下采样） | 2 段 stride-2（4× 下采样） |
| Stage 分辨率 | 14 → 7 → 4 → 2 | 8 → 4 → 2 |
| 训练轮数 | 300–450 epoch | 100–150 epoch |
| 模型规模 | M1 6.7M 参数 | 课程版 M1 ≈ 5.75M（100 类头） |
| 优化器 | 官方 ImageNet 配方 | AdamW + cosine + 5 warmup |
| 对比对象 | ResNet、MobileNetV3、ViT/VMamba 系列 | ResNet-18、MobileNetV3-Small（CIFAR 版） |
| 结论范围 | ImageNet Top-1 与效率 | 仅限课程规模，不得等同论文数字 |

## 写作注意

- 本文不宣称复现论文 ImageNet 精度；所有结论限定在 CIFAR-100 课程设置内。
- H3 的"理论效率 vs 实测延迟"用 batch-1 延迟与吞吐对比给出，并说明测量协议。
