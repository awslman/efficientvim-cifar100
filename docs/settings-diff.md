# 论文设置 vs 课程设置（已核对官方 commit `304340cb9c` 与论文 Table A）

> 官方来源：`mlvlab/EfficientViM` commit `304340cb9c339b61669250d058525c9cdadd5e93`（MIT License）；
> 论文 arXiv:2411.15241 附录 A 表 A（PDF p.9）与第 4 节；官方 `README.md` 与
> `classification/main.py`、`classification/train.sh`。审计细节见
> [`docs/repo-audit.md`](repo-audit.md)。

| 项 | 论文 / 官方仓库设置 | 本课程设置（主实验统一配方） |
| --- | --- | --- |
| 数据集 | ImageNet-1K（约 128 万训练图，1000 类） | CIFAR-100（50k 官方训练 → 45k train / 5k val，官方 10k test，100 类） |
| 输入分辨率 | 224×224 | 32×32 |
| Stem | 4 段 stride-2（16× 下采样），隐藏通道 `dim/8 → dim/4 → dim/2 → dim`（M1: 16/32/64） | 2 段 stride-2（4× 下采样），通道 `3 → dim/4 → dim`（32 → 128，第一层通道与官方比例不同，已显式披露） |
| Stem 后特征图分辨率 | 14×14 | 8×8 |
| 各 stage 输入空间分辨率 | `14 → 7 → 4`（末级输出特征图 4×4，无第 4 个 `2`） | `8 → 4 → 2`（末级输出特征图 2×2） |
| 分类头池化对象 | 前 3 头池化隐状态 `h`（形状 B×d×state_dim），第 4 头池化末级特征图 `x` | 与代码一致保留 4 头结构 |
| 训练轮数 | 主表 300 epoch（另报 450 epoch；README 示例 450） | **100 epoch** |
| 优化器 | AdamW，betas=(0.9, 0.999) | AdamW（PyTorch 默认 betas=(0.9, 0.999)） |
| 初始 / 最低学习率 | 初始 **2e-3** → min lr **2e-5**，cosine annealing | 初始 **1e-3** → cosine 衰减至 0 |
| Warmup / Cooldown | warmup **20** epoch，cooldown **10** epoch | warmup **5** epoch（线性 warmup，无单独 cooldown 段），后接 cosine |
| Batch size | 总 batch **2048**（示例 8 GPU × 每卡 256） | 单卡 **128** |
| Weight decay | **0.05** | **0.05** |
| 数据增强 | RandAugment (`rand-m9-mstd0.5-inc1`)、Mixup **0.8**、CutMix **1.0**（switch prob 0.5）、Random Erasing **0.25**、label smoothing 0.1 | 仅 `RandomCrop(32, padding=4)` + `RandomHorizontalFlip` + label smoothing **0.1**（**无** RandAugment / Mixup / CutMix / Random Erasing） |
| 正则 / 其他 | EMA decay **0.9995** + MESA（论文正文提及）；gradient clipping **0.02** | **不使用** EMA、MESA 与梯度裁剪（gradient clipping 未启用） |
| 预训练 / 蒸馏 | 从头训练；主方法另有 RegNetY-160 蒸馏 300 epoch 版本（74.6%） | 全部从头训练（`pretrained=False`），不做知识蒸馏（`distillation=False`） |
| 模型规模 | M1 6.7M（精确 6,679,458）参数，官方口径 FLOPs 239M（224×224） | 课程 M1 **5.75M**（精确 **5,752,226**，`minimal_forward.log` 实测）；32×32 输入下 FlopCounterMode 口径约 145M FLOPs |
| 官方效率口径 | RTX 3090 上 batch=256 报告吞吐（另有延迟分析） | RTX 4060 Laptop 8GB，报告 b1 FP32 延迟与 b128 AMP 吞吐、FLOPs、推理与训练显存/时长 |
| 对比对象 | ImageNet 轻量网络、ViT/Mamba 系；HSM-SSD 消融替换为 NC-SSD 或自注意力 | ResNet-18、ResNet-18 w0.65、MobileNetV3-S、MobileNetV3-L，以及等模块容量 ConvMixer 局部卷积消融 |
| 许可证 | MIT License（Copyright (c) 2024 MLVLab） | 本仓库代码 MIT，移植部分遵循原 MIT 许可 |
| 结论范围 | ImageNet Top-1、吞吐/延迟与精度折中 | 仅限 CIFAR-100 课程规模，不得外推为论文 ImageNet 级结论 |

## 写作注意

- 本文不宣称复现论文 ImageNet 精度；所有结论限定在 CIFAR-100 课程设置内。
- 课程未使用官方 2e-3 初始学习率、batch 2048、强数据增强与 EMA 配方，统一使用
  1e-3 / batch 128 / 基础增强以保证跨模型协议一致；调参预算不对称问题在报告
  第 4、6 节显式讨论，并通过 ISS-09 等 lr 预算补调实验提供补充对照。
