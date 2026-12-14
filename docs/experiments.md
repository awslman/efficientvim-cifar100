# 实验记录

> 主表与图由脚本生成（scripts/summary.py、make_plots.py），禁止手抄。

## 训练运行（2026-12-12 ~ 2026-12-14）

| 组 | 配置 | 种子 | 训练 commit | 产物 |
| --- | --- | --- | --- | --- |
| E1 | cifar100_resnet18 | 0/1/2 | 2e26d18 | results/raw/resnet18/seed* |
| E2 | cifar100_mobilenetv3 | 0/1/2 | e0812d6 | results/raw/mobilenetv3/seed* |
| E3 | cifar100_efficientvim_m1 | 0/1/2 | e0812d6 | results/raw/evim_m1/seed* |
| E4 | cifar100_resnet18_w65 | 0/1/2 | e0812d6 | results/raw/resnet18_w65/seed* |
| E5 | cifar100_mobilenetv3_large | 0/1/2 | 45468c2 | results/raw/mobilenetv3_large/seed* |
| A1 | cifar100_evim_ablate_hsm | 0/1/2 | 45468c2 | results/raw/evim_m1_ablate_hsm/seed* |

共 18 个 run，每个含 config.yaml、train.log、metrics.json、best.pt、last.pt、run_meta.json。

## 补充实验 A2：EfficientViM 学习率敏感性（2026-12-14，仅 seed 0）

| 学习率 | val acc | 说明 |
| --- | --- | --- |
| 3e-4 | 54.18% | 欠拟合方向 |
| 1e-3（主表） | 60.40% | 统一配方 |
| 2e-3 | **62.90%** | 最优，仍低于同参数量 ResNet-18 w0.65 的 73.30% |

结论：统一配方对 EfficientViM 不是最优（最优 lr 约高 2.5 个点），但不足以改变 H1 的结论。主表保留统一 1e-3 以保证三模型公平比较。

## 测试集评估（2026-12-14）

- 评估 commit：45468c2（frozen），每个 run 只评估一次；
- 产物：predictions.npz、confusion.npy、test_metrics.json；
- 入口：`python scripts/run_eval.py`。

## 已知说明

- 训练跨越 3 个 commit（2e26d18 / e0812d6 / 45468c2），其间只新增模型类与评估脚本，训练逻辑未变；
- A1 消融在 38eb586 修复 `ablate_hsm` 后才真正生效（此前的 3 个无效 run 已删除重跑）。
