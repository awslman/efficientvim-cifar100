# 实验记录

> **版本说明**：本文件下文记录的是 **v1 历史实验**（2026-12-12~14），存在评审发现的归一化统计与消融模块容量等已知问题；v2（Track A）最终主结果将由统一汇总脚本 `scripts/summary.py` 从入库原始指标重新生成，v1 不混入 v2 均值。且 Git 历史于 2026-12-31 重写作者署名后旧短哈希已变更，映射说明见最终报告与 v1 归档说明。
>
> 主表与图由脚本生成（`scripts/summary.py`），禁止手抄。
> **当前 v2 最终主结果**：Track A 已于冻结标签 `exp/v2`（commit `4b965875`）下完成 18 组重训与一次性冻结 test 评估，主结果见 `results/tables/main.md`（EfficientViM-M1 60.07±0.58%，ResNet-18 w0.65 73.32±0.35%，ResNet-18 75.68±0.24%）与 `paper/report.md` §5，下列 v1 数值仅作历史对照。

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

口径更正（对应 ISS-10）：此处 62.90% 是 **seed 0 的最佳验证集准确率**，而 73.30% 是 ResNet-18 w0.65 的 **3 种子测试集均值**，两者口径不同不能直接横比；并且 `2e-3` 位于候选网格上界（3e-4/1e-3/2e-3）仍上升，只能称“本次候选中验证表现最好的 lr”。学习率从 1e-3 翻倍到 2e-3（+1e-3），带来的是验证精度从 60.40% 提升到 62.90%（**+2.50 个百分点**），并非“学习率提高 2.5 个点”。主表保留统一 1e-3 以保证跨模型协议一致，等 lr 预算基线补调见 v2 补充对照。

## 测试集评估（2026-12-14）

- 评估 commit：45468c2（frozen），每个 run 只评估一次；
- 产物：predictions.npz、confusion.npy、test_metrics.json；
- 入口（当前版本需显式传冻结 commit）：`python scripts/run_eval.py --frozen-commit <40位commit SHA>`；v1 当时由旧版脚本内部取 HEAD 评估。

## 已知说明

- 训练跨越 3 个 commit（2e26d18 / e0812d6 / 45468c2），其间只新增模型类与评估脚本，训练逻辑未变；
- A1 消融在 38eb586 修复 `ablate_hsm` 后才真正生效（此前的 3 个无效 run 已删除重跑）。
