# P1 EfficientViM（CIFAR-100）实验计划

> 依据：指导书 p5–p6；官方仓库 mlvlab/EfficientViM；本机可行性验证（见仓库内 [`docs/spike-report.md`](spike-report.md)）。
> 选题变更说明：课程最初封面模板/立项计划按项目 4（P4，Uncertainty Weighted Gradients 校准）拟定（见外层旧 `project-plan.md` 与归档的 [`docs/topic-selection.md`](topic-selection.md)）；2026-12-12 按事先约定的“2 小时内跑通最小前向即换 P1”判定规则完成纯 PyTorch spike 并判定 GO（见 [`docs/spike-report.md`](spike-report.md)），确认官方模型不需要 `mamba-ssm`/`causal-conv1d` CUDA 扩展，遂改选项目 1（P1，EfficientViM）并同步修改封面论文题目为 EfficientViM 复现报告。
> 范围：只做 CIFAR-100 主实验，不做 Tiny-ImageNet 扩展。

## 1. 目标与假设

- H1：相近参数/FLOPs 下，课程版 EfficientViM 相对 ResNet-18 / MobileNetV3-Small 有更好的精度—成本折中。
- H2：HSM 的增益不能仅由参数量增加解释（等容量卷积替代消融）。
- H3：理论效率不等于单图实测延迟；吞吐与 batch-1 延迟可能给出不同排序。

## 2. 数据

- CIFAR-100，官方 50k/10k；固定划分 seed=0：45k train / 5k val，test 封存。
- 划分与归一化统计量：`data/splits/cifar100_seed0.json`、`data/splits/cifar100_stats.json`。
- 划分生成：`python scripts/make_splits.py --seed 0`。

## 3. 模型与配方

| 模型 | 说明 |
| --- | --- |
| efficientvim_m1（课程版） | 官方 M1 + Stem 两段 stride-2（4×），stage 8→4→2 |
| resnet18_cifar | 3×3 stem、无 maxpool |
| mobilenetv3_small_cifar | timm 主干 + stem stride=1 |
| resnet18_cifar（width≈0.65） | 等参数量对照 |
| efficientvim_m1_ablate_hsm | HSM 换等容量卷积（待实现） |

- AdamW，lr 1e-3，wd 0.05，cosine + 5 warmup，label smoothing 0.1，AMP，batch 128，100 epoch。
- 3 种子（0/1/2），同增强、同 epoch、同调参预算。

## 4. 实验矩阵

- E1 ResNet-18 ×3；E2 MobileNetV3 ×3；E3 EfficientViM ×3
- E4 ResNet-18 w≈0.65 ×3（等参数量对照）；E5 MobileNetV3-Large-100 ×3（≈4.33M，等容量对照，主矩阵跑完后补跑）
- A1 HSM 消融 ×3
- C1 效率表（batch 1/8/32/128，FP32/AMP，预热 100）；C2 逐类准确率与混淆矩阵

## 5. 产物

每个 run：`config.yaml`、`train.log`、`metrics.json`、`run_meta.json`、`best.pt`、`last.pt`；
评估后：`predictions.npz`、`confusion.npy`、`test_metrics.json`。

## 6. 流程

W1 仓库/环境/数据/模型/冒烟 → W2 ResNet-18 三种子 → W3 MobileNetV3 + EfficientViM → W4 等容量对照 + 消融 → W5 效率/混淆矩阵/汇总表 → W6 报告初稿 → W7 冻结 → W8 答辩。

## 7. 风险

- 三模型方差大：报告配对差值，必要时补到 5 种子。
- 等参数量对照不匹配：参数量对齐测试（±5%）。
- 延迟受系统负载影响：同机同进程、预热 100、取中位数并记录环境。
