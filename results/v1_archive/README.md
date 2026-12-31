# v1 历史结果归档（仅供审计与追溯，绝不与 v2 混用）

本目录保存 ISS-05（归一化统计通道错位修复）与 ISS-06（消融模块等容量重构）修复
**之前**完成的 v1 实验轻量证据，用于审计追溯与新旧对比说明。

## 已知缺陷（v1 为何作废重训）

1. **归一化统计 bug**：v1 实际使用的统计量见 `cifar100_stats_v1.json`
   （三通道均值均约 `0.4778`、标准差均约 `0.2676`，并非 CIFAR-100 真实逐通道
   统计）。修复后全 45,000 张训练图的准确统计见仓库
   `data/splits/cifar100_stats.json`。
2. **消融模块容量失配**：v1 的 ConvMixer 替代模块在 stage 1/2 参数量高于被替换的
   HSM-SSD，无法严格隔离模块机制变量。v2 已改为逐模块等容量替代（参数误差在
   ±0.3% 以内，接口不变）。

## 目录内容与追溯规则

- `metrics/<exp_key>/seed<s>/`：6 组主实验 × 3 种子（共 18 个 run）的
  `config.yaml`、`metrics.json`、`test_metrics.json`、`run_meta.json`、
  `train.log`、`confusion.npy`。
- `lr_probes/`：v1 仅对 EfficientViM 额外跑过的学习率探针（`lr=3e-4`、`2e-3`）
  轻量文件，未给基线同等预算（该不公平性在 v2 通过 ISS-09 等预算补调解决）。
- `cifar100_stats_v1.json`：从提交 `f0edf50` 提取的 v1 归一化统计文件。
- `bench_all_v1.json`、`tables_v1/`：v1 的旧效率与汇总快照（注意 v1 延迟测试为
  随机初始化模型、std 口径与负载均不同，v2 会重新测量）。

**大权重不入库**：v1 的 `best.pt` / `last.pt` 与 `predictions.npz` 仅保留在原作者
本地磁盘，未提交 Git。

**commit 哈希说明**：`run_meta.json` 中的 `commit`（`2e26d189…`、`e0812d62…`、
`45468c26…`、`9c6a169e…`）是历史提交署名统一改写（filter-branch）**之前**的旧
提交哈希；改写只修改了作者元数据，代码内容树（tree）未变，但这些旧哈希在当前
重写后的提交图中不可直接 `checkout`。各 run 对应的配置与超参已完整保存在同级
`config.yaml` 中。v2 全部主实验统一在同一个冻结 commit（Git 标签 `exp/v2`）
下训练与评估，消除了跨 commit 训练的问题。

**红线**：严禁用 v2 修复后的统计文件重新评估 v1 旧权重来冒充新结果，也严禁把本
目录的任何数字混入 v2 主表均值。
