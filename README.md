# EfficientViM CIFAR-100 课程复现与效率分析

> 在 CIFAR-100（32×32）上复现 EfficientViM（CVPR 2025）的 HSM-SSD 与多隐状态融合机制，并与经典轻量 CNN 在严格公平协议下比较精度、消融与实测效率。

## 1. 项目名称与一句话简介

**evim-cifar100**：EfficientViM（Efficient Vision Mamba with Hidden State Mixer based State Space Duality）在 CIFAR-100 上的课程复现仓库。本项目在统一训练配方、固定数据划分与 3 个随机种子下，检验论文方法在 32×32 小分辨率、短训练预算场景下是否仍具精度—成本优势，并用多口径实测揭示 FLOPs 与真实推理效率的背离。

- 最终论文复现报告（PDF）：[`paper/麦俊荣 202425310816.pdf`](paper/麦俊荣%20202425310816.pdf)
- 同步 Word 版本：[`paper/EfficientViM_论文复现报告.docx`](paper/EfficientViM_论文复现报告.docx)
- 答辩幻灯片：[`slides/EfficientViM_答辩.pptx`](slides/EfficientViM_答辩.pptx)
- GitHub Actions 状态：<https://github.com/awslman/efficientvim-cifar100/actions>

## 2. 问题定义、适用场景与主要功能

- **研究问题**：在 CIFAR-100（45,000 训练 / 5,000 验证 / 10,000 官方测试，输入 32×32）规模下，课程版 EfficientViM-M1 相对 ResNet-18、窄化 ResNet-18 w0.65、MobileNetV3-S/L 是否仍有精度—成本折中优势（H1）？HSM-SSD 机制是否有超出参数量的正收益（H2）？理论 FLOPs 是否与 batch-1 延迟和批量吞吐背离（H3）？
- **适用场景**：学术教学与可复现工程基准，用于观察小分辨率、有限正则条件下视觉 Mamba 的适配边界与负结果分析。**不适用于**直接替代 ImageNet 级结论或部署到真实敏感分类场景。
- **主要功能**：
  - 课程版 EfficientViM（4× Stem 适配，核心 HSM-SSD / LayerScale / 4 头融合与官方数学逻辑一致）与 4 组 CNN 基线、等模块参数局部卷积消融模型；
  - 严格 YAML 配置校验（未知键报错）、完整断点恢复（模型/优化器/调度器/AMP scaler/RNG）与按验证集 Top-1 选模；
  - 冻结 commit 一次性测试集评估（校验 HEAD 与工作区干净、防重复覆盖、记录权重 SHA256）；
  - 一键汇总（`ddof=1` 样本标准差与配对种子差）、效率基准（多 batch、FP32/AMP）、自动表格/图表/公式与报告导出。

## 3. 方法概述与简明架构图

EfficientViM 用 HSM-SSD（Hidden State Mixer based State Space Duality）替代自注意力：将 1×1 投影加深度卷积拆分为 `B`、`C`、`dt` 并对 `dt + A` 沿序列维做 softmax，压缩得到隐状态槽位表示，再经 `hz_proj` → SiLU 门控 → `out_proj` 得到隐状态 `h`，由 `y = h @ C` 读出回空间序列。官方论文复杂度口径为 `O(ND² + LND)`，将主要通道投影从序列长度 `L` 转移到压缩隐状态维度 `N`。

模型前 3 个分类头池化各 stage 最后一个 Block 的隐状态 `h`（最后一维 `49/25/9` 为隐状态槽位数而非空间边长），第 4 个头池化末级空间特征图 `x`，最终由可学习 `softmax` 权重加权 4 个头 logits。Block 内顺序为 DWConv1 → LN → HSM-SSD → DWConv2 → FFN，四子层均带 LayerScale 残差（`alpha = sigmoid(p)`，参数 `p` 初值 `1e-4`）。

![课程版 EfficientViM-M1 架构与数据流](results/figures/architecture.png)

## 4. 环境要求与安装步骤

- **Python**：包声明 `>=3.10`；本报告全部实验与锁定文件实测环境为 **Python 3.13.9**（64 位），其他 Python 3.10/3.11 小版本未逐一实测，建议优先使用 3.13。
- **PyTorch / CUDA**：实测 **torch 2.7.1+cu118 / torchvision 0.22.1+cu118**（CUDA 运行时 11.8、cuDNN 90100），硬件为 RTX 4060 Laptop 8GB；CPU 环境亦可运行 smoke 与单元测试。
- **虚拟环境**：推荐使用独立 `.venv`，**不要**混用其他项目的 Python 或外部 `PYTHONPATH`。

### 0. 获取仓库

推荐用 `git clone` 获取完整仓库（带 `.git` 元数据，可跑通全部冻结评估与冒烟校验）：

```bash
git clone https://github.com/awslman/efficientvim-cifar100.git
cd efficientvim-cifar100
git checkout v1.0.3
```

若直接下载 GitHub ZIP 解压（无 `.git` 目录），`reproduce.py --mode smoke` 也可运行，但真实数据集的正式训练与冻结测试评估仍需在 git 仓库内进行。

### 方式 A：标准开发安装（自动装最新兼容依赖）

```bash
python -m venv .venv
# Windows PowerShell: .venv\Scripts\Activate.ps1
# Linux/macOS bash:   source .venv/bin/activate
pip install torch==2.7.1+cu118 torchvision==0.22.1+cu118 --index-url https://download.pytorch.org/whl/cu118
pip install -e ".[dev]"
```

### 方式 B：锁定文件安装（严格复现本报告精确版本，推荐）

`requirements-lock.txt` 已将 cu118 的 `torch` 与 `torchvision` 作为 Step 1 前置安装（正文中已注释排除，避免 pip 去 PyPI 找不到 `+cu118`），其余依赖按锁定版本安装：

```bash
python -m venv .venv
# 激活虚拟环境后执行：
pip install torch==2.7.1+cu118 torchvision==0.22.1+cu118 --index-url https://download.pytorch.org/whl/cu118
pip install -r requirements-lock.txt
pip install --no-deps -e .
```

说明：本项目无外部 API Key、无需 `.env`。若国内网络访问 PyPI 慢，普通依赖步骤可加 `-i https://pypi.tuna.tsinghua.edu.cn/simple`（torch 的 cu118 步请保留官方 PyTorch 索引或自行选择可靠镜像）。早期 `setup_env.py` 已废弃并移除，请使用上述标准安装流程。

## 5. 数据获取与目录放置

- **数据来源**：CIFAR-100 Python 版（Alex Krizhevsky, University of Toronto），官方 URL：`https://www.cs.toronto.edu/~kriz/cifar-100-python.tar.gz`。
- **完整性校验**：压缩包大小 `169,001,437` 字节；MD5 `eb9058c3a382ffc7106e4002c42a8d85`；SHA256 `85cd44d02ba6437773c5bbd22e183051d648de2e7d6b014e1ef29b855ba677a7`。
- **放置位置**：下载后放至 `data/raw/cifar-100-python.tar.gz`（运行 `download_data.py` 会自动下载并校验 MD5）。代码支持直接读取该 tar 包而无需解压；仓库只跟踪划分索引与统计量，**不分发原始图像**。
- **执行命令**：

```bash
python scripts/download_data.py --root data/raw
python scripts/make_splits.py --seed 0
```

- **固定划分与统计量**：`random.Random(0)` 从官方 50,000 训练索引中取前 5,000 作验证集，其余 45,000 作训练集；官方 10,000 测试集原样封存。归一化在全部 45,000 个 train 索引上拟合（先 `reshape(-1, 3, 32, 32)` 还原通道）：`mean ≈ [0.5074602, 0.4869816, 0.4410885]`，`std ≈ [0.2672886, 0.2563932, 0.2761981]`（ddof=0）。详细条款与说明见 [`data/README.md`](data/README.md)。

## 6. 最小可运行示例（5 分钟以内，无需 GPU 与数据下载）

最小自检命令使用合成随机数据与标签在 CPU 上跑 2 个 epoch 的小宽度 ResNet-18，验证训练、保存 checkpoint、冻结评估与文件产出的完整机制（随机数据下准确率接近 4 分类随机水平 ~0.25，仅验证代码可运行性，不代表模型精度）：

```bash
python scripts/reproduce.py --mode smoke
```

**真实运行输出示例**（在干净 `.venv`、Python 3.13.9 / torch 2.7.1 下实测；默认输出目录为 `results/smoke/seed0`）：

```text
[reproduce smoke OK] dir=results/smoke/seed0 best_val_acc=0.2188 test_acc=0.3125 elapsed=1.0s
note: smoke uses synthetic random data/labels (chance acc ~0.25); it verifies code mechanics, not model accuracy.
```

（不同机器上耗时与随机批次抽样对应的准确小数可能略有浮动，只要正常退出且打印 `[reproduce smoke OK]` 即通过；同时生成 `best.pt`、`last.pt`、`metrics.json`、`config.yaml`、`run_meta.json`、`test_metrics.json` 等文件。）

**最小前向形状与官方等价性验证**：运行 `python scripts/verify_minimal_forward.py` 可打印各 stage 的输入/输出张量形状与隐状态维度；传入 `--official-dir <官方源码目录>` 可与官方原版模型逐键比对 `307/307` 个 `state_dict` 键。本仓库留档日志见 `results/logs/minimal_forward.log`。

## 7. 训练、评估、效率测量与一键复现

以下命令中冻结评估所需的 commit 哈希统一通过 `git rev-parse HEAD` 动态获取真实值（在对应 checkout 的干净 HEAD 上执行；Windows PowerShell 用 `$fc = git rev-parse HEAD`，bash 用 `fc=$(git rev-parse HEAD)`）：

```bash
# 1) 训练矩阵（6 组 × 种子 0/1/2，写入 results/runs_v2，支持断点恢复与跳过已完成项）
python scripts/run_matrix.py --output-root results/runs_v2 --skip-done --resume

# 2) 单独训练 / 评估 / 测速（CLI 入口）
python -m evim.cli train --config configs/cifar100_efficientvim_m1.yaml --seed 0
fc=$(git rev-parse HEAD)   # PowerShell: $fc = git rev-parse HEAD
python -m evim.cli evaluate --config configs/cifar100_efficientvim_m1.yaml --seed 0 --frozen-commit "$fc"
python -m evim.cli bench --all --iters 300 --load-best --runs-root results/runs_v2 --out results/tables/bench_all.json

# 3) 冻结评估与效率重测脚本封装
python scripts/run_eval.py --frozen-commit "$fc" --output-root results/runs_v2
python scripts/bench.py --all --iters 300 --load-best --runs-root results/runs_v2 --out results/tables/bench_all.json

# 4) 等学习率预算探针（仅 seed 0 看验证集）与补调
python scripts/run_lr_search.py --output-root results/lr_probes_v2 --reuse-main results/runs_v2
python scripts/run_lr_tuned.py --phase train
python scripts/run_lr_tuned.py --phase eval --frozen-commit "$fc"
python scripts/run_lr_tuned.py --phase report

# 5) 一键完整复现入口（内部统一以当前 Python 解释器串行调用各步骤）
python scripts/reproduce.py --mode full --frozen-commit "$fc" --output-root results/runs_v2

# 6) 离线汇总、图表、误差分析与 PDF/DOCX 报告
# fresh clone（无权重、无数据 tar）可直接原样执行本块全部命令，全部退出码 0 且表格零 diff：
python scripts/summary.py --metrics-dir results/metrics
python scripts/make_figures.py
python scripts/analyze_errors.py --metrics-dir results/metrics
python scripts/make_architecture_fig.py
python scripts/render_formulas.py
python scripts/build_report_markdown.py
python scripts/build_report.py

# 以下两条仅在本地刚训练完、需要把 runs 目录导出为轻量证据时执行（fresh clone 已入库轻量证据，请勿执行）：
# python scripts/export_evidence.py --runs-root results/runs_v2 --out-dir results/metrics
# python scripts/export_evidence.py --runs-root results/runs_lr_tuned_v2 --out-dir results/metrics_lr_tuned --keys evim_m1 resnet18 mobilenetv3

# 只有需要重新生成失败样本原图网格 failure_cases.png 时，才先下载数据 tar 并额外传 --runs-root（本地有 predictions.npz）：
# python scripts/analyze_errors.py --metrics-dir results/metrics --runs-root results/runs_v2
```

> 注意：`evaluate` 默认拒绝在脏工作区运行或覆盖已有 `test_metrics.json`，确需重评时显式加 `--overwrite` 并理解其含义。从头重训与补调的完整 PowerShell 步骤（含环境安装）见最终报告附录 A；本文 `v1.0.3` 标签对应最终提交源码（含标准 `nvidia-smi` 原始输出与离线误差分析，`v1.0.2`/`v1.0.1`/`v1.0.0` 为历史版本），历史实验冻结训练标签 `exp/v2` 指向 commit `4b965875df837838caec9052f323ccc351ba2b68`。大权重 `*.pt` 与 `predictions.npz` 留在本地不入 Git；本仓库已提交轻量证据 `results/metrics/` 与 `results/metrics_lr_tuned/`，直接运行第 6 步即可在无权重、无数据 tar 的 fresh clone 离线重算全部主表、逐类/超类/混淆表与混淆图；离线缺输入时 `analyze_errors.py` 仅跳过 `failure_cases.png` 原图网格重绘并保留已有样本元数据（需要强制生成样本图可加 `--strict-samples`）。

## 8. 测试与代码检查命令

本项目统一使用 **Ruff** 同时完成 lint 与格式化（替代 black/isort/flake8 多套工具组合，避免规则冲突），并在 CI 中强制执行行覆盖率 ≥70% 门禁：

```bash
ruff check .
ruff format --check .
pytest -q
pytest --cov=evim --cov-report=term-missing --cov-fail-under=70
```

在本机干净 `.venv`（Python 3.13.9）实测：`ruff check .` 与 `ruff format --check .` 全部通过，`pytest` 54 项测试全部通过（含 `tests/unit/` 与 `tests/integration/` 端到端冒烟测试），核心包 `evim` 行覆盖率 **91.30%**。源码与脚本均不依赖本机外部解释器路径或外部 PYTHONPATH，可在全新克隆中独立运行。

## 9. 主要结果与指标口径

下表与最终 PDF 报告主表（表 6）完全一致，由 `scripts/summary.py` 从已入库 `results/metrics/` 自动生成。**指标口径**：Top-1 准确率（%），越高越好；数值为 **3 个随机种子的 `mean ± 样本标准差 s`（n=3，ddof=1）**；模型选择仅用 5,000 张验证集的 best Top-1 保存 `best.pt`，测试集（官方 10,000 张）只在方案冻结后对 `best.pt` 评估一次；统一主配方为 AdamW lr=1e-3、weight decay 0.05、batch 128、100 epoch、warmup 5、label smoothing 0.1、AMP；测试硬件为 RTX 4060 Laptop 8GB。

| 模型 | 种子数 n | Test Top-1 (%) | 最优 Val Top-1 (%) | lr |
| --- | ---: | ---: | ---: | ---: |
| ResNet-18 | 3 | 75.68 ± 0.24 | 76.35 ± 0.45 | 0.001 |
| ResNet-18 w0.65 | 3 | 73.32 ± 0.35 | 73.68 ± 0.33 | 0.001 |
| EfficientViM-M1 | 3 | 60.07 ± 0.58 | 60.41 ± 0.58 | 0.001 |
| EfficientViM (ConvMixer 消融) | 3 | 60.24 ± 0.41 | 61.06 ± 0.89 | 0.001 |
| MobileNetV3-S | 3 | 48.89 ± 1.55 | 50.40 ± 1.11 | 0.001 |
| MobileNetV3-L | 3 | 56.74 ± 0.82 | 56.89 ± 1.47 | 0.001 |

核心结论（仅限上述课程规模）：

- **H1 不成立**：EfficientViM-M1 落后参数量接近的 ResNet-18 w0.65 配对均值 **13.24 ± 0.89 个百分点**（远超种子波动），参数量口径下被 ResNet-18 w0.65 严格 Pareto 支配；FLOPs 口径下其 145.0M FLOPs 虽远低于 CNN，仍只换来 60.07% 精度。
- **H2 未获支持**：等模块容量 ConvMixer 消融（单模块参数差在 ±0.24% 内，整网参数差 -0.0074%）与 Evim 的配对测试差仅为 **+0.17 ± 0.43 个百分点**，与种子波动同量级。
- **H3 成立**：Evim FLOPs（145.0M）仅为 ResNet-18（1110.9M）的约 1/7.7，但 batch-1 FP32 中位延迟（8.59 ± 1.51 ms）却是 ResNet-18（2.53 ± 0.68 ms）的 3.40 倍；batch-128 下 Evim 的 FP32 吞吐（11,202.1 img/s）约为 ResNet-18（5,676.2）的 1.97 倍，而 AMP 吞吐榜首变为 MobileNetV3-S（23,755.4 img/s），Evim 排末位（10,611.2 img/s）。
- **等 lr 预算补调**：各自在 `{3e-4, 1e-3, 2e-3}` 内按 seed 0 val 选 lr 后，Evim 在 lr=2e-3 下 test 为 `63.09 ± 0.90%`（仍远低于未调参 ResNet-18 w0.65），ResNet-18 单种子选出的 3e-4 在 3 种子下反而降至 `75.05 ± 0.19%`。三者最优 lr 均位于候选网格边界，详见 [`results/tables/lr_tuned.md`](results/tables/lr_tuned.md) 与效率明细 [`results/tables/efficiency.md`](results/tables/efficiency.md)。

## 10. 目录结构

```text
.
├── src/evim/                  # 核心包：config/train/evaluate/bench/efficiency/data/stats/cli 与模型实现
│   └── models/                # efficientvim.py（课程移植）、utils.py、baselines.py、ablation.py（ConvMixer）
├── tests/                     # unit/ 单元测试与 integration/ 端到端冒烟测试
├── configs/                   # 6 组实验 YAML 配置
├── data/                      # README.md 数据说明；splits/ 固定划分与统计量（raw/ 与解压数据不入库）
├── docs/                      # 官方审计、设置差异、团队贡献、答辩 Q&A 与逐页讲稿
├── results/
│   ├── metrics/               # 主矩阵 18 个 run 的轻量证据（入库，可直接汇总出表）
│   ├── metrics_lr_tuned/      # 补调 9 个 run 轻量证据、探针摘要与 manifest（入库）
│   ├── tables/                # 脚本生成的 CSV/Markdown 表、bench_all.json、error_analysis.json
│   ├── figures/               # 脚本生成的全部架构/曲线/散点/延迟/混淆/失败样本图与公式 PNG（入库）
│   ├── environment/           # 环境快照、nvidia-smi 标准输出与 NVML API 遥测记录
│   └── v1_archive/            # 早期 v1 结果只读归档（不混入 v2 表格；含哈希映射说明）
├── paper/                     # report.md、report_template.docx、生成报告脚本产物与最终命名 PDF
├── scripts/                   # 数据下载、划分、训练/评估/bench/lr/汇总/图表/报告构建与 reproduce.py
├── slides/                    # 10 分钟答辩 PPT（EfficientViM_答辩.pptx）
└── LICENSES/                  # 第三方官方 MIT 许可证原文（EfficientViM-LICENSE.txt）
```

## 11. 团队分工与贡献说明

本小组实际人数为 **1 人**：**麦俊荣**（学号 `202425310816`，班级 `24级计算机8班`）。四个课程角色全部由本人承担：

| 姓名 / 学号 | 承担角色 | 核心职责 |
| --- | --- | --- |
| 麦俊荣 / 202425310816 | 项目协调、数据与评测、模型与训练、实验与写作 | 选题立项、官方审计与许可证合规、环境与 CI/PR 流程；归一化 bug 修复、划分防泄漏与冻结评估；EfficientViM 移植与等容量消融、断点与配置校验；Track A 重训、lr 补调、图表生成、报告/PPT/Q&A 撰写与核验 |

- 详细贡献与真实 PR/commit 证据：[`docs/team-contributions.md`](docs/team-contributions.md) 与最终 PDF 报告“团队分工与个人贡献”小节。
- **生成式 AI 使用说明位置**：最终 PDF 报告“生成式 AI 使用说明”小节、`docs/team-contributions.md` 第 3 节（使用工具为 **Kimi、DeepSeek**，含四项真实用途与四项人工核验方式）。
- 分支/提交规范与 PR 流程见 [`CONTRIBUTING.md`](CONTRIBUTING.md)。

## 12. 已知限制、许可证与第三方代码来源

- **已知限制**：
  - 结论仅限 32×32 CIFAR-100、45k 训练与 100 epoch 统一配方下的课程设置，不能外推到 ImageNet 高分辨率或所有小图任务，也不能排除所有超参/实现因素；课程版 Stem 首层宽度改为 `dim//4=32`（官方 `dim//8=16`），未启用官方 RandAugment/Mixup/CutMix/EMA。
  - 消融对齐了参数量（±0.24%），但 ConvMixer 在全部空间 token 上做通道投影使 FLOPs 高出 18.0%（171.0M vs 145.0M），且局部卷积对照与官方 NC-SSD/Self-Attention 消融对象不同。
  - 主实验为统一 lr=1e-3 预算而非各自精调最优；补调只覆盖 3 档学习率且最优值全在网格边界，选 lr 仅看 seed 0 单种子验证集（存在选择噪声）；基线 MobileNetV3-S 在该配方下明显过拟合。
  - 未设置 FLOPs 严格约等于 145M 的 CNN 对照；种子数 n=3；模型未做温度缩放校准，高置信误分存在过度自信。
  - 标准命令行 `nvidia-smi` 的完整原始输出已存档于 `results/environment/nvidia-smi.txt`（驱动 591.86、NVIDIA GeForce RTX 4060 Laptop GPU、显存 8,188 MiB；表头 CUDA Version 13.1 为驱动支持的最高 CUDA 版本，PyTorch 实际使用向下兼容的 CUDA 11.8 运行时），并通过 NVML 动态库遥测记录（`results/environment/nvml-api.txt`）与 PyTorch CUDA 实测交叉确认一致。
- **许可证**：本项目自研代码采用 **MIT License**（详见根目录 `LICENSE`）。移植自 EfficientViM 官方仓库的部分遵循原官方 **MIT License, Copyright (c) 2024 MLVLab**，许可证原文归档于 [`LICENSES/EfficientViM-LICENSE.txt`](LICENSES/EfficientViM-LICENSE.txt)。
- **第三方代码来源**：官方仓库 <https://github.com/mlvlab/EfficientViM>，固定审计 commit `304340cb9c339b61669250d058525c9cdadd5e93`。移植文件为 `src/evim/models/efficientvim.py` 与 `src/evim/models/utils.py`，本地修改要点（`stem_strides` 适配、PEP 8 工厂函数名与去除全局注册副作用、移除 fvcore 依赖、类型与格式化）及等价性证明详见 [`docs/repo-audit.md`](docs/repo-audit.md) 与两文件顶部 docstring。论文引用：Lee S, Choi J, Kim H J. EfficientViM: Efficient Vision Mamba with Hidden State Mixer based State Space Duality. CVPR 2025: 14923-14933（官方开放获取页：<https://openaccess.thecvf.com/content/CVPR2025/html/Lee_EfficientViM_Efficient_Vision_Mamba_with_Hidden_State_Mixer_based_State_CVPR_2025_paper.html>）。
- **数据条款**：CIFAR-100 来源与学术使用条款见 [`data/README.md`](data/README.md)；仓库不再分发原始图片，仅作课程学术复现基准使用。
