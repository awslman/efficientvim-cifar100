# 官方代码仓库审计报告（指导书第 2 周仓库审计交付物）

> 审计与复核日期：2027-01-01（Asia/Shanghai）
> 审计人：麦俊荣（GitHub: awslman）
> 对应任务：ISS-20 / D1-a / D2-g

## 1. 官方仓库与版本固定

| 项 | 核实内容 |
| --- | --- |
| 官方仓库 URL | https://github.com/mlvlab/EfficientViM |
| 主参考代码定位 | `classification/models/EfficientViM.py`、`classification/models/utils.py` |
| 固定 commit SHA（40 位） | `304340cb9c339b61669250d058525c9cdadd5e93` |
| commit 日期 / 提交说明 | 2025-04-22T05:02:22Z / `Update README.md`（GitHub API `commits/main` 实测返回） |
| 默认分支 | `main` |
| 许可证 | **MIT License**，版权行 **`Copyright (c) 2024 MLVLab`** |
| 许可证原文归档 | 仓库内 [`LICENSES/EfficientViM-LICENSE.txt`](../LICENSES/EfficientViM-LICENSE.txt)（逐字节复制官方 `LICENSE`） |
| 论文引用（GB/T 7714） | Lee S, Choi J, Kim H J. EfficientViM: Efficient Vision Mamba with Hidden State Mixer based State Space Duality[C]//Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR). 2025: 14923-14933.（arXiv:2411.15241） |
| 论文开放获取页 | https://openaccess.thecvf.com/content/CVPR2025/html/Lee_EfficientViM_Efficient_Vision_Mamba_with_Hidden_State_Mixer_based_State_CVPR_2025_paper.html |

### 获取方式与网络限制说明
- spike 阶段（2026-12-12，见 [`docs/spike-report.md`](spike-report.md)）`git clone` 曾遇到 `schannel: SEC_E_NO_CREDENTIALS`；本次审计（2027-01-01）实测 `api.github.com` 可达，而 `raw.githubusercontent.com` 出现连接重置。
- 因此本次通过 GitHub 官方 **Contents API（`?ref=304340cb...`）** 拉取上述固定 commit 下的 `LICENSE`、`README.md`、`classification/train.sh`、`classification/main.py`、`classification/models/EfficientViM.py` 与 `utils.py`，并在源码文件头与下表中记录原始文件 SHA256。固定 commit 保证任何人可重拉同一字节内容。

### 拉取的官方原始文件 SHA256（全 64 位）
| 官方路径 | SHA256 |
| --- | --- |
| `LICENSE` | `42f1ef5d2c4966cf9fbda166d30852454b528f19b8c360fa437bdf3fdd889bad` |
| `classification/models/EfficientViM.py` | `c8f1830473b0d6d410fc9345840ea963720964c04a35ee1290fb462772382444` |
| `classification/models/utils.py` | `367c4d7d308d1c5981dd91d95c51110944547ef0c2edf5259df19c942f1546ce` |
| `README.md` | `96e1867b7e2a58663a44a92277d629f16bba9a19fc2a424b53cc4413ddddc9a1` |

## 2. 环境与依赖审计（官方 vs 本课程）

| 项 | 官方 README / requirements.txt / train.sh | 本课程项目 |
| --- | --- | --- |
| Python | `python==3.10`（README conda 命令） | 实测训练/评估环境 **Python 3.13.9**（包声明 `requires-python = ">=3.10"`） |
| PyTorch / torchvision | `pytorch==1.12.1` / `torchvision==0.13.1` | **torch 2.7.1+cu118 / torchvision 0.22.1+cu118**（课程指导书附录要求 PyTorch 2.x；代码使用 `torch.amp.autocast("cuda", ...)` 与 `torch.utils.flop_counter.FlopCounterMode`） |
| CUDA | `cudatoolkit=11.3`（README） | wheel 构建标签 **cu118**（CUDA 运行时 11.8），硬件 RTX 4060 Laptop 8GB |
| timm / numpy | `timm==0.5.4` / `numpy==1.25.0` | **timm 1.0.9 / numpy 2.3.2** |
| fvcore | 顶层 `from fvcore.nn import flop_count`（未做可选导入保护），仅用于官方 `flops()` 方法 | **已移除** fvcore 依赖与模型类 `flops()` 方法；FLOPs 统一由 `evim.efficiency.count_flops`（`FlopCounterMode`）统计 |
| 模型外部 CUDA 扩展 | 分类模型**不依赖** `mamba-ssm` / `causal-conv1d` / triton（纯 PyTorch 实现，spike 已验证） | 同左，Windows 上直接运行 |

## 3. 数据、预训练权重与许可证合规

- **数据集**：CIFAR-100（Alex Krizhevsky, University of Toronto），来源、MD5/SHA256、使用条款与划分防泄漏详见 [`data/README.md`](../data/README.md)。原始图片与压缩包不入 Git，仓库只保存划分索引、统计量 JSON 与说明文档。
- **预训练权重**：**未使用任何预训练权重**（`pretrained=False` 全部从头训练），也不使用知识蒸馏（`distillation=False`）。课程实现已显式移除/拒绝误导性的 `pretrained` 形参：传入 `pretrained=True` 会抛出 `ValueError`。
- **第三方代码标注**：`src/evim/models/efficientvim.py` 与 `src/evim/models/utils.py` 顶部模块 docstring 均写明官方 URL、40 位 commit SHA、原始文件 SHA256、`MIT License, Copyright (c) 2024 MLVLab` 与逐项本地修改清单；官方 MIT LICENSE 全文保存在 `LICENSES/EfficientViM-LICENSE.txt`；根 `README.md` 第 12 节说明第三方来源。

## 4. 本地移植版与官方的差异清单及等价性证明

### 4.1 逐项语义修改清单
1. **Stem 下采样段数与通道比例**：官方 `Stem` 固定 4 段 stride-2（16× 下采样），通道为 `dim//8 → dim//4 → dim//2 → dim`（M1 dim=128 时为 16/32/64/128）。课程适配增加 `stem_strides` 参数：
   - `stem_strides=(2, 2)`（课程 CIFAR 配置）：2 段 stride-2（4× 下采样），通道序列为 **`in_dim(3) → dim//4(32) → dim(128)`**。注意第一段隐藏通道用的是 `dim//4`（32）而非官方第一层宽度的 `dim//8`（16），这是为了 32×32 小图上不过窄的显式结构适配，已在报告 §3.3 与设置差异表中披露。
   - `stem_strides=(2, 2, 2, 2)`：保留官方 4 段通道序列不变。
2. **工厂函数命名与注册机制**：工厂函数从 `EfficientViM_M1..M4` 改为 PEP 8 小写 `efficientvim_m1..efficientvim_m4`（外部 YAML `model: efficientvim_m1` 等键不变）；去掉 `@register_model` 避免污染/覆盖 timm 全局模型注册表；内部由 `evim.models.build_model` 与 `build_model_from_config` 统一构建。
3. **死代码与依赖清理**：移除模型类内依赖 fvcore 且硬编码 `model.cuda()` 的 `flops()` 方法，移除顶层 `fvcore` 导入，统一 FLOPs 口径。
4. **工程规范化**：Ruff（行宽 79）格式化、`super()` 写法更新、消除可变默认参数（`embed_dim` 等默认 `None` 函数内初始化）、类型标注与 Google docstring。
5. **未改动部分（核心承诺）**：`HSMSSD`、`EfficientViMBlock`、`EfficientViMStage`、`LayerScale` 残差结构、`PatchMerging`、4 头融合权重与 heads/norm 的参数名称、张量形状与数学计算逻辑全部保持与官方一致。

### 4.2 与官方 `state_dict` 逐键比对（实测证明）
在审计脚本 `scripts/verify_minimal_forward.py --official-dir <官方源码目录>` 中（fvcore 未安装时仅在内存为 `fvcore.nn.flop_count` 放入占位符以通过官方模块顶层 import，**全程不使用 fvcore 计算 FLOPs**）：

- 官方原版 `EfficientViM_M1(num_classes=1000)` 与本地 `EfficientViM(..., stem_strides=(2,2,2,2))`：
  - `state_dict` 键数均为 **307**，**键差集 = 0**，**形状不匹配数 = 0**；
  - 参数量完全相同：均为 **`6,679,458`**（约 6.679M，报告写 6.7M 正确）。
- `num_classes=100` 时官方 stem 版本参数量 **`5,811,858`**（5.812M）；课程 `stem_strides=(2,2)` 版本参数量 **`5,752,226`**（5.752M，减少约 5.96 万参数主要来自缩短的 Stem）。

完整可复现日志见 [`results/logs/minimal_forward.log`](../results/logs/minimal_forward.log)。

## 5. 最小前向验证结果摘要（课程 M1，batch=2，输入 32×32）

摘自 `results/logs/minimal_forward.log`（脚本实测生成）：

- `patch_embed` 输出：`2 × 128 × 8 × 8`。
- 各 stage 输入空间特征图依次为 **8×8 → 4×4 → 2×2**（官方 224×224 下为 **14×14 → 7×7 → 4×4**）：
  - stage0：`input (2,128,8,8)`，`x_out (2,128,8,8)`，`x_next (2,192,4,4)`，最后 block 隐状态 `h=(2,128,49)`；
  - stage1：`input (2,192,4,4)`，`x_next (2,320,2,2)`，`h=(2,192,25)`；
  - stage2：`input (2,320,2,2)`，末级特征图 `x=(2,320,2,2)`，`h=(2,320,9)`。
- **前 3 个分类头输入是隐状态 `h` 经 `LayerNorm1D` + `adaptive_avg_pool1d(1)` 后的向量**，`h` 最后一维 `49/25/9` 是**状态维度 `state_dim`（论文 N）**，不是空间边长；第 4 个头输入是末级 `x` 经 `LayerNorm2D` + `adaptive_avg_pool2d(1)` 后的向量（维度 320）。脚本验证了按 `softmax(weights)` 手工加权 4 个头 logits 与 `model(x)` 输出在 `atol=1e-5` 内完全一致，最终 logits 形状 `(2, 100)`。

## 6. 官方训练配方与 HSM-SSD 消融事实核对（D1-a）

### 6.1 官方 ImageNet 训练配方（非蒸馏 Base 设置）
来源：论文 arXiv:2411.15241 附录 **Table A（PDF p.9）** 与 **Section A 正文（p.9）**，官方 `README.md`、`classification/main.py` 默认参数与 `train.sh` 示例：

- 轮数：主对比表 **300 epoch**（M1 Top-1 **72.9%**，6.7M 参数，FLOPs 239M）；另报告 **450 epoch**（M1 Top-1 **73.5%**；README 训练示例 `sh train.sh 8 256 450 ...` 即 8 卡 × 每卡 256 = 总 batch **2048** 训练 450 epoch）。README 另给带蒸馏版本（RegNetY-160 教师，300 epoch，M1 **74.6%**）。
- 优化器与调度：**AdamW（动量 β1=0.9, β2=0.999）**，初始学习率 **2e-3** 降至最低 **2e-5**（cosine annealing），warmup **20** epoch，cooldown **10** epoch，weight decay **0.05**，梯度裁剪阈值 **0.02**。
- 正则与增强：**label smoothing 0.1**，RandAugment `rand-m9-mstd0.5-inc1`，Mixup **0.8**，CutMix **1.0**（switch prob 0.5），Random Erasing **0.25**；**EMA decay 0.9995**（正文同时说明采用 MESA 锐度感知训练）。
- 效率测量口径：论文 p.9 说明在 **Nvidia RTX 3090** 上以 **batch size = 256** 报告吞吐与延迟；Table 9 的 `Thr` 单位为 img/s。
- 本课程设置与上述配方的逐项差异（lr=1e-3、batch=128、100 epoch、仅基础翻转裁剪、无 Mixup/CutMix/RandAugment/EMA/MESA）已在 [`docs/settings-diff.md`](settings-diff.md) 和报告 §3.3/§4 明确列出。

### 6.2 官方论文中的 HSM-SSD 消融精确数值（已核实 PDF，非记忆）
来源：论文正文 **Table 9（PDF p.8）** 与附录 **Table C（PDF p.10）**。所有消融在 **ImageNet-1K、EfficientViM-M2、300 epoch、224×224** 下进行：

| 编号 | Token mixer / 配置 | 吞吐 Thr (img/s) | Top-1 (%) | Params | FLOPs |
| --- | --- | ---: | ---: | --- | ---: |
| (A) | EfficientViM-M2 Base（HSM-SSD） | 17,005 | 75.4 | 13.9M | 355M |
| (C) | 替换为 **NC-SSD** | 9,786 | 76.2 | 13.0M | 382M |
| (D) | 替换为 **Self-Attention** | 13,038 | 76.1 | 13.6M | 416M |
| (G) | MSF 用特征图 `x^(s)` 融合替代隐状态 | 17,041 | 75.3 | 13.4M | 355M |
| (H) | 去掉多阶段融合（None） | 17,317 | 75.1 | 13.0M | 354M |

对课程 H2 解读的重要启示：
1. 官方验证 HSM-SSD 价值的对照是 **NC-SSD / 自注意力这类全局 token 混合器**，关注的是**吞吐—精度折中**而非单点精度最高（例如换成 NC-SSD 后 Top-1 反而从 75.4% 变为 76.2%，但吞吐从 17,005 跌到 9,786 img/s，下降约 **42.5%**）。
2. 官方复杂度公式（Table 1，p.3）：HSM-SSD 为 **`O(N D² + L N D)`**，相比 NC-SSD 的 `O(L D² + L N D)` 消除了 `L D²` 的大投影项（将通道混合移到 N 个隐状态上），但保留了 `y = C h` 的 `O(LND)` 读出项；自注意力为 `O(L D² + L² D)`。
3. 课程 H2 用的是**纯局部 3×3 深度卷积 + 等参数通道管线**在 32×32 CIFAR-100 上替代 HSM-SSD，感受野、状态语义、数据规模与训练预算均与官方消融不同，因此两者的结果方向不可直接等同，只能作机制对照讨论（报告中避免把相关性写成因果）。
