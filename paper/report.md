# EfficientViM：轻量视觉模型复现与效率分析（论文复现报告）

> 课程项目 1 复现报告初稿。封面信息见文末占位，最终 PDF 由封面模板生成。

## 摘要

本文在 CIFAR-100（32×32）上复现 EfficientViM 的核心结构思想（HSM-SSD + 分层卷积主干），并与 ResNet-18、MobileNetV3-Small 在统一训练配方、相同数据划分和三种子下做精度—成本对比。为适配 32×32 输入，把官方 16× 下采样的 Stem 改为 4× 下采样，并保持三个 stage 的 HSM-SSD 结构不变。实验得到三个主要发现：（1）在课程规模下，EfficientViM 的 test 准确率（60.51%）明显低于参数量更接近的 ResNet-18 w0.65（73.30%），H1 不成立；（2）去掉 HSM 后准确率反而略升（61.89%），HSM 在缩减设置下未表现出增益，H2 不成立；（3）EfficientViM 的 FLOPs 仅为 ResNet-18 的 1/7.7，但 batch-1 延迟是它的 5.8 倍，理论效率与实测延迟严重背离，H3 成立。上述负结果与效率背离共同说明：在 32×32 小图上，"更省 FLOPs 的 Mamba 式结构"并不自动带来更优的精度—成本折中，结构优势高度依赖分辨率、训练预算与硬件实现。

**关键词**：EfficientViM；状态空间模型；HSM；CIFAR-100；效率测量；负结果

## 1 引言

### 1.1 研究问题

视觉 Mamba（Vision Mamba）用状态空间模型（SSM）替代自注意力，把复杂度从平方降到线性，被认为是高分辨率视觉的候选骨干。EfficientViM（CVPR 2025）进一步把 Mamba-2 的 State Space Duality（SSD）与隐藏状态混合（Hidden State Mixer, HSM）引入视觉，声称在 ImageNet 上取得更好的精度—效率折中。

本文的研究问题是：**在 CIFAR-100 这类小分辨率、小数据规模的任务上，EfficientViM 是否仍能在相近参数量/计算量下优于经典轻量 CNN？** 将这一总问题拆为三条可检验假设：

- **H1**：在相近参数量/FLOPs 下，课程规模 EfficientViM 相对 ResNet-18 或 MobileNetV3-Small 有更好的准确率—成本折中；
- **H2**：HSM 带来的增益不能仅由参数量增加解释（用等容量卷积替代 HSM 后应出现性能下降）；
- **H3**：论文中的理论效率（FLOPs）不等于单张图像实测延迟，吞吐与 batch-1 延迟可能给出不同排序。

### 1.2 本文贡献

1. 完成官方 EfficientViM 的课程规模移植（含 32×32 适配的 Stem 改造）与完整工程化（配置化、三种子、自动汇总、单元测试）；
2. 在统一配方下给出三模型 + 等容量对照 + HSM 消融的完整结果；
3. 用实测延迟与 FLOPs 对比验证 H3，并报告 H1/H2 不成立的负结果及其原因分析。

## 2 相关工作

- **视觉 Mamba**：Vim（ICLR 2024）、VMamba（NeurIPS 2024）把双向 SSM 用于视觉分类，强调线性复杂度。
- **高效视觉骨干**：ResNet-18、MobileNetV3-Small 是课程要求的经典轻量基线；前者靠残差与卷积，后者靠深度可分离卷积与 SE。
- **效率测量**：FLOPs 只反映计算量，不反映 GPU 利用率；batch-1 延迟与吞吐是部署侧更直接的指标。EfficientViM 的 SSD 以矩阵乘实现，小 batch 下 GPU 利用率是潜在瓶颈。

## 3 方法

### 3.1 整体结构

课程版 EfficientViM 保留官方骨架：卷积 Stem → 3 个 stage（每个 stage 由若干 EfficientViMBlock 堆叠，block 内顺序为 DWConv → HSM-SSD → DWConv → FFN，均带 LayerScale 残差）→ 多阶段隐藏状态融合（4 个分类头按 softmax 权重加权）→ 分类输出。按 M1 配置：embed_dim=[128,192,320]，depths=[2,2,2]，state_dim=[49,25,9]。

### 3.2 HSM-SSD

HSM-SSD 用 1×1 投影生成 B、C、dt，经深度可分离卷积做局部混合后，用 softmax 得到状态转移，并以矩阵乘实现全局状态混合；隐藏状态再经 hz 投影、SiLU 门控与输出投影。与标准 Mamba 的递归扫描不同，矩阵乘形式在 GPU 上更易并行。

### 3.3 课程适配

官方 Stem 为 4 段 stride-2（16× 下采样），面向 224×224 输入（stage 分辨率 14→7→4→2）。CIFAR-100 为 32×32，若沿用 16× 下采样，stage 分辨率退化为 2→1→1→1，空间结构几乎丢失。本文把 Stem 改为 2 段 stride-2（4× 下采样），stage 分辨率为 8→4→2，与官方比例更接近。该改动仅影响 Stem，HSM-SSD 主体不变。

### 3.4 训练配方

AdamW，lr 1e-3，weight decay 0.05，cosine 衰减 + 5 epoch warmup，label smoothing 0.1，AMP，batch size 128，100 epoch，3 个随机种子（0/1/2），种子固定 Python/NumPy/PyTorch/CUDA。

## 4 实验设置

### 4.1 数据与划分

CIFAR-100 官方 50k 训练 / 10k 测试。固定划分 seed=0：训练集随机抽 10%（5k）作验证，其余 45k 训练；测试集封存，只在最终评估时使用一次。归一化统计量由训练子集计算并写入配置。

### 4.2 模型与对照

| 模型 | 说明 | 参数量 |
| --- | --- | --- |
| EfficientViM-M1（课程版） | 官方 M1 + 4× Stem | 5.75M |
| ResNet-18（CIFAR 版） | 3×3 stem、无 maxpool | 11.22M |
| MobileNetV3-Small（CIFAR 版） | timm 主干 + stem stride=1 | 1.62M |
| ResNet-18 w0.65 | 等参数量对照 | 4.73M |
| MobileNetV3-Large | 等容量对照 | 4.33M |
| EfficientViM（去 HSM） | HSM-SSD 换等容量卷积 | 5.99M |

### 4.3 训练与评测协议

三模型使用完全相同的增强（RandomCrop 32+padding 4、RandomHorizontalFlip）、优化器、学习率、epoch 与调参预算；测试集只评估一次，评估脚本要求提交哈希冻结。

### 4.4 效率测量协议

预热 100 次、每次 CUDA 同步；batch 取 1/8/32/128，FP32 与 AMP 两种精度；每种配置测 100 次取中位数与均值±std；同时报告参数量、FLOPs（torch.utils.flop_counter）、显存峰值（max_memory_allocated）。

### 4.5 论文设置 vs 课程设置

| 项 | 论文 | 本文 |
| --- | --- | --- |
| 数据 | ImageNet-1K（1000 类，1.28M） | CIFAR-100（100 类，50k） |
| 输入 | 224×224 | 32×32 |
| Stem | 4× stride-2（16×） | 2× stride-2（4×） |
| Stage 分辨率 | 14→7→4→2 | 8→4→2 |
| 训练 | 300–450 epoch | 100 epoch |
| 参数量（M1） | 6.7M | 5.75M（100 类） |

> 本文不宣称复现论文的 ImageNet 数字；所有结论限定在课程设置内。

## 5 结果与分析

### 5.1 主结果

| 模型 | 参数量 | FLOPs | val acc | test acc |
| --- | --- | --- | --- | --- |
| ResNet-18 | 11.22M | 1110.9M | 76.10±0.25 | **75.59±0.26** |
| ResNet-18 w0.65 | 4.73M | 464.7M | 73.77±0.11 | 73.30±0.16 |
| EfficientViM-M1 | 5.75M | 145.0M | 60.96±0.48 | 60.51±0.89 |
| EfficientViM（去 HSM） | 5.99M | 136.3M | 62.36±0.08 | 61.89±0.13 |
| MobileNetV3-S | 1.62M | 11.2M | 50.00±0.28 | 48.79±0.39 |
| MobileNetV3-L | 4.33M | 40.4M | 56.82±0.40 | 56.47±0.66 |

### 5.2 效率结果

| 模型 | batch-1 延迟（FP32） | b128 吞吐（AMP） | 显存峰值（b128） |
| --- | --- | --- | --- |
| ResNet-18 | 1.95 ms | 10711.2 img/s | 213.1 MiB |
| ResNet-18 w0.65 | 2.33 ms | 15597.3 img/s | 226.3 MiB |
| EfficientViM-M1 | 11.38 ms | 8260.5 img/s | 96.7 MiB |
| EfficientViM（去 HSM） | 9.43 ms | 10200.3 img/s | 101.6 MiB |
| MobileNetV3-S | 5.62 ms | 21283.7 img/s | 44.5 MiB |
| MobileNetV3-L | 5.03 ms | 18877.1 img/s | 106.3 MiB |

（图：见附录 pareto 图与延迟图；数据由 results/tables/bench_all.json 生成。）

### 5.3 H1：精度—成本折中不成立

在相近参数量区间（4.3–6M），ResNet-18 w0.65（4.73M）为 73.30%，MobileNetV3-L（4.33M）为 56.47%，EfficientViM（5.75M）为 60.51%。EfficientViM 优于 MobileNetV3-L 但明显低于 ResNet-18 w0.65（差 12.8 个点）。在 32×32 上，卷积残差结构仍然占优；EfficientViM 的全局状态混合没有转化为精度收益。

### 5.4 H2：HSM 消融不成立（反向）

用等容量卷积（参数量 +4.1%，FLOPs 更低）替代 HSM-SSD 后，test 准确率从 60.51% 升至 61.89%（+1.38 点），且 batch-1 延迟从 11.38 ms 降至 9.43 ms。也就是说，在课程规模下 HSM 不仅没有带来精度增益，反而增加了计算与延迟。可能的解释：8×8/4×4 的小分辨率下，SSD 的全局混合有效感受野有限，而局部卷积更匹配 CIFAR 的纹理模式。

### 5.5 H3：理论效率不等于实测延迟（成立）

EfficientViM 的 FLOPs（145.0M）约为 ResNet-18（1110.9M）的 1/7.7，但其 batch-1 延迟（11.38 ms）是 ResNet-18（1.95 ms）的 5.8 倍。原因在于：SSD 以矩阵乘实现，batch-1 时矩阵规模小、GPU 利用率低，Python 层开销占比高；而 ResNet 的卷积被 cuDNN 高度优化。该结果支持 H3，也说明"FLOPs 更低"不能直接作为部署优势。

### 5.6 学习率敏感性（补充实验）

对 EfficientViM 单独扫描学习率（seed 0）：3e-4 → 54.18%，1e-3 → 60.40%，2e-3 → 62.90%。最优 lr 比统一配方高 2.5 个点，说明统一配方并非对其完全公平；但最优值仍比同参数量 ResNet-18 w0.65（73.30%）低约 10 个点，H1 的结论不因调参改变。主表保留统一 lr 以保证三模型公平比较。

### 5.7 逐类与失败分析

用测试集评估保存的逐类准确率分析（三种子平均）：

- **所有模型的最难类别一致**：seal（海豹）、otter（水獭）、possum（负鼠）、woman、man、bear、lizard 等外观相近的动物类。ResNet-18 在这类上也只有 0.48–0.55，说明数据本身类内差异大、类间相似度高。
- **最容易类别一致**：road、wardrobe、orange、motorcycle、skunk、sunflower 等纹理/形状特征明显的类别，所有模型都在 0.85 以上。
- **EfficientViM 相对 ResNet-18 的差距集中在精细纹理类**：bear（0.31 vs 0.62）、otter（0.25 vs 0.57）、turtle（0.35 vs 0.62）、woman（0.31 vs 0.58）、squirrel、kangaroo、lizard、lobster，普遍差 0.26–0.32。

解释：在 32×32 下，动物类的判别依赖局部纹理与细节，而课程版 EfficientViM 的 stage 分辨率（8→4→2）与全局状态混合在低分辨率上细节保留不足；卷积残差结构对局部模式更敏感。这与 H1 不成立的观察一致，也提示"提升分辨率/加深 stem"可能是 EfficientViM 在小图上更有效的改进方向。

## 6 局限与伦理

1. **规模限制**：CIFAR-100 32×32 与 ImageNet 224 差异巨大，结论不能外推到论文设置；
2. **训练预算**：100 epoch 对 EfficientViM 不是最优，A2 已显示约 2.5 个点的可调空间；
3. **实现差异**：消融模型推理更快但训练更慢（49 s vs 26 s/epoch），原因是 ConvMixer 的 Python 层反向开销；训练时间对比需谨慎；
4. **硬件**：延迟测量在 RTX 4060 Laptop 上完成，不同 GPU 上排序可能变化；
5. 本文只做分类任务，未涉及检测/分割。

## 7 结论

在 CIFAR-100 课程设置下：（1）EfficientViM 的精度—成本折中不如 ResNet-18，H1 不成立；（2）HSM 在缩减分辨率下没有增益甚至略负，H2 不成立；（3）FLOPs 与实测延迟严重背离，H3 成立。这些负结果并非实现失败，而是说明了视觉 Mamba 结构的优势高度依赖分辨率、训练预算与硬件实现；在部署侧，应以实测延迟而非 FLOPs 作为效率依据。

## 参考文献

1. Lee et al. EfficientViM: Efficient Vision Mamba with Hidden State Mixer based State Space Duality. CVPR 2025.
2. Liu et al. VMamba: Visual State Space Model. NeurIPS 2024.
3. Hatamizadeh et al. MambaVision: A Hybrid Mamba-Transformer Vision Backbone. CVPR 2025.
4. Zhu et al. Vim: Vision Mamba. ICML 2024.
5. He et al. Deep Residual Learning for Image Recognition. CVPR 2016.
6. Howard et al. Searching for MobileNetV3. ICCV 2019.

## 附录

### A. 复现命令

```powershell
python -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements-lock.txt
.venv\Scripts\python.exe -m pip install --no-deps -e .
.venv\Scripts\python.exe scripts\download_data.py
.venv\Scripts\python.exe scripts\make_splits.py --seed 0
.venv\Scripts\python.exe scriptsun_matrix.py --skip-done --resume --output-root results/runs_v2
.venv\Scripts\python.exe scriptsench.py --all --iters 300 --runs-root results/runs_v2 --load-best
.venv\Scripts\python.exe scriptsun_eval.py --frozen-commit <commit SHA> --output-root results/runs_v2
.venv\Scripts\python.exe scripts\export_evidence.py --runs-root results/runs_v2
.venv\Scripts\python.exe scripts\summary.py --metrics-dir results/metrics
```
