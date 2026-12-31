# 论文结构卡：EfficientViM

- 论文：Lee S, Choi J, Kim H J. EfficientViM: Efficient Vision Mamba with
  Hidden State Mixer based State Space Duality[C]//CVPR. 2025: 14923-14933.
  （arXiv: 2411.15241；CVPR 官方页码 14923–14933）
- 官方代码：https://github.com/mlvlab/EfficientViM
- 审计固定 commit：`304340cb9c339b61669250d058525c9cdadd5e93`（MIT License, Copyright (c) 2024 MLVLab）
- 详细仓库审计见 [`docs/repo-audit.md`](repo-audit.md)。

## 核心结构（已与源码和论文核对）

1. **卷积 Stem**：官方默认 `stem_strides=(2, 2, 2, 2)`，4 段 stride-2 共 16×
   下采样；通道依次为 `dim//8 → dim//4 → dim//2 → dim`。
2. **3 个 Stage**：每 stage 堆叠 EfficientViMBlock；block 内顺序为
   DWConv1 → (LN) → HSM-SSD → DWConv2 → FFN（1×1 扩展比 4），四个子层均带
   `alpha = sigmoid(参数)`（初值 1e-4）的 LayerScale 残差缩放。
   - PatchMerging 位于前两个 stage 末尾，空间分辨率减半、通道升维。
   - 官方 224×224 输入下，**各 stage 输入空间分辨率为 `14 → 7 → 4`**
     （3 个 stage；末级特征图为 `4×4`，不存在第 4 个 `2`）。
   - 课程版 `stem_strides=(2, 2)`（4× 下采样），32×32 输入下各 stage 输入
     空间分辨率为 `8 → 4 → 2`（前两级 PatchMerging 输出 4×4、2×2，末级最终特征图为 2×2）。
3. **HSM-SSD（核心机制）**：不是“在隐藏状态上做局部卷积混合”，而是把 SSD 中
   原本作用于 token 序列维 `L` 的**通道混合/门控与输出投影**（`hz_proj`、
   `out_proj`）移到压缩隐状态维度 `N`（`state_dim`，M1 为 49/25/9）上进行：
   - 先在 token 序列上计算压缩隐状态 `h_in = (A ⊙ B)^T x`（代码张量布局为
     `(B, d_model, N)`），对应论文 Algorithm 1（p.4）第 4 步；
   - 随后在长度为 `N` 的隐状态序列上做 1×1 投影 `hz_proj` 与 SiLU 门控、
     `out_proj` 得到隐状态表征 `h`（论文 eq.11 `h = h_in W_z` 等，`O(ND²)`）；
   - 输出 `y = h @ C` 投影回 token 序列 `L`（`O(LND)`）。
   - 论文 Table 1（p.3）复杂度对比：自注意力 `O(LD² + L²D)`，SSD/NC-SSD
     `O(LD² + LND)`，HSM-SSD **`O(ND² + LND)`**（当 `N ≪ D` 时显著降低平方项
     通道混合开销）。
4. **多阶段隐状态融合（MSF，4 个分类头）**：
   - 前 3 个头输入的是各 stage 最后一个 block 返回的 **SSD 隐状态 `h`**，
     其形状为 `(B, C, state_dim)`——最后一维是状态数 `N`（49/25/9），
     **不是空间边长**！代码中先做 `LayerNorm1D`（沿 C 维），再做
     `adaptive_avg_pool1d` 平均池化，最后过线性分类头 `Linear(C, num_classes)`。
     （注：代码顺序为 LN → Pool，与论文式(12)先写池化在表述顺序上略有差异，
     本报告公式按代码实际顺序给出。）
   - 第 4 个头作用在最终下采样特征图 `x`（`(B, C, H, W)`）上，经
     `LayerNorm2D` + `adaptive_avg_pool2d` + `Linear`。
   - 最终 logits 为 4 个头 logits 经 `softmax(weights)`（可学标量 β）加权求和
     （论文式 13）。

## 官方消融中 HSM-SSD 的真实对照（用于正确解读课程 H2）

论文正文 Table 9（p.8）与附录 Table C（p.10），在 **ImageNet-1K、M2、224×224、
300 epoch** 下把 token mixer 替换为：
- Base（HSM-SSD）：吞吐 17,005 img/s，Top-1 **75.4%**，参数 13.9M，FLOPs 355M；
- 换成 **NC-SSD**：吞吐 9,786 img/s，Top-1 **76.2%**，参数 13.0M，FLOPs 382M；
- 换成 **Self-Attention**：吞吐 13,038 img/s，Top-1 **76.1%**，参数 13.6M，FLOPs 416M。

官方消融的替换对象是另一种**全局**混合器（NC-SSD / Self-Attention），而非
纯局部卷积；其论点是 HSM-SSD 以更高的吞吐取得更好的速度—精度折中（即便 NC-SSD
Top-1 高 0.8pp，吞吐却低约 42%）。多阶段融合消融（Table C 行 G/H）：隐状态融合
75.4% 高于用特征图融合 75.3% 和不融合 75.1%。

## 与课程设置的关系
- 课程版把 Stem 从 4 段缩为 2 段 stride-2，并将第一层隐藏通道从官方等比的
  `dim//8` 改为 `dim//4`，32×32 下 M1 参数量约 **5.752M**（官方原版 100 类头
  不改 stem 为 **5.812M**，1000 类为 **6.679M**）。
- 课程 HSM 消融：用等单模块容量（±5% 内）的局部 3×3 深度卷积混合器替换
  HSMSSD 的全局状态混合，观察局部归纳偏置在小图上的替代效果。
- 效率测量协议：预热 `warmup=100` 次、计时 `iters=300` 次、每次前后 CUDA 同步，
  统计中位数与样本标准差（ddof=1），同时报告 batch-1 FP32 延迟与
  batch-128 AMP 吞吐，以及明确精度口径的推理显存和训练显存/时长。
