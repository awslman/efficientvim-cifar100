# 论文结构卡：EfficientViM

- 论文：Lee et al., EfficientViM: Efficient Vision Mamba with Hidden State Mixer based State Space Duality, CVPR 2025.
- 代码：https://github.com/mlvlab/EfficientViM

## 核心结构

1. 卷积 stem（4 段 stride-2，16× 下采样）。
2. 3 个 stage，每 stage 由 EfficientViMBlock 堆叠；block 内顺序：DWConv1 → HSM-SSD → DWConv2 → FFN，均带 LayerScale 残差。
3. HSM-SSD：在 SSD 的隐藏状态上做局部混合（BCdt 投影 + 深度可分离卷积 + hz 投影 + 输出投影），把全局状态与局部特征融合。
4. 多阶段隐藏状态融合：4 个分类头（3 个 stage 输出 + 最终特征），softmax 权重加权求和。

## 与课程的关系

- 课程版保留结构思想，缩减 stage 深度与分辨率（32×32），Stem 改为 4× 下采样。
- HSM 消融：把 HSM-SSD 的全局混合替换为等容量局部卷积。
- 效率测量按论文口径：预热 50–100 次、CUDA 同步、固定 batch 与精度格式。
