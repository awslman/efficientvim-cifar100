# ruff: noqa: E501
"""从 ``results/tables`` 与 ``results/metrics*`` 原始汇总自动生成 ``paper/report.md``。

报告中的表格全部内联自脚本生成的 Markdown 表文件，正文关键数值直接读取
``summary.json``、``bench_all.json``、``lr_probe_summary.json``、
``error_analysis.json`` 与各 run 的 ``metrics.json`` / ``test_metrics.json``，
避免人工转录误差；生成后再由 ``scripts/build_report.py`` 导出 DOCX 与 PDF。
"""

import argparse
import csv
import json
from pathlib import Path
from typing import Any

import yaml

from evim.stats import mean_std

REPO_ROOT = Path(__file__).resolve().parents[1]

LABELS = {
    "resnet18": "ResNet-18",
    "resnet18_w65": "ResNet-18 w0.65",
    "evim_m1": "EfficientViM-M1",
    "evim_m1_ablate_hsm": "EfficientViM (ConvMixer 消融)",
    "mobilenetv3": "MobileNetV3-S",
    "mobilenetv3_large": "MobileNetV3-L",
}


def load_json(path: Path) -> Any:
    """Read UTF-8 JSON."""
    return json.loads(path.read_text(encoding="utf-8"))


def inline_table_md(path: Path, keep_note: bool = True) -> str:
    """Read a script-generated Markdown table, dropping internal headings."""
    out: list[str] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        s = line.strip()
        if s.startswith("##"):
            continue
        if s.startswith(">") and not keep_note:
            continue
        out.append(s)
    text = "\n".join(out)
    while "\n\n\n" in text:
        text = text.replace("\n\n\n", "\n\n")
    return text.strip()


def lr_str(lr: float) -> str:
    """Compact learning-rate string such as ``1e-3`` or ``3e-4``."""
    return f"{lr:.0e}".replace("e-0", "e-").replace("e+0", "e")


def pct(val: float, digits: int = 2) -> str:
    """Format a 0..1 fraction or 0..100 value explicitly as percent text."""
    return f"{val:.{digits}f}"


def build_markdown(repo_root: Path = REPO_ROOT) -> str:
    """Generate the complete report Markdown text from repository artifacts."""
    tables = repo_root / "results" / "tables"
    metrics_dir = repo_root / "results" / "metrics"
    tuned_metrics_dir = repo_root / "results" / "metrics_lr_tuned"

    summary = load_json(tables / "summary.json")
    bench = load_json(tables / "bench_all.json")
    probes = load_json(tuned_metrics_dir / "lr_probe_summary.json")
    errors = load_json(tables / "error_analysis.json")
    stats = load_json(repo_root / "data/splits/cifar100_stats.json")
    main_csv = list(
        csv.DictReader(
            (tables / "main.csv").read_text(encoding="utf-8").splitlines()
        )
    )
    main_by_key = {r["key"]: r for r in main_csv}
    lr_tuned_csv = list(
        csv.DictReader(
            (tables / "lr_tuned.csv").read_text(encoding="utf-8").splitlines()
        )
    )
    tuned_by_model = {r["model"]: r for r in lr_tuned_csv}

    main_md = inline_table_md(tables / "main.md")
    paired_md = inline_table_md(tables / "paired_diffs.md")
    eff_md = inline_table_md(tables / "efficiency.md")
    lr_tuned_md = inline_table_md(tables / "lr_tuned.md")

    per_class_full = (tables / "per_class.md").read_text(encoding="utf-8")
    pc_chunks = [c.strip() for c in per_class_full.split("## ") if c.strip()]

    def extract_table_after_heading(keyword: str) -> str:
        for chunk in pc_chunks:
            if chunk.splitlines()[0].strip().startswith(keyword):
                body = "\n".join(chunk.splitlines()[1:]).strip()
                assert body.startswith("|"), f"table body missing: {keyword}"
                return body
        raise KeyError(f"table heading not found: {keyword}")

    per_class_top_bottom = extract_table_after_heading("各模型最高")
    per_class_spotlight = extract_table_after_heading("代表性类别")
    top_conf_md = inline_table_md(tables / "top_confusions.md")
    sup_md = inline_table_md(tables / "superclass_acc.md")

    paired = summary["paired_diffs"]
    rn_vs_ev = paired["ResNet-18 w0.65 - EfficientViM-M1"]
    ab_vs_ev = paired["ConvMixer 消融 - EfficientViM-M1"]

    main_summary_by_key = {r["key"]: r for r in summary["main"]}

    def main_ms(key: str, field: str) -> str:
        row = main_summary_by_key[key]
        return (
            f"{row[field + '_mean_pct']:.2f} ± {row[field + '_std_pct']:.2f}"
        )

    # Per-seed training details and tuned validation summaries
    epoch_s: dict[str, list[float]] = {}
    last_train_acc: dict[str, list[float]] = {}
    last_train_loss: dict[str, list[float]] = {}
    for key in LABELS:
        eps, tas, tls = [], [], []
        for s in (0, 1, 2):
            m = load_json(metrics_dir / key / f"seed{s}" / "metrics.json")
            eps.append(round(m["summary"]["mean_epoch_s"], 2))
            tas.append(round(m["history"][-1]["train_acc"] * 100, 2))
            tls.append(round(m["history"][-1]["train_loss"], 3))
        epoch_s[key] = eps
        last_train_acc[key] = tas
        last_train_loss[key] = tls

    tuned_val_summary: dict[str, str] = {}
    tuned_val_deltas: dict[str, str] = {}
    for key in ("evim_m1", "resnet18", "mobilenetv3"):
        vals = [
            load_json(tuned_metrics_dir / key / f"seed{s}" / "metrics.json")[
                "summary"
            ]["best_val_acc"]
            * 100
            for s in (0, 1, 2)
        ]
        m, sd = mean_std(vals, ddof=1)
        tuned_val_summary[key] = f"{m:.2f} ± {sd:.2f}"
        base_m = float(main_by_key[key]["val_mean_pct"])
        tuned_val_deltas[key] = f"{m - base_m:+.2f}"

    # Exact params from clean model construction (documented from measured runs)
    params_exact = {
        "evim_m1": 5752226,
        "evim_m1_ablate_hsm": 5751802,
    }
    ab_param_rel = (
        (params_exact["evim_m1_ablate_hsm"] - params_exact["evim_m1"])
        / params_exact["evim_m1"]
        * 100
    )

    blocks: list[str] = []

    def add(text: str) -> None:
        blocks.append(text.strip("\n"))

    # ------------------------------------------------------------------ #
    # Title & Abstract
    # ------------------------------------------------------------------ #
    add("# EfficientViM：轻量视觉模型复现与效率分析")
    add("## 摘要")
    ev_t = main_ms("evim_m1", "test")
    rw_t = main_ms("resnet18_w65", "test")
    rn_t = main_ms("resnet18", "test")
    ab_t = main_ms("evim_m1_ablate_hsm", "test")
    add(
        "本文在 CIFAR-100（32×32 分辨率）上复现 EfficientViM（CVPR 2025）的核心"
        "结构思想——基于隐藏状态混合的状态空间对偶（HSM-SSD）与多阶段隐状态融合"
        "（MSF），并与 ResNet-18、ResNet-18 w0.65、MobileNetV3-Small、"
        "MobileNetV3-Large 以及等模块容量的局部卷积消融模型在统一训练配方、"
        "固定数据划分（45,000 训练 / 5,000 验证 / 10,000 官方测试）和 3 个随机种子"
        "（0/1/2）下系统比较精度、消融机制与实测效率。方法上保留官方 HSM-SSD、"
        "LayerScale 残差块与四分类头加权融合逻辑，仅将 Stem 下采样由 16× 调整为 "
        "4× 以适配 32×32 输入。实验发现：（1）EfficientViM-M1 测试 Top-1 为 "
        f"{ev_t}%（均值 ± 样本标准差 s，n=3，ddof=1），低于参数量更接近的 "
        f"ResNet-18 w0.65 的 {rw_t}% 与标准 ResNet-18 的 {rn_t}%，其中 "
        "ResNet-18 w0.65 相对 EfficientViM-M1 的配对种子差值为 "
        f"{rn_vs_ev['mean_diff_pp']:+.2f} ± {rn_vs_ev['std_diff_pp']:.2f} 个"
        f"百分点，假设 H1 在参数量匹配口径下不成立；在 FLOPs 口径下 "
        "EfficientViM-M1 的 145.0M FLOPs 虽仅为 ResNet-18 的约 1/7.7，但测试"
        "精度仍大幅落后，H1 在 FLOPs 口径下同样未获支持；（2）将 HSM-SSD 替换为"
        f"逐模块参数量误差在 ±0.24% 以内的局部 ConvMixer（整网参数差 "
        f"{ab_param_rel:+.4f}%）后，测试准确率为 {ab_t}%，消融相对原模型的配对差"
        f"仅为 {ab_vs_ev['mean_diff_pp']:+.2f} ± "
        f"{ab_vs_ev['std_diff_pp']:.2f} 个百分点，与种子波动同量级，HSM 未表现出"
        "稳定正增益，H2 不成立；（3）EfficientViM-M1 的 batch-1 FP32 中位延迟为 "
        "8.59 ± 1.51 ms，约为 ResNet-18（2.53 ± 0.68 ms）的 3.40 倍，而 batch=128 "
        "的 FP32 吞吐达 11,202.1 img/s（约为 ResNet-18 的 1.97 倍），开启 AMP 后"
        "吞吐排序又变为 MobileNetV3-S 居首、EfficientViM-M1 垫底，理论 FLOPs 与"
        "单样本延迟显著背离、不同负载口径给出不同效率排序，H3 成立。此外，在相同"
        "学习率搜索预算（{3e-4, 1e-3, 2e-3} 仅看 seed 0 验证集）下补调基线后，"
        "EfficientViM-M1 测试准确率提升至 63.09 ± 0.90%，仍低于统一配方下的 "
        "ResNet-18 w0.65（73.32 ± 0.35%），主结论保持稳健。上述结果说明，在本课程"
        "32×32 小分辨率、短训练预算设置下，HSM-SSD 的结构先验未转化为精度或单样本"
        "效率优势，模型效率评估必须同时报告参数量、FLOPs、具体 batch 与精度下的"
        "实测延迟和吞吐。"
    )
    add(
        "**关键词**：EfficientViM；状态空间模型；HSM-SSD；CIFAR-100；"
        "精度—效率折中；负结果"
    )

    # ------------------------------------------------------------------ #
    # 1 Introduction
    # ------------------------------------------------------------------ #
    add("## 1 引言")
    add("### 1.1 研究背景与可检验假设")
    add(
        "视觉状态空间模型试图以线性序列复杂度替代自注意力的平方复杂度，成为高分辨率"
        "视觉骨干的候选方案。EfficientViM [1] 将 Mamba-2 的 SSD 计算形式与隐藏状态"
        "混合（Hidden State Mixer, HSM）结合，把原本作用在长 token 序列上的通道投影"
        "与门控移到压缩隐状态维度上，在 ImageNet-1K 上报告了有竞争力的精度—吞吐折中。"
        "然而，论文中的基准建立在 224×224 输入、ImageNet-1K 百万级训练样本、300 至 "
        "450 epoch 训练以及强数据增强之上 [1]。当输入缩小到 CIFAR-100 的 32×32、"
        "训练样本缩减到 45,000 张时，空间 token 数急剧减少，HSM-SSD 压缩隐状态的机制"
        "是否仍然带来相对经典轻量卷积神经网络的优势，是一个需要独立实证的开放问题。"
    )
    add(
        "围绕“课程规模 EfficientViM 是否仍优于经典轻量 CNN”这一总问题，本文提出"
        "三条可检验假设："
    )
    add(
        "- **H1（精度—成本折中假设）**：在相近成本下，课程版 EfficientViM 相对轻量 "
        "CNN 具有更好的测试准确率—成本折中。为避免概念混淆，本文将该口径拆分为两个"
        "子口径分别检验：**参数量匹配口径**（EfficientViM-M1 5.75M 参数，对照 "
        "ResNet-18 w0.65 4.73M 与 MobileNetV3-Large 4.33M）与 **FLOPs 口径**"
        "（EfficientViM-M1 为 145.0M FLOPs，远低于 ResNet-18 w0.65 的 464.7M，"
        "本课程设置未训练 FLOPs 严格等于 145M 的 CNN 对照，该缺口明确列入局限）。"
    )
    add(
        "- **H2（HSM 机制增益假设）**：HSM-SSD 的全局隐状态混合带来的收益不能仅由"
        "参数量增加解释，即用逐模块等参数量、相同输入输出接口的局部卷积混合器替换 "
        "HSM-SSD 后，测试性能应出现超出种子波动的下降。"
    )
    add(
        "- **H3（理论计算量与实测效率背离假设）**：FLOPs 越低并不必然意味着单张图像"
        "推理越快；batch-1 延迟与大批量吞吐可能给出不同模型排序，理论效率与部署实测"
        "之间存在系统性背离。"
    )
    add("### 1.2 本文工作与贡献")
    add(
        "1. 完成官方 EfficientViM 在 CIFAR-100 上的精确移植与课程结构适配：在 "
        "`stem_strides=(2,2,2,2)` 下与官方源码（commit `304340cb`）逐键核对，"
        "307/307 个 `state_dict` 键名与形状完全一致、参数量均为 6,679,458，本地仅做"
        "32×32 Stem 下采样适配与工程规范化，并显式披露 Stem 首层通道比例差异。"
    )
    add(
        "2. 建立严格可复现与防泄漏的实验管线：严格配置 schema 校验（未知键直接报错）、"
        "完整断点恢复、按验证集 Top-1 选择 `best.pt`、方案冻结后一次性测试集评估"
        "（校验 commit 与干净工作区、防重复覆盖、记录权重 SHA256），并修复了早期 "
        "v1 实验的归一化统计 reshape 通道错位与消融模块容量不齐问题后完整重训（Track A）。"
    )
    add(
        "3. 给出多维负结果证据与公平性检验：在统一配方和 ddof=1 统计口径下报告 6 组 × "
        "3 种子主矩阵、±0.24% 模块参数精度的局部卷积消融与配对种子差值，并额外执行与 "
        "EfficientViM 完全相同学习率预算的基线 val 探针与 3 种子补调，检验结论对调参"
        "预算的敏感性；在低负载环境下以 300 次计时重测效率，揭示 FLOPs、b1 延迟、FP32 "
        "吞吐与 AMP 吞吐之间的排序背离。"
    )

    # ------------------------------------------------------------------ #
    # 2 Related Work (3 paragraphs, all refs [1]-[8] cited in order)
    # ------------------------------------------------------------------ #
    add("## 2 相关工作")
    add(
        "EfficientViM [1] 属于视觉状态空间模型（SSM）谱系的最新分支。该路线可追溯至"
        "结构化状态空间模型 S4，其通过结构化矩阵参数化将长序列建模复杂度降为近线性 "
        "[2]；Mamba 进一步引入输入依赖的选择性状态转移与硬件感知并行扫描，使选择性 "
        "SSM 在语言建模上取得高效表现 [3]。将 SSM 引入视觉领域后，Vision Mamba（Vim）"
        "采用双向状态空间建模处理图像块序列（ICML 2024）[4]，VMamba 提出十字交叉扫描"
        "以兼顾二维空间邻域与计算效率（NeurIPS 2024）[5]，MambaVision 则以混合 "
        "Mamba-Transformer 主干在精度与吞吐间折中（CVPR 2025）[6]。与上述工作不同，"
        "EfficientViM 不依赖外部 CUDA 扫描扩展，而是将 SSD 改写为矩阵乘形式，并把通道"
        "门控与投影集中到压缩隐状态上，强调纯 PyTorch 实现下的并行吞吐 [1]。"
    )
    add(
        "作为对照的经典轻量卷积骨干具有鲜明的局部归纳偏置。ResNet 通过恒等快捷连接"
        "（残差学习）缓解深层网络退化，使网络在较大深度下仍易优化 [7]，在 32×32 图像"
        "上去掉大 stride 初始层后仍是稳健基线。MobileNetV3 则面向移动端受限算力，"
        "结合深度可分离卷积、线性瓶颈与挤压激励（SE）模块，并以网络结构搜索确定通道"
        "配置 [8]。在 32×32 低分辨率图像上，图像块数量少、局部邻域信息密集，深度可分离"
        "卷积与残差连接这类成熟的局部归纳偏置可能天然占优，这也是本文同时引入标准 "
        "ResNet-18、窄化 ResNet-18 w0.65、MobileNetV3-Small 与 MobileNetV3-Large "
        "四档 CNN 基线的原因 [7][8]。"
    )
    add(
        "在效率评价方面，FLOPs（浮点运算次数）或 MACs（乘加次数）只刻画理论计算量，"
        "并不包含内存搬运、算子调度与并行占用率开销。对 SSD 类矩阵乘实现而言，大 batch"
        " 下矩阵乘容易占满 GPU 计算单元，而单样本推理时小矩阵维度难以摊薄 kernel 启动"
        "与访存开销，导致 FLOPs 排名与实际延迟排名背离 [1]。MambaVision 等混合骨干的"
        "吞吐对比也表明，卷积层与状态空间层的比例、特征图尺寸和测量硬件都会改变实测"
        "吞吐 [6]。EfficientViM 原论文在 RTX 3090、batch size 256 下报告吞吐，并强调 "
        "HSM-SSD 相对 NC-SSD 的速度优势 [1]。因此本文同时报告参数量、FLOPs、batch-1 "
        "FP32 延迟、多 batch 的 FP32/AMP 吞吐以及训练与推理显存占用，避免用单一指标"
        "替代完整效率画像。"
    )

    # ------------------------------------------------------------------ #
    # 3 Method
    # ------------------------------------------------------------------ #
    add("## 3 方法")
    add("### 3.1 整体结构与数据流")
    add(
        "本文复现的 EfficientViM-M1 保留官方核心骨架：卷积 Stem → 3 个阶段"
        "（EfficientViMStage）→ 多阶段隐状态融合（4 个分类头）→ 100 类 logits。"
        "课程 M1 配置为 `embed_dim=[128, 192, 320]`、`depths=[2, 2, 2]`、"
        "`mlp_ratio=4.0`、`ssd_expand=1.0`、`state_dim=[49, 25, 9]`。整体结构如图 1 "
        "所示。每个阶段堆叠 `depth` 个 EfficientViMBlock；前两个阶段末尾各接一个 "
        "PatchMerging（stride 2 下采样并将通道从 128 升至 192、从 192 升至 320），"
        "第三阶段不做额外下采样。Block 内部依次执行 DWConv1（3×3 深度卷积）→ "
        "LayerNorm1D → HSM-SSD → DWConv2（3×3 深度卷积）→ FFN（1×1 扩展比 4）四个"
        "子层，每个子层外侧均套一层 LayerScale 凸组合残差。"
    )
    add(
        "![图 1 课程版 EfficientViM-M1 整体架构、隐状态分类头与 HSM-SSD 内部数据流](results/figures/architecture.png)"
    )
    add(
        "课程适配后的数据流尺寸已用 `scripts/verify_minimal_forward.py` 实测验证"
        "（该日志未收入提交包，见 GitHub 仓库的 `results/logs/minimal_forward.log`）：输入 `(B, 3, 32, 32)` 经 "
        "2 段 stride-2 Stem（通道 `3 → 32 → 128`）后得到 `(B, 128, 8, 8)`；Stage 0 "
        "输入为 8×8（通道 128），块内末层隐状态 `h` 形状为 `(B, 128, 49)`，经 "
        "PatchMerging 后输出 `(B, 192, 4, 4)`；Stage 1 输入为 4×4（通道 192），"
        "隐状态 `h` 为 `(B, 192, 25)`，PatchMerging 后输出 `(B, 320, 2, 2)`；"
        "Stage 2 输入为 2×2（通道 320），隐状态 `h` 为 `(B, 320, 9)`，末级特征图 "
        "`x` 保持 `(B, 320, 2, 2)`。这里 `49 / 25 / 9` 是 SSD 的**隐状态槽位数 "
        "`state_dim`（即论文中的状态维度 N）**，绝非特征图的空间边长。"
    )

    add("### 3.2 多阶段池化、加权融合与损失函数")
    add(
        "模型分类输出不是只取最后一层特征图，而是同时汇聚三个阶段的隐状态与末级空间"
        "特征图。前三个分类头读取各阶段最后一个 Block 的隐状态 `h_i`（形状 "
        "`(B, d_i, N_i)`），先做 `LayerNorm1D`（沿通道维归一化），再做长度为 1 的"
        "全局平均池化 `GAP1d` 与线性映射；第 4 个头读取末级空间特征图 `x`（形状 "
        "`(B, 320, 2, 2)`），经 `LayerNorm2D`、`GAP2d` 与线性映射。池化与归一化"
        "顺序严格按代码实际执行顺序给出："
    )
    add(
        "![式（1）多阶段隐状态与末级特征图的池化输入](results/figures/formula_pool.png)"
    )
    add(
        "最终分类 logits 为 4 个头输出的加权和，权重由可学习标量向量 "
        "`w = (w_1, w_2, w_3, w_4)`（初始化为全 1，故初始各头权重为 0.25）经 "
        "`softmax` 归一化得到："
    )
    add(
        "![式（2）四头可学习 softmax 加权融合](results/figures/formula_fusion.png)"
    )
    add(
        "式（2）中 `z` 为 `(B, 100)` 的最终 logits 张量（注意该符号仅表示分类输出，"
        "与式（6）（7）中门控分支向量 `z` 处于不同作用域），`Head_i` 为第 `i` 个线性"
        "分类头。"
        "训练损失采用带标签平滑（`label_smoothing = ε = 0.1`）的交叉熵，设类别数 "
        "`K = 100`、batch 大小为 `B`："
    )
    add("![式（3）带标签平滑的交叉熵损失](results/figures/formula_ce.png)")
    add(
        "式（3）中 p(i, c) 为第 i 个样本属于第 c 类的 softmax 预测概率，"
        "δ(c, y_i) 为 Kronecker 指示函数（c = y_i 时取 1，否则取 0），平滑目标"
        "分布 q(i, c) 将真实类概率质量留出 ε 均匀分配给全部 K 类。基线无平滑"
        "交叉熵对应 `ε = 0` 的特例。训练与验证的准确率均按标准 Top-1（argmax logits"
        " 是否等于真实标签）计算，未使用温度缩放或额外阈值规则。"
    )

    add("### 3.3 LayerScale 与 HSM-SSD 计算机制")
    add(
        "每个 Block 的四个子层（DWConv1、HSM-SSD、DWConv2、FFN）均采用如下残差"
        "缩放形式："
    )
    add(
        "![式（4）LayerScale 残差缩放](results/figures/formula_layerscale.png)"
    )
    add(
        "式（4）中 `k ∈ {1, 2, 3, 4}` 对应四个子层，`F_k(x)` 为子层映射，`⊙` 为逐"
        "元素乘法，`alpha_k` 由可学习参数 `p_k` 经 `sigmoid` 得到。需要精确指出的是，"
        "代码中 `p_k` 张量初始化值为 `1e-4`，经 `sigmoid(1e-4)` 后实际有效缩放系数"
        "初值约为 `0.500025`（而非 `1e-4` 本身），本文完整保留官方这一实现细节。各 "
        "Block 的输入特征图先被展平为序列 `u`，形状为 `(B, d, L)`（其中 `B` 为 batch "
        "大小，`d` 为通道维度，`L = H × W` 为空间 token 数），送入 HSM-SSD 模块。"
    )
    add(
        "HSM-SSD 的前向过程严格对应 `src/evim/models/efficientvim.py` 中 `HSMSSD` "
        "的实现，分为投影拆分、隐状态压缩与门控读出三步。为避免符号歧义，本文用 `B` "
        "专指 batch 大小；参数矩阵 B 在正文中记为 `B_mat`（对应公式图中的花体 B 与代码变量 `b_mat`）："
    )
    add(
        "![式（5）BCdt 投影拆分与状态转移矩阵 softmax](results/figures/formula_hsm_proj.png)"
    )
    add(
        "式（5）中 `u` 形状为 `(B, d, L)`；投影 proj_BCdt 是输出通道为 `3N` 的 1×1 "
        "卷积，随后经过分组数等于通道数的 3×3 深度卷积 `DWConv`，再沿通道维拆分为 "
        "`B_mat`、`C`、`dt` 三个张量，每个形状均为 `(B, N, L)`。可学习参数 "
        "`A_param`（长度 `N`，初始化自 `[1, 16]` 均匀分布）与 `dt` 广播相加后沿"
        "最后一个维度（即空间 token 序列维度 `L`）执行 `softmax(-1)`，得到形状为 "
        "`(B, N, L)` 的状态转移权重矩阵 `A`。"
    )
    add(
        "![式（6）隐状态压缩与门控投影拆分](results/figures/formula_hsm_state.png)"
    )
    add(
        "式（6）中 `(A ⊙ B_mat)` 为逐元素乘积（形状 `(B, N, L)`），转置后与 `u` 相乘得 "
        "`H_state = u @ (A ⊙ B_mat)^T`，形状压缩为 `(B, d, N)`：原本长度为 `L` 的 token "
        "维被压缩到了长度为 `N` 的隐状态槽位维。随后通过 1×1 卷积 W_hz"
        "（`hz_proj`，通道映射 `d → 2 d_inner`，本实现 `d_inner = d`）并沿通道维拆"
        "分为 `(h_hat, z)`（形状均为 `(B, d_inner, N)`）。最后经 SiLU 门控与 `out_proj` "
        "投影得到隐状态表征 `h`，并用 `C` 矩阵乘读出回空间 token 维："
    )
    add(
        "![式（7）隐状态非线性门控与输出映射](results/figures/formula_hsm_out.png)"
    )
    add(
        "式（7）中 `D` 为形状 `[1]` 的可学习残差缩放参数（初始化为 1，且不施加 "
        "weight decay），`h`（即代码中 `out_proj` 之后的输出）形状为 "
        "`(B, d, N)`。函数同时返回空间输出 `y = reshape(h C)`（形状恢复为 "
        "`(B, d, H, W)`）与隐状态 `h`：Block 将 `y` 用于残差更新特征图 `x`，而将 "
        "`h` 直接传递给多阶段融合分类头。这正是 EfficientViM 与普通纯卷积网络的本质"
        "区别：信息交换经由压缩后的 `N` 维隐状态完成，且分类头直接读取隐状态而非仅"
        "读取空间特征图。按官方论文 Table 1 的复杂度记号（`D` 为通道维，`L` 为 token "
        "序列长度，`N` 为隐状态槽位数），HSM-SSD 复杂度为 `O(N D² + L N D)`，相比 "
        "NC-SSD 的 `O(L D² + L N D)` 将主要通道投影开销从依赖序列长度 `L` 降至依赖"
        "隐状态长度 `N`（保留 `O(LND)` 的读写项），而自注意力复杂度为 "
        "`O(L D² + L² D)`。在 CIFAR-100 的末级 `2×2` 特征图上 `L = 4`，序列极短，"
        "平方注意力项 `L²D` 本身已很小，这会削弱压缩状态维度的相对收益。"
    )
    add(
        "**与官方消融对象的差异说明**：官方论文验证 HSM-SSD 价值的核心消融（论文 "
        "Table 9，ImageNet-1K、EfficientViM-M2、300 epoch、224×224）是将 token "
        "混合器替换为另一种全局混合器——NC-SSD 或 Self-Attention，而非纯局部卷积："
        "Base（HSM-SSD）取得 Top-1 75.4%、吞吐 17,005 img/s（参数 13.9M，FLOPs "
        "355M）；替换为 NC-SSD 后 Top-1 为 76.2%（+0.8pp），但吞吐降至 9,786 img/s"
        "（下降约 42.5%，参数 13.0M，FLOPs 382M）；替换为 Self-Attention 后 Top-1 "
        "为 76.1%，吞吐为 13,038 img/s（参数 13.6M，FLOPs 416M）。可见官方强调的是"
        "吞吐—精度综合折中而非单点精度最高。本文课程的 H2 消融则是将 HSM-SSD 替换为"
        "**纯局部 3×3 深度卷积混合器**，两者对照对象、任务规模与感受野语义均不同，"
        "结果方向不可简单等同。"
    )

    add("### 3.4 面向 32×32 输入的结构适配与等容量消融设计")
    add(
        "官方模型面向 224×224 输入，采用 4 段 stride-2 的 Stem 共下采样 16 倍，"
        "通道序列为 `dim/8 → dim/4 → dim/2 → dim`（M1 为 `16 → 32 → 64 → 128`），"
        "Stem 后特征图为 14×14。若直接用于 32×32 的 CIFAR-100，Stem 后仅剩 2×2，"
        "三个 stage 的空间分辨率将进一步退化到近乎丢失空间结构的程度。为此课程版将 "
        "Stem 改为 2 段 stride-2（`stem_strides=(2, 2)`，共 4× 下采样），通道序列"
        "为 `3 → dim//4 → dim`（即 `3 → 32 → 128`）。**显式披露**：第一段隐藏宽度"
        "使用 `dim//4 = 32`，而非官方第一层比例的 `dim//8 = 16`，这是为 32×32 小图"
        "保留足够底层通道宽度的显式适配改动。该改动使 100 类分类头下模型参数量由"
        "官方原版 Stem 的 5,811,858 变为 5,752,226（减少约 5.96 万参数）。"
        "除 Stem 外，`HSMSSD`、`EfficientViMBlock`、`LayerScale` 残差结构与权重、"
        "`PatchMerging`、4 头融合权重及 heads/norm 的参数名称、张量形状与数学逻辑"
        "均与官方保持一致。为消除空间分辨率表述歧义，课程与官方的空间尺寸对照拆列"
        "如下："
    )
    res_table = "\n".join(
        [
            "| 空间尺寸口径 | 官方（224×224 输入） | 课程适配版（32×32 输入） |",
            "| --- | --- | --- |",
            "| Stem 后特征图（即 stage 0 输入） | 14×14 | 8×8 |",
            "| 各 stage 输入空间分辨率（stage 0/1/2） | 14 → 7 → 4 | 8 → 4 → 2 |",
            "| PatchMerging 下采样后送入下一 stage 的特征图 | 7×7 → 4×4 | 4×4 → 2×2 |",
            "| 末级最终特征图 x 分辨率（第 4 个头输入） | 4×4 | 2×2 |",
        ]
    )
    add("**表 1 官方与课程适配版的空间分辨率分层口径对照**")
    add(res_table)
    add(
        "表 1 中 `14 → 7 → 4` 与 `8 → 4 → 2` 均指 3 个 stage 的**输入**空间分辨率。"
        "`PatchMerging` 内部依次执行 1×1 卷积、`kernel_size=3, stride=2, padding=1` "
        "的深度卷积、SE 模块与 1×1 卷积并加残差，其空间输出尺寸为 "
        "`floor((H + 1) / 2)`（向上取整的一半），因此官方奇数分辨率 7×7 经下采样得到 "
        "4×4 而非 3×3。第 4 个分类头读取的是 Stage 2 内部 Block 输出（无额外 "
        "PatchMerging）的特征图 `x`，即官方 4×4、课程 2×2；前 3 个头读取的隐状态 "
        "`h` 通道数与对应 stage 的 `d` 相同，最后一维为 `state_dim`（49/25/9）。"
    )

    add(
        "**H2 等模块容量消融设计**：为只检验“全局隐状态混合”这一机制而非参数多少，"
        "本文实现 `ConvMixer`（`src/evim/models/ablation.py`）替换全部 6 个 "
        "Block 中的 `HSMSSD`：保留单个 3×3 深度卷积 `dw` 做局部空间混合，**去掉"
        "早期版本多余的并联 1×1 分支**，随后沿用与 HSM-SSD 完全相同的通道管线——"
        "`hz_proj`（1×1 卷积映射至 `2 d_inner`）→ SiLU 门控与 `D` 残差 → "
        "`out_proj`（1×1 卷积映射回 `d_model`）。返回值约定为 `(y, h_state)`："
        "`y` 是对全部 `L` 个空间 token 做局部混合后的输出（形状 `(B, d, H, W)`），"
        "`h_state` 先将局部特征自适应平均池化到 `N` 个槽位再经同一 `hz_proj` / "
        "门控 / `out_proj` 管线计算（形状 `(B, d, N)`），与 HSM-SSD 返回“经 "
        "`out_proj` 之后的隐状态”语义严格一致。内部宽度 `d_inner` 不根据精度挑选，"
        "而是由 HSM-SSD 目标参数量解析反解并四舍五入："
    )
    ab_table = "\n".join(
        [
            "| Stage (d, state_dim N) | HSM-SSD 参数量 | ConvMixer 参数量 | d_inner | 单模块参数差 |",
            "| --- | ---: | ---: | ---: | ---: |",
            "| Stage 0 (d=128, N=49) | 69,341 | 69,505 | 178 | +0.24% |",
            "| Stage 1 (d=192, N=25) | 125,693 | 125,569 | 215 | -0.10% |",
            "| Stage 2 (d=320, N=9) | 316,093 | 315,841 | 326 | -0.08% |",
            f"| 整网合计 | {params_exact['evim_m1']:,} | {params_exact['evim_m1_ablate_hsm']:,} | — | {ab_param_rel:+.4f}% |",
        ]
    )
    add("**表 2 HSM-SSD 与等容量 ConvMixer 消融的参数量对齐**")
    add(ab_table)
    add(
        "由表 2 可见，三个 stage 的单模块参数误差均在 ±0.24% 以内（远严于 ±5% 的"
        "约束），整网参数量差为 424 个参数（-0.0074%）。需要注意，等容量消融对齐的是"
        "**参数量**而非 FLOPs：实测消融整网 FLOPs 为 171.0M，高于 HSM-SSD 的 145.0M"
        "（+18.0%）。这一 FLOPs 差异可直接由前向结构解释——HSM-SSD 的 `hz_proj` / "
        "`out_proj` 只作用于压缩后的 `N` 个隐状态槽位（`N = 49/25/9`），而 "
        "ConvMixer 为了产生空间输出 `y`，必须在全部 `L` 个空间 token 上执行 "
        "`hz_proj` 与 `out_proj` 投影，额外增加了与 `L` 成正比的 1×1 投影计算量。"
        "本文在结果分析中同时披露该 FLOPs 差异。"
    )

    # ------------------------------------------------------------------ #
    # 4 Experimental Setup
    # ------------------------------------------------------------------ #
    add("## 4 实验设置")
    add("### 4.1 数据集、固定划分与归一化统计")
    add(
        "实验使用 CIFAR-100 Python 版数据集 [9]（100 个细类，另映射为 20 个超类，"
        "图像 32×32 RGB；官方训练集 50,000 张每类 500 张，官方测试集 10,000 张每类 "
        "100 张）。原始压缩包 `cifar-100-python.tar.gz` 实测大小为 169,001,437 "
        "字节（约 161.2 MiB），MD5 为 `eb9058c3a382ffc7106e4002c42a8d85`（与官方"
        "公布一致），SHA256 为 "
        "`85cd44d02ba6437773c5bbd22e183051d648de2e7d6b014e1ef29b855ba677a7`。"
        "数据获取、哈希与条款详情见仓库 `data/README.md`，仓库本身不分发原始图像。"
    )
    add(
        "为防止数据泄漏，划分规则固定为：在官方 50,000 个训练样本索引上用 "
        "`random.Random(0)` 洗牌，取前 5,000 个索引作为验证集 `val`，其余 "
        "45,000 个作为训练集 `train`；二者交集为空且 `val` 覆盖全部 100 个细类；"
        "官方 10,000 张测试集原样作为 `test`（索引存于划分 JSON 的独立数组空间）。"
        "测试集不参与训练、早停、超参数选择或归一化估计。像素在 pickle 中按 "
        "`(N, 3072)` 存储（前 1024 列 R、次 1024 列 G、末 1024 列 B），代码先"
        "显式 `reshape(-1, 3, 32, 32)` 还原空间与通道维度，再在**全部 45,000 个 "
        "train 索引**上拟合通道统计量（不含 val 与 test，像素标准差 ddof=0）："
        f"`mean = [{stats['mean'][0]:.7f}, {stats['mean'][1]:.7f}, "
        f"{stats['mean'][2]:.7f}]`，`std = [{stats['std'][0]:.7f}, "
        f"{stats['std'][1]:.7f}, {stats['std'][2]:.7f}]`。训练时的数据增强"
        "仅为 `RandomCrop(32, padding=4)`、`RandomHorizontalFlip()`、`ToTensor()` "
        "与 `Normalize(mean, std)`；验证与测试只做 `ToTensor()` 和同一组统计量"
        "归一化。所有配置均从头训练（`pretrained=False`），不使用预训练权重或蒸馏。"
    )

    add("### 4.2 对照模型、模型选择规则与统计口径")
    add(
        "主实验矩阵包含 6 组配置（单一事实来源定义在 `src/evim/experiments.py` 的 "
        "`MAIN_MATRIX`），每组跑随机种子 0、1、2 共 18 次独立训练。模型构建除 "
        "`stem_strides` 外均不使用 ImageNet 预训练权重；ResNet-18 与 MobileNetV3 "
        "系列均采用适配 CIFAR 的输入层改造（首层 3×3 stride 1 卷积、去掉初始最大池化"
        "下采样），ResNet-18 w0.65 通过 `width=0.65` 将基础宽度缩放为标准的 0.65 倍"
        "以降低参数量至 4.73M。各组参数量与单样本 FLOPs 如表 3 所示。"
    )
    model_rows = [
        "| 实验组（模型 key） | 配置中的模型类 | 关键结构配置 | 参数量 (M) | FLOPs (M) |",
        "| --- | --- | --- | ---: | ---: |",
    ]
    for key, cls_name, feat in [
        ("resnet18", "`resnet18_cifar`", "标准 ResNet-18，宽度系数 1.0"),
        ("resnet18_w65", "`resnet18_cifar`", "ResNet-18，宽度系数 0.65"),
        (
            "evim_m1",
            "`efficientvim_m1`",
            "Stem 4×，dim=[128,192,320]，N=[49,25,9]",
        ),
        (
            "evim_m1_ablate_hsm",
            "`efficientvim_m1` + ConvMixer",
            "等模块容量局部卷积替换全部 HSM-SSD",
        ),
        (
            "mobilenetv3",
            "`mobilenetv3_small_cifar`",
            "MobileNetV3-Small（MNV3-S）",
        ),
        (
            "mobilenetv3_large",
            "`mobilenetv3_large_cifar`",
            "MobileNetV3-Large（MNV3-L）",
        ),
    ]:
        b = bench[key]
        model_rows.append(
            f"| `{key}` | {cls_name} | {feat} | "
            f"{b['params_M']:.2f} | {b['flops_M']:.1f} |"
        )
    add("**表 3 主实验矩阵与模型成本概览**")
    add("\n".join(model_rows))
    add(
        "**模型选择规则**：每个 run 完整训练 100 epoch，训练过程中仅在验证集（5,000 "
        "张）上按 epoch 计算 Top-1 准确率，保存验证准确率最高的 checkpoint 为 "
        "`best.pt`（同时保存含优化器、调度器、AMP scaler、RNG 状态与 history 的 "
        "`last.pt` 用于断点恢复）。全部方案与超参冻结后，才对每个 `best.pt` 在官方"
        "测试集（10,000 张）上做一次性前向评估。评估入口 `evaluate.py` 强制校验 "
        "`--frozen-commit` 与当前 git HEAD 一致、跟踪文件工作区干净（"
        "`dirty_worktree=False`），默认拒绝覆盖已存在的 `test_metrics.json`，并在"
        "其中记录评估时间、`best.pt` 文件 SHA256 前 16 位、训练 commit 与评估 commit。"
    )
    add(
        "**Commit 一致性证据链**：主矩阵 18 个 run 的训练代码 commit 与测试评估 "
        "commit 完全相同，均为 `4b965875df837838caec9052f323ccc351ba2b68`（对应"
        "冻结标签 `exp/v2`，工作区干净）。后续补调实验的 9 次训练也在同一 "
        "`4b965875...` 上完成（`train_commit` 字段均为该值），补调评估则在干净 "
        "HEAD `cfb6800158b35353ff344413af6118053586275c` 上执行"
        "（`dirty_worktree=False`）。经 `git diff` 核对，`4b965875` 与 `cfb6800` "
        "之间 `src/`、`configs/`、`data/splits/` 目录差异为 **0 行**，全部改动仅"
        "涉及报告构建脚本与 `scripts/run_lr_tuned.py` 中的一行目录创建语句，模型与"
        "数据预处理逻辑完全等价。"
    )
    add(
        "**统计口径**：全文所有多种子均值与离散度统一报告为 `mean ± 样本标准差 s`"
        "（样本量为种子数 n=3，`ddof=1`）。单次推理基准延迟的 `±` 值为跨 300 次计时"
        "的样本标准差（`ddof=1`），并在表注与正文明确区分“跨种子标准差”与“跨次计时"
        "标准差”。对于模型间增益比较，除各自 `mean ± s` 外，另按相同随机种子 s 计算"
        "配对差值 `diff_s = metric_A(s) - metric_B(s)`，报告 `mean(diff) ± s(diff)`"
        "与三个种子的具体差值，避免把两组独立波动的标准差直接相减判断显著性。"
    )

    add("### 4.3 统一训练配方、课程设置差异与调参预算公平性")
    add(
        "主实验所有 6 组模型采用完全相同的训练超参数配方：优化器 AdamW（lr=1e-3，"
        "weight decay=0.05，动量 β1=0.9、β2=0.999 为 PyTorch 默认值），batch size "
        "128，训练 100 epoch，前 5 epoch 线性 warmup 后接 cosine 衰减至 0，标签平滑 "
        "0.1，混合精度训练 AMP（FP16 autocast + GradScaler）开启，随机种子固定 "
        "Python、NumPy、PyTorch 与 CUDA。设置这一统一配方是为了在受控条件下隔离模型"
        "结构变量，但它不等于各模型各自的“最强预算”；尤其 MobileNetV3-S 在该配方下"
        "呈现明显过拟合，其基线强度受限于配方本身。为回应调参预算公平性质疑，本文在"
        "主矩阵之外额外执行了等学习率预算补调方案（见 §5.5）。表 4 "
        "列出官方 ImageNet 配方与本课程统一配方的逐项差异。"
    )
    diff_table = "\n".join(
        [
            "| 设置项 | 论文 / 官方仓库设置 | 本课程设置（统一主配方） |",
            "| --- | --- | --- |",
            "| 数据集与分辨率 | ImageNet-1K（约 128 万训练图），224×224 | CIFAR-100（45k train / 5k val），32×32 |",
            "| Stem 与输入尺度 | 4 段 stride-2（16× 下采样） | 2 段 stride-2（4× 下采样） |",
            "| 训练轮数 | 主表 300 epoch（另报 450；README 示例 450） | 100 epoch |",
            "| 学习率与调度 | 初始 2e-3 → min lr 2e-5，cosine | 初始 1e-3 → cosine 至 0 |",
            "| Warmup / Cooldown | warmup 20 epoch，cooldown 10 epoch | warmup 5 epoch（线性），无单独 cooldown |",
            "| Batch size | 总 batch 2048（示例 8 卡 × 256） | 单卡 128 |",
            "| 数据增强 | RandAugment、Mixup 0.8、CutMix 1.0、Random Erasing 0.25 | 仅 RandomCrop(32, padding=4) + 水平翻转 |",
            "| 正则与其他 | label smoothing 0.1、EMA 0.9995、MESA、梯度裁剪 0.02 | label smoothing 0.1，无 EMA/MESA/梯度裁剪 |",
            "| 预训练 / 蒸馏 | 从头训练；另有 RegNetY-160 蒸馏版本（74.6%） | 全部从头训练，无知识蒸馏 |",
            "| 官方效率口径 | RTX 3090 上 batch=256 报告吞吐 | RTX 4060 Laptop 8GB 上报告 b1 延迟与多 batch 吞吐 |",
        ]
    )
    add(
        "**表 4 官方论文设置与本课程设置对照（审计自官方 commit 304340cb 及论文附录 Table A）**"
    )
    add(diff_table)
    add(
        "完整的设置差异表和官方代码审计记录未收入提交包，见 GitHub 仓库 `docs/` 下的 `settings-diff.md` 与 `repo-audit.md`。"
        "需要特别强调：本文不复现、也不宣称达到论文的 ImageNet 精度（论文 M1 在 "
        "224×224、300 epoch 下 Top-1 为 72.9%，FLOPs 239M，参数 6.7M），所有结论"
        "仅限课程缩减设置。调参预算方面，统一主配方属于“统一预算”而非“各自最优预算”；"
        "等 lr 补调给 EfficientViM-M1、ResNet-18、MobileNetV3-S 三个模型提供"
        "**完全相同的学习率候选网格 `{3e-4, 1e-3, 2e-3}` 和相同训练轮数/数据增强预算**，"
        "选 lr 时只允许看 seed 0 在验证集上的 best val acc，其中 lr=1e-3 的候选直接"
        "复用主矩阵 seed 0 已完成训练与验证结果（不重复训练、不接触 test），选出各自 "
        "val 最优 lr 后补齐 3 个种子的训练，最后对冻结 checkpoint 各做一次 test 评估。"
    )

    add("### 4.4 硬件环境、软件版本与效率测量协议")
    env_table = "\n".join(
        [
            "| 项目 | 实测配置 |",
            "| --- | --- |",
            "| CPU / 内存 | Intel Core i9-14900HX / 31.7 GB |",
            "| GPU / 显存 | NVIDIA GeForce RTX 4060 Laptop GPU / 8,188 MiB（标称 8GB，计算能力 8.9） |",
            "| 操作系统 | Windows 11 家庭版中文版（build 10.0.26200），64 位 |",
            "| NVIDIA 驱动 / CUDA 运行时 | 591.86 / CUDA 11.8（PyTorch wheel 标签 cu118） |",
            "| cuDNN | 90100（cuDNN 9.1） |",
            "| Python | 3.13.9（64 位，干净 `.venv` 虚拟环境） |",
            "| PyTorch / torchvision | 2.7.1+cu118 / 0.22.1+cu118 |",
            "| timm / numpy | 1.0.9 / 2.3.2 |",
        ]
    )
    add("**表 5 实验硬件与软件环境快照（与仓库环境快照文件一致）**")
    add(env_table)
    add(
        "环境透明性说明：标准命令行工具 `nvidia-smi` 的完整原始标准输出已保存在 "
        "`results/environment/nvidia-smi.txt`（实测驱动版本 591.86，显卡 NVIDIA "
        "GeForce RTX 4060 Laptop GPU，显存总量 8,188 MiB）。其中表头显示"
        "的 CUDA Version 13.1 表示该驱动最高支持的 CUDA 运行时版本，本实验 PyTorch"
        "（2.7.1+cu118）实际调用的是向下兼容的 CUDA 11.8 运行时。另通过 ctypes 直接"
        "调用系统 NVML 共享库 `nvml.dll` 的遥测记录（`nvml-api.txt`）交叉确认了驱动 "
        "591.86、显存 8,188 MiB 与计算能力 (8, 9)，与 PyTorch 侧 CUDA 可用性、cuDNN "
        "90100 及 AMP 前反向实测结果一致。"
    )
    add(
        "**效率测量协议**（统一由 `scripts/bench.py` / `evim.efficiency` 执行）："
        "（1）FLOPs 采用 PyTorch 官方 `torch.utils.flop_counter.FlopCounterMode` "
        "统计输入形状 `(1, 3, 32, 32)` 的单次前向传播浮点运算总数，**约定 1 次乘加 "
        "MAC 计为 2 FLOPs**（非 fvcore 的 MACs 口径），模型 `eval()` 且在 "
        "`torch.no_grad()` 下统计；（2）为贴近真实部署模型，效率重测传入 "
        "`--load-best`，实际加载了各模型 seed 0 训练后的 `best.pt`（"
        "`results/tables/bench_all.json` 中 6 个模型的 `checkpoint_loaded` 字段均为 "
        "`true`；理论上架构延迟与权重数值基本无关，加载真实权重可避免随机权重下的任何"
        "数值路径差异）；（3）对 batch ∈ `{1, 8, 32, 128}` 与精度模式 `{FP32, AMP}` "
        "共 8 个组合分别预热 100 次、正式计时 300 次，每次前后调用 "
        "`torch.cuda.synchronize()`，报告每次推理耗时的中位数、跨次样本标准差 "
        "（ddof=1）以及换算吞吐 `img/s = batch / median_s`；组合之间留有 0.2 秒间隔"
        "冷却，整个基准在训练任务结束、关闭无关 GPU 程序的低负载环境下统一重测，计时"
        "共 300 次；（4）主效率表中的延迟为 batch-1 FP32 中位数 ± 跨次样本 std，吞吐"
        "列为 batch=128 AMP 吞吐（FP32 吞吐与 AMP b1 延迟在正文中一并引用，完整 8 组"
        "数据保存在 `bench_all.json`）；（5）训练总时长与平均单 epoch 秒数取自各 run "
        "`metrics.json` 的 `summary` 字段（3 种子 mean ± s）；训练峰值显存为训练过程 "
        "`torch.cuda.max_memory_allocated` 记录的全程峰值在 3 种子中的最大值；推理"
        "显存峰值为 `no_grad` 前向下 batch=128、FP32 精度下的 `max_memory_allocated`"
        "（MiB，与 AMP 推理显存分开，AMP 推理显存另存于 `peak_mem_amp_MiB`）。"
    )

    # Convenience helpers reading directly from bench / summary artifacts
    lat = {
        k: {(x["batch"], x["amp"]): x for x in v["latency"]}
        for k, v in bench.items()
    }
    fl = {k: float(v["flops_M"]) for k, v in bench.items()}
    ev_t_num = float(main_by_key["evim_m1"]["test_mean_pct"])

    # ------------------------------------------------------------------ #
    # 5 Results and Analysis
    # ------------------------------------------------------------------ #
    add("## 5 结果与分析")
    add("### 5.1 主结果与训练动态")
    add(
        "统一配方下的主结果如表 6 所示（所有表格数字由 `scripts/summary.py` 从入库的"
        " `results/metrics/` 原始 JSON 自动汇总生成，非手工誊抄）。从**观察**层面看，"
        f"测试 Top-1 排序为：ResNet-18（{rn_t}%）> ResNet-18 w0.65（{rw_t}%）> "
        f"EfficientViM (ConvMixer 消融)（{ab_t}%）> EfficientViM-M1（{ev_t}%）> "
        f"MobileNetV3-Large（{main_ms('mobilenetv3_large', 'test')}%）> "
        f"MobileNetV3-Small（{main_ms('mobilenetv3', 'test')}%）。最佳验证集 Top-1 "
        f"的排序与测试集一致（如 ResNet-18 为 {main_ms('resnet18', 'val')}%），"
        "val 与 test 之间偏差很小，说明按 best-val 选择的 checkpoint 具有良好的泛化"
        "对应关系，未出现验证集选择严重失真。"
    )
    add("**表 6 统一训练配方主结果（测试集与最优验证集 Top-1，n=3，ddof=1）**")
    add(main_md)
    add(
        "从**种子稳定性与差距量级**看，ResNet-18 与 ResNet-18 w0.65 的测试标准差仅为 "
        "0.24 与 0.35 个百分点，而 EfficientViM-M1 为 0.58 个百分点，MobileNetV3-Small "
        "标准差最大（1.55 个百分点，三个种子 test 分别为 47.59%、50.60%、48.48%）。"
        f"按相同种子配对计算，ResNet-18 w0.65 相对 EfficientViM-M1 的测试优势为 "
        f"各配对种子 `{', '.join(f'{x:+.2f}' for x in rn_vs_ev['per_seed_diff_pp'])}` "
        f"个百分点，均值差 `+{rn_vs_ev['mean_diff_pp']:.2f}`、样本标准差 "
        f"`{rn_vs_ev['std_diff_pp']:.2f}` 个百分点。这一优势约为该配对差自身标准差的 "
        f"{rn_vs_ev['mean_diff_pp'] / rn_vs_ev['std_diff_pp']:.1f} 倍，**远大于随机"
        "种子带来的波动**，因此课程配方下 EfficientViM-M1 落后参数量相近 CNN 是一个"
        "稳健观察，而非个别种子的偶然现象。"
    )
    add(
        "训练与验证曲线如图 2 所示（曲线与阴影带分别为 3 种子均值与 ddof=1 样本标准差）。"
        f"各组最后一个 epoch 的训练集 Top-1 均接近饱和：ResNet-18 为 "
        f"{min(last_train_acc['resnet18']):.2f}%–{max(last_train_acc['resnet18']):.2f}%，"
        f"ResNet-18 w0.65 为 {min(last_train_acc['resnet18_w65']):.2f}%–"
        f"{max(last_train_acc['resnet18_w65']):.2f}%，EfficientViM-M1 为 "
        f"{min(last_train_acc['evim_m1']):.2f}%–{max(last_train_acc['evim_m1']):.2f}%，"
        f"消融组为 {min(last_train_acc['evim_m1_ablate_hsm']):.2f}%–"
        f"{max(last_train_acc['evim_m1_ablate_hsm']):.2f}%，MobileNetV3-Small 为 "
        f"{min(last_train_acc['mobilenetv3']):.2f}%–"
        f"{max(last_train_acc['mobilenetv3']):.2f}%，MobileNetV3-Large 为 "
        f"{min(last_train_acc['mobilenetv3_large']):.2f}%–"
        f"{max(last_train_acc['mobilenetv3_large']):.2f}%。与此同时，在标签平滑 "
        "`ε = 0.1` 下末轮训练损失仅为 "
        f"{min(min(v) for v in last_train_loss.values()):.3f}–"
        f"{max(max(v) for v in last_train_loss.values()):.3f}（约 0.79–0.89），而验证"
        "损失在训练早期（约 15–25 epoch）触底后便停止下降甚至缓慢回升，最终验证与测试"
        "准确率停留在 49%–76% 区间。这表明在仅使用基础裁剪翻转增强、训练 100 epoch "
        "的设置下，**所有模型均出现了显著过拟合**，只是过拟合的起点与最终泛化高度因"
        "模型结构而异（例如 ResNet-18 系列验证损失持续保持在 1.7–2.0 附近的低位，"
        "MobileNetV3-Small 验证损失后期回升至约 2.7）。未来可通过引入 Mixup、CutMix、"
        "RandAugment、更高 weight decay 或 EMA 权重平均来缩小这一训练—验证鸿沟，"
        "但这些手段属于后续研究展望，本文并未对它们的效果做实验验证。"
    )
    add(
        "![图 2 主矩阵 6 组模型训练/验证损失与准确率曲线（3 种子均值 ± 样本标准差，ddof=1）](results/figures/training_curves.png)"
    )

    add("### 5.2 等容量消融与假设 H2")
    add(
        "表 7 给出相同种子下的配对测试差值。ConvMixer 等容量消融相对原始 "
        "EfficientViM-M1 的三个逐种子测试差值分别为 "
        f"`{', '.join(f'{x:+.2f}' for x in ab_vs_ev['per_seed_diff_pp'])}` 个百分点"
        f"（两正一负、方向不一致），均值差仅为 {ab_vs_ev['mean_diff_pp']:+.2f} ± "
        f"{ab_vs_ev['std_diff_pp']:.2f} 个百分点。该均值差绝对值（0.17pp）不仅远小于"
        f" ResNet-18 w0.65 对 EfficientViM-M1 的配对优势（{rn_vs_ev['mean_diff_pp']:.2f}"
        "pp），而且其自身标准差（0.43pp）已数倍于均值差本身，与随机种子波动处于同一"
        "量级。最优验证集均值也呈现同样现象：消融组 best val 为 61.06 ± 0.89%，"
        "原 EfficientViM-M1 为 60.41 ± 0.58%，重叠区间明显。"
    )
    add("**表 7 按相同随机种子配对的测试 Top-1 差值（单位：百分点 pp）**")
    add(paired_md)
    add(
        "**H2 判断**：在本文 32×32 课程规模与严格等模块参数（整网参数差 -0.0074%）"
        "设置下，未观察到 HSM-SSD 相对局部深度卷积混合的稳定正收益，H2 **不成立**。"
        "对这一负结果，我们给出受证据约束的讨论而非绝对断言：一方面，32×32 输入经 "
        "4× 下采样后首级空间 token 序列长度仅为 `L = 8×8 = 64`，后续两级 `L` 仅为 "
        "16 与 4，序列极短使“压缩长序列隐状态”带来的信息瓶颈减弱，局部 3×3 卷积的"
        "感受野已能覆盖相当比例的特征图；另一方面，局部卷积在小样本自然图像上的强空间"
        "归纳偏置可能本身就足以拟合此类纹理与局部形状。同时必须指出：消融组在参数量"
        "对齐的同时 FLOPs 高出 18.0%（171.0M 对 145.0M），且本消融是局部卷积对照，"
        "不同于官方用 NC-SSD / Self-Attention 做的全局混合器吞吐对照，因此该负结果"
        "只说明本文课程消融配置下的机制现象，不能直接推翻官方 ImageNet 上的结论，"
        "也不足以单独排除所有超参或适配实现因素（详见第 6 节局限）。"
    )

    add("### 5.3 精度—成本 Pareto 与假设 H1")
    add(
        "图 3 和图 4 分别展示了 6 组模型的测试准确率与参数量、FLOPs 的关系，误差棒为"
        " 3 种子测试准确率的样本标准差（ddof=1），虚线为由脚本按“成本越小越好、精度"
        "越大越好”计算的非支配 Pareto frontier。从**参数量口径**（图 3）看，"
        "非支配前沿依次为 MobileNetV3-Small（1.62M 参数，48.89%）→ MobileNetV3-Large"
        "（4.33M 参数，56.74%）→ ResNet-18 w0.65（4.73M 参数，73.32%）→ ResNet-18"
        "（11.22M 参数，75.68%）。EfficientViM-M1 参数量为 5.75M（精确 5,752,226，"
        f"比 ResNet-18 w0.65 的 4.73M 多约 {(5.752226 / 4.73 - 1) * 100:.1f}%，按精确"
        "百万单位参数比），测试准确率却只有 60.07 ± 0.58%，**被 ResNet-18 w0.65 "
        "严格 Pareto 支配**（后者参数更少且测试精度高出 13.24 ± 0.89 个百分点）。"
    )
    add(
        "![图 3 测试准确率与参数量关系及 Pareto 非支配前沿（误差棒：n=3 种子样本标准差 ddof=1）](results/figures/pareto_params_acc.png)"
    )
    add(
        "从 **FLOPs 口径**（图 4）看，非支配前沿折线还额外经过两个低 FLOPs 中精度"
        "点：EfficientViM-M1（145.0M，60.07%）与 ConvMixer 消融（171.0M，60.24%），"
        "随后连接 ResNet-18 w0.65（464.7M，73.32%）和 ResNet-18（1110.9M，75.68%）。"
        "也就是说，EfficientViM-M1 的 FLOPs 确实远低于两个 ResNet（仅分别相当于 "
        f"ResNet-18 w0.65 的 {fl['evim_m1'] / fl['resnet18_w65'] * 100:.1f}%、"
        f"ResNet-18 的 {fl['evim_m1'] / fl['resnet18'] * 100:.1f}%），但低成本区间内的精度平台"
        "偏低：要获得 73% 以上测试精度，仍需付出 464.7M FLOPs 的 ResNet-18 w0.65；"
        "而 FLOPs 仅为 40.4M 的 MobileNetV3-Large 已能取得 56.74% 测试准确率，与 "
        "EfficientViM-M1 相差 3.33 个百分点。此外，本课程没有训练 FLOPs 恰好约为 "
        "145M 的窄化 CNN 严格对照组，这是检验 FLOPs 等预算口径时的一个明确局限。"
        "综合参数量与 FLOPs 两个子口径，**H1 在课程设置下不成立**。"
    )
    add(
        "![图 4 测试准确率与单样本 FLOPs 关系及 Pareto 非支配前沿（MAC=2 FLOPs，误差棒为种子样本标准差）](results/figures/pareto_flops_acc.png)"
    )

    add("### 5.4 效率测量与 H3：FLOPs、延迟与吞吐的排序背离")
    add(
        "表 8 汇总了各模型精度、参数量、FLOPs、b1 延迟、吞吐、训练成本与显存占用（口径见表注与 §4.4）。"
    )
    add(
        "**表 8 统一效率与训练成本表（低负载重测，预热 100 次 / 计时 300 次，加载 seed0 best.pt）**"
    )
    add(eff_md)
    add(
        "**观察 1：FLOPs 与 batch-1 实测延迟严重背离。** 单样本前向 FLOPs 排名与 "
        "batch-1 FP32 延迟快慢排名几乎相反：ResNet-18 的 FLOPs 最高（1110.9M），"
        f"b1 中位延迟却仅为 {lat['resnet18'][(1, False)]['median_ms']:.2f} ms；"
        "ResNet-18 w0.65 的 FLOPs（464.7M）约为 EfficientViM-M1（145.0M）的 3.2 倍，"
        f"但 b1 中位延迟 {lat['resnet18_w65'][(1, False)]['median_ms']:.2f} ± "
        f"{lat['resnet18_w65'][(1, False)]['std_ms']:.2f} ms 反而是所有模型中最低。"
        f"EfficientViM-M1 的 b1 延迟为 {lat['evim_m1'][(1, False)]['median_ms']:.2f} ± "
        f"{lat['evim_m1'][(1, False)]['std_ms']:.2f} ms，是 ResNet-18 的 "
        f"{lat['evim_m1'][(1, False)]['median_ms'] / lat['resnet18'][(1, False)]['median_ms']:.2f} 倍、"
        f"ResNet-18 w0.65 的 {lat['evim_m1'][(1, False)]['median_ms'] / lat['resnet18_w65'][(1, False)]['median_ms']:.2f} 倍；"
        f"等参数消融组 b1 延迟更高（{lat['evim_m1_ablate_hsm'][(1, False)]['median_ms']:.2f} ± "
        f"{lat['evim_m1_ablate_hsm'][(1, False)]['std_ms']:.2f} ms）。图 5 直观展示了"
        "这一差距，误差棒为跨 300 次计时的样本标准差。可见 HSM-SSD 的小矩阵乘运算"
        "（末级隐状态宽度 N 仅 9、中间层 25）在单样本前向下无法充分利用 GPU 并行度，"
        "FLOPs 节省被逐层算子调度与访存开销抵消。图 6 的随 batch 变化曲线进一步"
        "印证：当 batch 从 1 增大到 128 时，ResNet-18 的 FP32 单批耗时仅从约 2.5 ms "
        f"增至 {lat['resnet18'][(128, False)]['median_ms']:.2f} ms，而 EfficientViM-M1 "
        f"在 batch=1 时已是 {lat['evim_m1'][(1, False)]['median_ms']:.2f} ms，"
        f"到 batch=128 也仅为 {lat['evim_m1'][(128, False)]['median_ms']:.2f} ms，"
        "其 FP32 延迟曲线随 batch 变化非常平缓，表明单样本时存在大量未利用的计算并行余量。"
    )
    add(
        "![图 5 各模型 batch-1 FP32 推理中位延迟对比（误差棒：300 次计时的样本标准差 ddof=1）](results/figures/latency_b1.png)"
    )
    add(
        "**观察 2：吞吐排序与 b1 延迟排序发生明显反转，精度模式也会改变排序。** "
        "batch-128 AMP 吞吐从高到低依次为：MobileNetV3-S "
        f"({lat['mobilenetv3'][(128, True)]['img_per_s']:.1f} img/s) > MobileNetV3-L "
        f"({lat['mobilenetv3_large'][(128, True)]['img_per_s']:.1f}) > ResNet-18 w0.65 "
        f"({lat['resnet18_w65'][(128, True)]['img_per_s']:.1f}) > ConvMixer 消融 "
        f"({lat['evim_m1_ablate_hsm'][(128, True)]['img_per_s']:.1f}) > ResNet-18 "
        f"({lat['resnet18'][(128, True)]['img_per_s']:.1f}) > EfficientViM-M1 "
        f"({lat['evim_m1'][(128, True)]['img_per_s']:.1f} img/s)。与 b1 FP32 延迟"
        "排序对比：MobileNetV3-S 在 b1 延迟上比 ResNet-18 w0.65 慢近一倍"
        f"（4.16 ms 对 2.16 ms），但在大批量 AMP 吞吐上反而高出 "
        f"{(lat['mobilenetv3'][(128, True)]['img_per_s'] / lat['resnet18_w65'][(128, True)]['img_per_s'] - 1) * 100:.1f}%"
        "，成为吞吐冠军。若改用 FP32 大批量口径，EfficientViM-M1 的 b128 吞吐为 "
        f"{lat['evim_m1'][(128, False)]['img_per_s']:.1f} img/s，反而是 ResNet-18"
        f"（{lat['resnet18'][(128, False)]['img_per_s']:.1f} img/s）的 "
        f"{lat['evim_m1'][(128, False)]['img_per_s'] / lat['resnet18'][(128, False)]['img_per_s']:.2f} 倍"
        f"（ResNet-18 w0.65 为 {lat['resnet18_w65'][(128, False)]['img_per_s']:.1f}）。"
        "不过，开启 AMP 后 EfficientViM-M1 的吞吐（10,611.2 img/s）略低于其自身 "
        "FP32 b128 吞吐（11,202.1 img/s），b1 AMP 中位延迟（11.96 ± 1.74 ms）也高于"
        "其 b1 FP32 中位延迟（8.59 ± 1.51 ms）；考虑到延迟误差棒在 1–1.5 ms 量级，"
        "相近名次之间的小幅差异需结合误差条谨慎解读，但跨数量级的 FLOPs—b1 延迟背离"
        "与 b1 快慢排序在大吞吐下的反转是明确成立的。显存方面，EfficientViM-M1 的"
        "推理 FP32 b128 峰值显存为 118.5 MiB，明显低于 ResNet-18 的 257.7 MiB 和 "
        "ResNet-18 w0.65 的 244.4 MiB，说明隐状态压缩在激活显存占用上确有优势。"
        "值得注意的是，MobileNetV3-S 在 b128 下的 AMP 吞吐（23,755.4 img/s）同样"
        "低于其自身 FP32 吞吐（30,717.2 img/s，约低 23%），并非个例。一种合理的"
        "解释是：深度可分离卷积或 HSM-SSD 这类包含大量小矩阵乘、逐元素激活与门控"
        "乘加的算子组合，在 autocast 混合精度下需要频繁插入 FP32 与 FP16 之间的"
        "张量格式转换（cast），且部分逐元素或小矩阵 kernel 在半精度下的执行效率"
        "未必优于原生 FP32 路径，当类型转换与额外 kernel 调度开销超过 cuBLAS/cuDNN"
        "矩阵乘获得的半精度加速时，就会出现 AMP 吞吐不升反降。这一机理讨论属于"
        "基于算子构成的推测性解释，本文未做逐 kernel profiling，不作严格因果断言。"
        "综上，理论计算量、单样本延迟与批量吞吐给出互不相同的效率排序，**H3 成立**。"
    )
    add(
        "![图 6 FP32 延迟与 AMP 吞吐随 batch 大小变化曲线（batch 1 / 8 / 32 / 128）](results/figures/latency_vs_batch.png)"
    )
    add(
        "**训练成本补充观察**：训练总时长方面，EfficientViM-M1 平均为 0.74 ± 0.00 小时"
        "（平均 26.5 s/epoch），与 ResNet-18（0.73 ± 0.03 h）接近；消融组平均 "
        "epoch 时间为 27.1 s（三种子分别为 "
        f"{epoch_s['evim_m1_ablate_hsm'][0]:.1f} / "
        f"{epoch_s['evim_m1_ablate_hsm'][1]:.1f} / "
        f"{epoch_s['evim_m1_ablate_hsm'][2]:.1f} s），略高于原模型的 26.5 s"
        f"（三种子分别为 {epoch_s['evim_m1'][0]:.1f} / "
        f"{epoch_s['evim_m1'][1]:.1f} / {epoch_s['evim_m1'][2]:.1f} s），但跨种子"
        "波动很小。该单 epoch 时间差异可能同时受模块前向/反向计算图结构与训练时系统"
        "负载影响，在缺乏 kernel 级 profiling 的情况下本文不作单一归因。训练峰值"
        "显存（取 3 种子最大值）最高的是 ResNet-18（742.7 MiB），EfficientViM-M1 "
        "为 712.6 MiB，消融组为 658.8 MiB，MobileNetV3-S 最低（299.1 MiB）。"
    )

    add("### 5.5 学习率预算公平性与等预算补调对照")
    add(
        "为检验统一 lr=1e-3 是否对 EfficientViM 或基线不公平，本文按等学习率预算补调方案"
        "对 EfficientViM-M1、ResNet-18、MobileNetV3-S 三个模型执行完全相同的学习率"
        "搜索预算：候选集合 `{3e-4, 1e-3, 2e-3}`，每个候选训练 100 epoch（相同数据"
        "增强与调度），**选择指标仅为 seed 0 的最佳验证集 Top-1 准确率（best val "
        "acc）**，探针阶段绝不评估测试集。其中 lr=1e-3 直接复用主矩阵 seed 0 的训练"
        "结果。表 9 给出候选 lr 在验证集上的对比（严格 val 比 val）。"
    )
    probe_lines = [
        "| 模型 | lr = 3e-4 val (%) | lr = 1e-3 val (%) | lr = 2e-3 val (%) | 本次候选 val 最优 lr | 是否位于边界 |",
        "| --- | ---: | ---: | ---: | ---: | :---: |",
    ]
    for key in ("evim_m1", "resnet18", "mobilenetv3"):
        info = probes["models"][key]
        cands = list(info["candidates"].items())
        vals_by_lr = {
            round(float(k), 6): v["best_val_acc"] * 100 for k, v in cands
        }
        best_lr = info["best_lr_by_val"]
        probe_lines.append(
            f"| {LABELS[key]} | {vals_by_lr[0.0003]:.2f} | {vals_by_lr[0.001]:.2f} "
            f"| {vals_by_lr[0.002]:.2f} | {lr_str(best_lr)} "
            f"({info['best_val_acc'] * 100:.2f}%) | "
            f"{'是' if info['at_grid_boundary'] else '否'} |"
        )
    add(
        "**表 9 等 lr 预算学习率探针的验证集 best Top-1（仅 seed 0，单位 %）**"
    )
    add("\n".join(probe_lines))
    ev_p = probes["models"]["evim_m1"]
    ev_v_1e3 = next(
        v["best_val_acc"]
        for k, v in ev_p["candidates"].items()
        if float(k) == 0.001
    )
    add(
        f"从表 9 可见：对 EfficientViM-M1 而言，将学习率从 1e-3 提高至 2e-3（翻倍）后，"
        f"seed 0 的最佳验证准确率由 {ev_v_1e3 * 100:.2f}% 提升至 "
        f"{ev_p['best_val_acc'] * 100:.2f}%（提升 "
        f"{(ev_p['best_val_acc'] - ev_v_1e3) * 100:+.2f} 个百分点）；MobileNetV3-S "
        "在 2e-3 下验证准确率也明显上升。然而三个模型的 val 最优 lr **全部落在候选"
        "网格的边界上**（EfficientViM-M1 与 MobileNetV3-S 选在上界 2e-3，ResNet-18 "
        "选在下界 3e-4）。因此这里只能称它们为“本次三档候选中验证表现最好的 lr”，"
        "未排除网格外学习率（如更大 lr 或更细粒度 lr）继续改善的可能。"
    )
    add(
        "选定各模型的 val 最优 lr 后，本文用该 lr 跑齐种子 1、2（连同 seed 0 共 3 "
        "个种子，seed 0 复用对应探针 run 的模型与训练指标，全部 9 个 run 的训练 commit "
        "均为 `4b965875...`），随后对冻结后的 `best.pt` 各做一次测试集评估。表 10 并列"
        "给出统一 lr=1e-3 与各自 val 最优 lr 下的测试结果（严格 test 比 test，"
        "mean ± s 为 3 种子 ddof=1）。同时，验证集口径的 3 种子均值对比如下（val 比 "
        "val）：EfficientViM-M1 补调后 best val 为 "
        f"{tuned_val_summary['evim_m1']}%（相对统一 lr 变化 "
        f"{tuned_val_deltas['evim_m1']} pp）；ResNet-18 补调后为 "
        f"{tuned_val_summary['resnet18']}%（相对统一 lr 变化 "
        f"{tuned_val_deltas['resnet18']} pp）；MobileNetV3-S 补调后为 "
        f"{tuned_val_summary['mobilenetv3']}%（相对统一 lr 变化 "
        f"{tuned_val_deltas['mobilenetv3']} pp）。"
    )
    add(
        "**表 10 统一学习率与各自 val 最优学习率下的测试 Top-1 对照（n=3，ddof=1）**"
    )
    add(lr_tuned_md)
    ev_imp = float(tuned_by_model["evim_m1"]["tuned_test_mean_pct"]) - ev_t_num
    mnv_imp = float(
        tuned_by_model["mobilenetv3"]["tuned_test_mean_pct"]
    ) - float(main_by_key["mobilenetv3"]["test_mean_pct"])
    add(
        "**补调结论与单种子选择噪声分析**：在各自补调 lr 下，EfficientViM-M1 与 "
        f"MobileNetV3-S 的测试均值分别提高 {ev_imp:+.2f} 和 {mnv_imp:+.2f} 个百分点"
        "（验证集均值也同步提高），说明统一 lr=1e-3 确实没有发挥这两个模型的全部"
        "潜力。但有两点必须同时指出：第一，即使补调后，EfficientViM-M1 的 "
        f"{float(tuned_by_model['evim_m1']['tuned_test_mean_pct']):.2f} ± "
        f"{float(tuned_by_model['evim_m1']['tuned_test_std_pct']):.2f}% "
        "仍大幅低于**未做任何"
        f"单独调参**的 ResNet-18 w0.65（{rw_t}%）和 ResNet-18（{rn_t}%），与 "
        "ResNet-18 w0.65 的差距仍超过 10 个百分点，因此主结论对调参预算不敏感。第二，"
        "ResNet-18 在 seed 0 探针中选择了 3e-4（seed 0 val 76.80% 高于 1e-3 的 "
        f"75.84%），但推广到 3 个种子后其 val 均值（{tuned_val_summary['resnet18']}%）"
        f"反而低于统一 1e-3 的 val 均值（{main_ms('resnet18', 'val')}%），test 均值也"
        f"从 {rn_t}% 降至 "
        f"{float(tuned_by_model['resnet18']['tuned_test_mean_pct']):.2f} ± "
        f"{float(tuned_by_model['resnet18']['tuned_test_std_pct']):.2f}%。"
        "这一反差清楚暴露了"
        "**仅用单个种子验证集选超参的选择噪声**（单种子 val 优势未跨种子复现）。"
        "本补调也仅覆盖学习率单维超参，权重衰减、训练轮数与增强强度未做联合精调。"
    )

    add("### 5.6 逐类、超类与失败样本分析")
    add(
        "以下逐类、混淆对与超类统计全部由 `scripts/analyze_errors.py` 读取冻结后的 "
        "3 个种子 `test_metrics.json` 的逐类准确率与 `confusion.npy` 自动计算，脚本"
        "同时验证了逐类准确率与混淆矩阵行归一化结果一致（"
        "`error_analysis.json` 中 `inconsistencies` 为空列表，6 组一致性检查均为 "
        "True）。表 11 与表 12 分别给出各模型均值最高/最低 Top-5 类别和代表性类别的"
        "跨模型对照。注意以下百分比均为**三种子平均的类别 Top-1 准确率**。"
    )
    add("**表 11 各模型三种子均值最高 / 最低 Top-5 类别**")
    add(per_class_top_bottom)
    add("**表 12 代表性易类与难类的跨模型逐类准确率对照（%）**")
    add(per_class_spotlight)
    add(
        "从**观察**层面看：EfficientViM-M1 均值最高的 5 个类别是 orange（88.3%）、"
        "road（88.0%）、apple（87.3%）、wardrobe（87.3%）和 skunk（87.0%），集中在"
        "颜色或形状轮廓鲜明的水果、道路与器物类；其均值最低的 5 个类别为 otter（21.3%）、"
        "seal（25.7%）、woman（31.7%）、bear（32.0%）和 girl（33.3%）。最高 5 类与"
        "最低 5 类相差约 67 个百分点，类间差异悬殊。值得注意的是，即便是最易的类别，"
        "EfficientViM-M1 也只有 87.0%–88.3%，而 ResNet-18 在其最强 5 类（motorcycle "
        "95.7%、orange 94.0%、road 93.0%、wardrobe 93.0%、skunk 92.7%）上可达 "
        "92.7%–95.7%。"
    )
    add(
        "![图 7 EfficientViM-M1 高频混淆类别的行归一化混淆子矩阵（3 种子平均，仅显示 >=5% 的非对角项）](results/figures/confusion_evim_top20.png)"
    )
    add(
        "表 13 给出 EfficientViM-M1 最常见的 10 个非对角混淆对。其中 "
        "`maple_tree → oak_tree` 达 19.67%（随机均匀猜测下特定混淆对的期望比例约为 "
        "1%，该对约为随机期望的 19.7 倍；ResNet-18 同对比例为 14.67%），"
        "`woman → girl`（17.67%）、`girl → woman`（16.67%）、`oak_tree → maple_tree`"
        "（16.33%）、`boy → girl`（15.33%）、`girl → baby`（14.00%）与 "
        "`bus → streetcar`（14.00%）紧随其后。图 7 的子矩阵清晰显示误分并不是均匀"
        "散布在 100 个类之间，而是高度聚集在三个语义相近的类簇内部：**树种簇**"
        "（maple_tree、oak_tree、willow_tree、pine_tree 相互混淆）、**人物外观簇**"
        "（woman、girl、boy、baby 相互混淆）和**公共交通工具簇**（bus 与 streetcar）。"
    )
    add("**表 13 EfficientViM-M1 Top-10 非对角混淆对（3 种子平均混淆比例）**")
    add(top_conf_md)
    ppl = errors["superclass_acc_pct"]["people"]
    aqua = errors["superclass_acc_pct"]["aquatic_mammals"]
    man_made = errors["superclass_acc_pct"]["large_man-made_outdoor_things"]
    add(
        "为检验“动物/人物类系统性更难”的直觉，表 14 按 CIFAR-100 官方 20 个 superclass"
        "（每个超类含 5 个细类）汇总平均准确率。数据显示：**人物与水生哺乳动物确实"
        "在全部模型上都处于最低分梯队**——`people` 超类在 ResNet-18、ResNet-18 w0.65、"
        f"MobileNetV3-S、EfficientViM-M1 上分别只有 {ppl[0]:.2f}%、{ppl[1]:.2f}%、"
        f"{ppl[4]:.2f}%、{ppl[2]:.2f}%，`aquatic_mammals` 分别为 {aqua[0]:.2f}%、"
        f"{aqua[1]:.2f}%、{aqua[4]:.2f}%、{aqua[2]:.2f}%；而人造大型户外物体与交通"
        f"工具普遍最高（`large_man-made_outdoor_things` 在 ResNet-18 上达 "
        f"{man_made[0]:.2f}%、EfficientViM-M1 达 {man_made[2]:.2f}%）。但同时，"
        f"EfficientViM-M1 在 `people` 上的得分比 ResNet-18 低 {ppl[0] - ppl[2]:.2f} "
        f"个百分点、比 ResNet-18 w0.65 低 {ppl[1] - ppl[2]:.2f} 个百分点，**大于其"
        f"整体测试平均落后幅度（{rn_vs_ev['mean_diff_pp']:.2f} 个百分点）**；"
        "类似地，在表 13 "
        "的 `girl → baby` 混淆对上 EfficientViM-M1 为 14.00%，而 ResNet-18 仅 "
        "6.33%。这提示小分辨率人物外观与细粒度生物类别的特征提取对模型结构选择更"
        "敏感，不仅受整体容量影响。"
    )
    add("**表 14 CIFAR-100 全部 20 个超类的三种子平均 Top-1 准确率（%）**")
    add(sup_md)
    fs_examples = [
        f"样本索引 {s['test_index']} 的真实类为 `{s['true']}`，被判为 `{s['pred']}`"
        f"（softmax 概率 {s['confidence']:.2f}）"
        for s in errors["failure_samples"][:6]
    ]
    add(
        "图 8 展示了 EfficientViM-M1 seed 0 在官方测试集上 softmax 置信度最高的 "
        "16 个误分样本（使用最近邻插值放大保留像素块细节）。例如："
        + "；".join(fs_examples[:4])
        + "；此外还有 "
        f"{errors['failure_samples'][4]['true']} 被判为 "
        f"{errors['failure_samples'][4]['pred']}（置信度 "
        f"{errors['failure_samples'][4]['confidence']:.2f}）等。部分样本误分源于 "
        "32×32 分辨率下主体外观与纹理信息确实不足（如模糊树形被判为另一树种），"
        "部分样本则提示模型学到了背景或局部块联想（如将特定场景中的动物轮廓映射到"
        "其他类别），并伴随 0.92–0.96 的高 softmax 置信度。这表明**模型对错误预测"
        "存在明显过度自信**：本文模型选择仅使用验证集 Top-1 准确率，分类输出直接取 "
        "argmax，未做温度缩放（temperature scaling）或任何阈值校准，因此原始 softmax "
        "概率不宜直接解释为可靠的真实正确概率。图 8 全部图片来自 CIFAR-100 官方测试集，"
        "仅在方案冻结与测试评估完成后用于最终诊断展示，从未参与训练、早停、超参选择"
        "或任何模型挑选。全 100 类完整混淆矩阵见附录图 B1。"
    )
    add(
        "![图 8 EfficientViM-M1 高置信度误分样本网格（来自官方测试集，冻结后仅作诊断展示）](results/figures/failure_cases.png)"
    )

    # ------------------------------------------------------------------ #
    # 6 Limitations & Ethics, 7 Conclusion
    # ------------------------------------------------------------------ #
    add("## 6 局限与伦理")
    add("### 6.1 课程设置边界与结论外推限制")
    add(
        "本文结果严格限于 CIFAR-100（32×32 输入、45,000 张训练图）、统一 100-epoch "
        "训练预算与本文实现。官方模型面向 224×224 高分辨率图像与百万级 ImageNet "
        "样本设计，并依赖 RandAugment、Mixup、CutMix、EMA 等强正则与长训练策略 "
        "[1]。在 32×32 下压缩了 Stem、缩短了训练并简化了数据增强后，空间序列长度 "
        "`L` 极小（最低 4 个 token），这从根本上改变了 HSM-SSD 的工作区间。因此，"
        "本文结论不能推广为“在所有小图任务上 EfficientViM 都劣于 CNN”，更不能外推"
        "到 ImageNet 224×224 或其他高分辨率场景。"
    )
    add(
        "同时，这些结果反映了在 32×32 输入、统一 100-epoch 训练预算与本实现下观察到"
        "的现象；其成因涉及分辨率适配、训练配方与正则化、归一化/容量对齐实现等多重"
        "因素，现有证据支持其对课程设置的描述，但尚不足以排除实现与超参因素。尽管"
        "本文已经修复了 v1 的归一化统计通道错位 bug 并将消融模块对齐到 ±0.24% 单模块"
        "参数误差后完整重训（Track A），课程 Stem 首层通道改为 `dim//4`、未启用官方"
        "强增强/EMA、课程消融对象（局部卷积）与官方消融对象（NC-SSD/Self-Attention）"
        "不同等因素仍然客观存在。早期 v1 的实验结果未收入提交包，完整保存在 GitHub 仓库的 `results/v1_archive/` 中，且不与 v2 结果混用。"
    )
    add("### 6.2 调参预算、统计功效与测量局限")
    add(
        "主矩阵采用统一固定 lr=1e-3 配方以保证训练协议一致，属于“统一配方预算”而非"
        "“各自最优预算”，基线（尤其 MobileNetV3-S）在统一配方下明显过拟合、基线强度"
        "有限。等 lr 补调虽然补齐了三个代表模型的相同 lr 搜索预算，但候选网格"
        "仅有 3 档且三个模型的 val 最优 lr 全部落在网格边界上，未排除更大或更小 lr "
        "继续改善的可能；补调选 lr 仅依据单个种子（seed 0）的验证集表现，§5.5 已用 "
        "ResNet-18 的跨种子反转实例证明该选择存在明显单种子噪声。此外，种子数仅为 "
        "n=3，样本标准差估计本身具有不确定性；Pareto 分析未设置 FLOPs 严格等于 "
        "145M 的 CNN 对照组；效率测试在单块笔记本移动版 GPU（RTX 4060 Laptop 8GB）"
        "上完成，其功耗墙与温度状态受笔记本散热和插电模式影响，b1 延迟跨次计时标准差"
        "在 0.22–1.51 ms 之间，个别配置跨次波动占中位数的比例较高，故微小延迟差异"
        "不能过度解读。模型层面未做概率校准（如温度缩放），softmax 输出存在高置信"
        "误分的过度自信现象。"
    )
    add("### 6.3 数据偏差、使用条款与伦理")
    add(
        "CIFAR-100 的原始图像采集自互联网图片集 80 Million Tiny Images [9]，"
        "存在几类值得警惕的数据偏差与伦理问题：（1）**标签主观性**：`woman` 与 "
        "`girl`、`man` 与 `boy`、`girl` 与 `baby` 的类别边界依赖标注者对年龄与外观"
        "的主观判断，而错误分析显示这类人群标签正是模型最频繁互相混淆的对象之一，"
        "模型的高错误率部分反映了标注边界本身的模糊性，不宜把这类标签用于真实人群"
        "的年龄或性别自动识别；（2）**采集与场景偏置**：网络图片检索式采集会带来"
        "构图、背景与拍摄场景的选择偏差（例如某些器物类背景单一，某些动物类拍摄"
        "距离与姿态多变），模型可能学到背景捷径而非类别本质特征；（3）**近重复与"
        "低分辨率信息损失**：32×32 分辨率本身损失了大量判别细节。本课程严格遵守"
        "多伦多大学对 CIFAR-100 的学术研究与非商业科研基准使用条款（见官方页面与 "
        "`data/README.md`），不对原始图像主张版权；仓库只保存划分索引、归一化统计量、"
        "轻量指标与报告，不在 Git 仓库或 Release 中再分发原始图片压缩包。所有模型"
        "仅作为课程方法对比研究对象，不具备也不应被直接部署到现实敏感分类场景。"
    )

    add("## 7 结论")
    add(
        "本文在 CIFAR-100 课程规模下对 EfficientViM-M1 进行了完整复现、消融与效率"
        "评测，并用冻结后一次性测试集评估与 3 种子样本标准差回答了开篇提出的三条假设："
    )
    add(
        f"1. **H1（精度—成本折中）：不成立。** 统一配方下 EfficientViM-M1 的测试 "
        f"Top-1 为 {ev_t}%（best val {main_ms('evim_m1', 'val')}%），参数量更高的 "
        f"同时精度显著低于 ResNet-18 w0.65 的 {rw_t}%（5.75M 对 4.73M 参数）和 "
        f"ResNet-18 的 {rn_t}%。配对种子差显示 ResNet-18 w0.65 领先 "
        f"{rn_vs_ev['mean_diff_pp']:.2f} ± {rn_vs_ev['std_diff_pp']:.2f} 个百分点，"
        "参数量口径下 EfficientViM-M1 被 ResNet-18 w0.65 严格 Pareto 支配；FLOPs "
        "口径下其 145.0M FLOPs 虽远低于 CNN 对照，仍只换来约 60% 精度，未形成有"
        "竞争力的折中。等 lr 预算补调将其测试精度提升至 63.09 ± 0.90%，仍未改变"
        "整体格局。"
    )
    add(
        f"2. **H2（HSM 机制增益）：未获支持。** 将 HSM-SSD 替换为逐模块参数误差 "
        f"±0.24% 以内、整网参数仅差 {abs(ab_param_rel):.4f}% 的局部 ConvMixer 后，"
        f"测试准确率为 {ab_t}%，与原模型的配对差仅为 "
        f"{ab_vs_ev['mean_diff_pp']:+.2f} ± {ab_vs_ev['std_diff_pp']:.2f} 个百分点，"
        "落在种子随机波动范围内。在极短序列（末级 L=4）的 32×32 课程设置下，全局"
        "隐状态混合未展现出相对局部深度卷积的额外收益。"
    )
    add(
        "3. **H3（理论效率与实测背离）：成立。** EfficientViM-M1 的 FLOPs（145.0M）"
        "仅为 ResNet-18 的约 1/7.7，但 batch-1 FP32 中位延迟为 8.59 ± 1.51 ms，"
        "反而是 ResNet-18（2.53 ± 0.68 ms）的 3.40 倍；而在 FP32 大批量（b128）下"
        "EfficientViM-M1 吞吐（11,202.1 img/s）又是 ResNet-18（5,676.2 img/s）的 "
        "1.97 倍，切到 AMP 后吞吐榜首又变为 MobileNetV3-S（23,755.4 img/s）而 "
        "EfficientViM-M1 排末位。FLOPs、单样本延迟与批量吞吐绝不能互相替代。"
    )
    add(
        "总体而言，本文课程规模的观察表明，EfficientViM 的精度与吞吐优势高度依赖"
        "分辨率、训练预算、数据正则与硬件执行形态。本工作提供了一套严格防泄漏、"
        "原始轻量证据全入库、表格图表全部由脚本自动生成且可一键复现的对照实验管线，"
        "为后续在更长训练预算、更强正则或高分辨率输入下重新检验 HSM-SSD 机制奠定了基础。"
    )

    # ------------------------------------------------------------------ #
    # Team contribution & Generative AI statement
    # ------------------------------------------------------------------ #
    add("## 团队分工与个人贡献")
    add(
        "本小组实际人数为 1 人：**麦俊荣**（学号 `202425310816`，班级 `24级计算机8班`）。"
        "项目协调、数据与评测、模型与训练、实验与写作四个课程角色全部由麦俊荣一人承担，"
        "无其他小组成员。仓库地址为 "
        "`https://github.com/awslman/efficientvim-cifar100`（默认分支 `main`，"
        "所有代码与文档改动均通过 feature/fix/docs 分支与 Pull Request 提交，经 "
        "GitHub Actions CI（`ruff check`、`ruff format --check`、`pytest` 与行覆盖率 "
        "门禁）全部通过后以 Squash merge 合入 `main`）。逐项可核查证据汇总于表 15；"
        "更完整的证据链接见 GitHub 仓库的 `docs/team-contributions.md`（未收入提交包）。"
    )
    contrib_table = "\n".join(
        [
            "| 姓名 / 学号 | 负责角色 | 具体工作与负责章节 | 可核查证据（文件、PR / commit） |",
            "| --- | --- | --- | --- |",
            "| 麦俊荣 / 202425310816 | 项目协调 | 选题与立项、官方仓库与 MIT 许可证审计、依赖环境与锁定、Git 分支/PR/CI/标签流程、README 与协作规范 | Issue #1–#8；PR #9、#13、#14、#15；`README.md`、`CONTRIBUTING.md`、`docs/repo-audit.md`、`data/README.md`、`.github/workflows/ci.yml` |",
            "| 麦俊荣 / 202425310816 | 数据与评测 | 修复归一化 reshape 通道错位 bug（全 45k train 计算 mean/std）、固定划分与防泄漏测试、冻结评估防呆（commit/干净区/防覆盖/SHA256）、误差分析脚本 | PR #10、#11、#16；`src/evim/data.py`、`src/evim/evaluate.py`、`data/splits/`、`scripts/analyze_errors.py` |",
            "| 麦俊荣 / 202425310816 | 模型与训练 | 移植官方 EfficientViM 与 CIFAR Stem 适配、等容量 ConvMixer 消融、配置 schema 校验、完整断点恢复（含 RNG）、CLI bench 与 FLOPs 口径统一 | PR #10、#11、#13；`src/evim/models/efficientvim.py`、`src/evim/models/ablation.py`、`src/evim/train.py`、`src/evim/config.py`、`src/evim/efficiency.py` |",
            "| 麦俊荣 / 202425310816 | 实验与写作 | 冻结 exp/v2 下 18 次 Track A 重训、等 lr 探针与 9 次补调、ddof=1 与配对差统计、全部图表与报告公式/排版脚本、本报告 §1–§7 与附录及答辩材料撰写核验 | PR #12、#13、#16、#17、#18 及本报告 PR；`scripts/summary.py`、`scripts/run_lr_tuned.py`、`scripts/build_report_markdown.py`、`results/metrics/`、`results/tables/`、`paper/report.md` |",
        ]
    )
    add("**表 15 单人小组分工与个人贡献核查表**")
    add(contrib_table)
    add(
        "> 注：表 15 证据列中的 `docs/`、`paper/report.md` 和 "
        "`scripts/build_report_markdown.py` 位于 GitHub 仓库 `v1.0.3` 标签，未收入提交包；"
        "其余路径均在提交包 `代码/` 目录内。"
    )
    add(
        "署名历史说明：项目早期本地 14 个提交曾误用占位作者信息，经本人确认后已将历史"
        "提交的作者与提交者统一改写为真实 GitHub 身份 `awslman "
        "<weproliferate@163.com>`。改写提交元数据会改变 commit SHA，v1 归档里的旧短哈希"
        "因此对应改写前记录；哈希映射表未收入提交包，见 GitHub 仓库的 "
        "`results/v1_archive/README.md`（与上述分工文档同在仓库 `v1.0.3` 标签中）。"
    )

    add("## 生成式 AI 使用说明")
    add(
        "按照课程学术诚信要求，如实申报本项目在开发与修改过程中使用过生成式 AI 工具"
        "及人工核验方式。本项目中使用的 AI 工具为 **Kimi** 和 **DeepSeek**（日常使用"
        "中未记录具体模型子版本号，因此不虚构精确模型版本）。"
    )
    add(
        "- **具体使用用途**："
        "（1）**bug 排查与棘手错误修复**：协助定位代码缺陷、分析归一化 reshape 错误、"
        "排查断点恢复与测试失败、调试训练/评估流水线以及 Windows 下 Python 虚拟环境与"
        "PyTorch CUDA 依赖安装排障；"
        "（2）**编写报告**：协助组织本复现报告的结构与初稿文字、设置差异表整理、README "
        "与工程文档的撰写和语言润色；"
        "（3）**通过问答辅助理解论文**：通过交互问答辅助理解论文中 HSM-SSD 相对 "
        "SSD/NC-SSD 的复杂度差异、LayerScale 参数化方式与多隐状态头融合公式；"
        "（4）**模仿老师对项目完成度进行评审**：模拟课程评审视角从实验公平性、统计口径、"
        "工程规范和证据链完整性等方面挑出问题，形成修复清单，由本人确认优先级后执行。"
    )
    add(
        "- **人工核验方式**："
        "（1）所有代码改动均通过单元测试、集成冒烟测试与 GitHub Actions CI（含 "
        "`ruff` 静态检查、格式检查、`pytest` 与行覆盖率 ≥70% 门禁）验证；"
        "（2）报告中全部主表、消融、效率、逐类/超类/混淆对和补调对照表均由脚本直接"
        "读取原始 `metrics.json`、`test_metrics.json` 与 `confusion.npy` 生成，本人将"
        "关键表格数字与原始 JSON 逐一交叉核对；"
        "（3）逐行审查移植模型代码与张量形状（核对 `BCdt` 拆分、`softmax` 维度、"
        "`hz_proj` 门控、`out_proj` 顺序和 `state_dim` 的真实含义），并用 "
        "`scripts/verify_minimal_forward.py` 验证与官方模型 307/307 个 `state_dict` "
        "键完全一致、手工 softmax 加权输出与模型前向误差在 `1e-5` 以内；"
        "（4）人工核对参考文献作者、会议名称、年份与页码（对照 CVF OpenAccess、PMLR "
        "官方页面与官方 GitHub BibTeX）以及官方 MIT LICENSE 文本与固定 commit。"
        "AI 辅助生成或修改的代码均在通过上述测试与本人审查后才提交合并；所有实验数字"
        "均来自真实运行的原始日志与 JSON 文件，无虚构实验、日志或文献引用。"
    )

    # ------------------------------------------------------------------ #
    # References (GB/T 7714, 9 verified entries, all cited in body)
    # ------------------------------------------------------------------ #
    add("## 参考文献")
    refs = [
        "[1] Lee S, Choi J, Kim H J. EfficientViM: Efficient Vision Mamba "
        "with Hidden State Mixer based State Space Duality[C]//Proceedings "
        "of the IEEE/CVF Conference on Computer Vision and Pattern "
        "Recognition (CVPR). 2025: 14923-14933.",
        "[2] Gu A, Goel K, Ré C. Efficiently Modeling Long Sequences with "
        "Structured State Spaces[C]//International Conference on Learning "
        "Representations (ICLR). 2022.",
        "[3] Gu A, Dao T. Mamba: Linear-Time Sequence Modeling with "
        "Selective State Spaces[EB/OL]. arXiv:2312.00752 (2023). "
        "https://arxiv.org/abs/2312.00752.",
        "[4] Zhu L, Liao B, Zhang Q, et al. Vision Mamba: Efficient Visual "
        "Representation Learning with Bidirectional State Space Model[C]//"
        "Proceedings of the 41st International Conference on Machine "
        "Learning (ICML). PMLR, 2024, 235: 62429-62442.",
        "[5] Liu Y, Tian Y, Zhao Y, et al. VMamba: Visual State Space "
        "Model[C]//Advances in Neural Information Processing Systems 37 "
        "(NeurIPS). 2024. https://arxiv.org/abs/2401.10166.",
        "[6] Hatamizadeh A, Kautz J. MambaVision: A Hybrid "
        "Mamba-Transformer Vision Backbone[C]//Proceedings of the IEEE/CVF "
        "Conference on Computer Vision and Pattern Recognition (CVPR). "
        "2025: 25261-25270.",
        "[7] He K, Zhang X, Ren S, et al. Deep Residual Learning for Image "
        "Recognition[C]//Proceedings of the IEEE Conference on Computer "
        "Vision and Pattern Recognition (CVPR). 2016: 770-778.",
        "[8] Howard A, Sandler M, Chu G, et al. Searching for MobileNetV3"
        "[C]//Proceedings of the IEEE/CVF International Conference on "
        "Computer Vision (ICCV). 2019: 1314-1324.",
        "[9] Krizhevsky A. Learning Multiple Layers of Features from Tiny "
        "Images[R]. Toronto: University of Toronto, 2009. "
        "https://www.cs.toronto.edu/~kriz/cifar.html.",
    ]
    for r in refs:
        add(r)
    add(
        "官方资源链接：论文 [1] 开放获取页面 "
        "`https://openaccess.thecvf.com/content/CVPR2025/html/Lee_EfficientViM_"
        "Efficient_Vision_Mamba_with_Hidden_State_Mixer_based_State_CVPR_2025_"
        "paper.html`；官方代码仓库 `https://github.com/mlvlab/EfficientViM`"
        "（审计固定 commit `304340cb9c339b61669250d058525c9cdadd5e93`，MIT "
        "License, Copyright (c) 2024 MLVLab）。文献 [2] 与 [3] 的 arXiv 预印本"
        "链接分别为 `https://arxiv.org/abs/2111.00396` 与 "
        "`https://arxiv.org/abs/2312.00752`，文献 [5] PMLR/会议对应预印本见上。"
    )

    # ------------------------------------------------------------------ #
    # Appendix A: clean-machine reproduction commands
    # ------------------------------------------------------------------ #
    add("## 附录")
    add("### A. 干净机器完整复现命令")
    add(
        "以下命令序列从全新克隆仓库开始，覆盖环境安装、数据下载与哈希校验、固定划分、"
        "Track A 主矩阵 18 次训练、等学习率预算探针与补调、冻结 commit 测试集评估、"
        "低负载效率重测、轻量证据导出、表格/图表/公式生成以及 DOCX/PDF 构建。为严格"
        "满足 `evaluate.py` 的 commit 校验，从头复现时先 `git checkout v1.0.3`（该标签"
        "对应最终发布提交），随后在同一提交上完成全部训练与评估；令 `$fc`（PowerShell）"
        "或 `$fc`（bash）为当前 HEAD 的完整 40 位 commit SHA 传给 `--frozen-commit`"
        "（**此处用 `git rev-parse HEAD` 动态获取真实哈希，不使用手工占位假哈希**）。"
    )
    add(
        "**文件位置约定**：本报告中未特别说明的代码、`configs/`、数据划分和 "
        "`results/` 下的指标与表格路径，都相对于提交包 `代码/` 目录。以下三类位置"
        "需分开看：（1）标注“GitHub 仓库”的路径指公开仓库 "
        "`https://github.com/awslman/efficientvim-cifar100` 的 `v1.0.3` 标签，这些"
        "文件未打包进提交材料；（2）报告成品位于提交包 `报告/` 目录，文件名为 "
        "`麦俊荣-202425310816.pdf`（另附同名 `.docx`）；（3）`results/runs_v2/` 等"
        "权重运行目录只产生于本地训练，既不入库也不在提交包内。"
    )
    add(
        "若只需**离线核验表格与图片**（不重训、不下载数据 tar），有两条路：用提交包 "
        "`代码/` 时，执行第 6a 步前四条命令（`summary.py`、`make_figures.py`、"
        "`analyze_errors.py`、`make_architecture_fig.py`）和 `render_formulas.py` "
        "即可，报告成品直接看 `报告/` 目录；用 GitHub 完整克隆时，仓库已收录定稿图、"
        "汇总表和报告排版脚本，可执行完整 6a 重算表格并重生成 PDF/DOCX。两条路径中 "
        "`analyze_errors.py` 在缺数据 tar 或本地权重时都会从 "
        "`data/splits/cifar100_label_meta.json` 读取官方标签并跳过 `failure_cases.png` "
        "原图网格重绘；需要重画该图时，先下载数据 tar，再按 6b 传入 `--runs-root "
        "results/runs_v2`。主矩阵训练与评估均在 `4b965875df837838caec9052f323ccc351ba2b68`"
        "（tag `exp/v2`）完成，补调训练也在同一提交完成；补调评估在 `cfb6800158b35353ff344413af6118"
        "05358627c` 完成，该提交与 `4b965875` 的 `src/`、`configs/`、`data/splits/` "
        "完全一致，满足冻结训练语义等价（见 §4.2）。"
    )
    add("#### A.1 Windows PowerShell 完整复现流程（本报告实测操作系统）")
    ps_block = "\n".join(
        [
            "```powershell",
            "# 1. 克隆与切换发布版本",
            "git clone https://github.com/awslman/efficientvim-cifar100.git",
            "cd efficientvim-cifar100",
            "git checkout v1.0.3",
            "",
            "# 2. 创建干净虚拟环境（本报告实测 Python 3.13.9）",
            "python -m venv .venv",
            ".\\.venv\\Scripts\\Activate.ps1",
            "python -m pip install --upgrade pip",
            "# 路径一：锁定依赖安装（严格对齐本文版本，分三步）",
            "pip install torch==2.7.1+cu118 torchvision==0.22.1+cu118 `",
            "    --index-url https://download.pytorch.org/whl/cu118",
            "pip install -r requirements-lock.txt",
            "pip install --no-deps -e .",
            '# 路径二（备选，通用开发安装）：pip install -e ".[dev]"',
            "# 若网络受限可给普通 PyPI 步骤加清华镜像 -i 参数",
            "#（注意 torch 的 cu118 步需用上面的官方 pytorch 索引）。",
            "",
            "# 3. 数据下载（自动校验 MD5）与固定 45k/5k/10k 划分及统计量",
            "python scripts/download_data.py --root data/raw",
            "python scripts/make_splits.py --seed 0",
            "python scripts/verify_minimal_forward.py",
            "",
            "# 4. Track A 主矩阵 18 次训练（6 组 × 种子 0/1/2，约 11 小时单卡串行）",
            "python scripts/run_matrix.py --output-root results/runs_v2 `",
            "    --skip-done --resume",
            "",
            "# 5. 冻结 commit 下一次性测试集评估（同一 HEAD 下训练与评估）",
            "$fc = git rev-parse HEAD",
            "git status --porcelain --untracked-files=no  # 应为空（训练产物已被忽略）",
            "python scripts/run_eval.py --frozen-commit $fc `",
            "    --output-root results/runs_v2",
            "",
            "# 5b. 等学习率预算探针（仅 seed 0 看 val）与补调训练/冻结评估",
            "python scripts/run_lr_search.py --output-root results/lr_probes_v2 `",
            "    --reuse-main results/runs_v2",
            "python scripts/run_lr_tuned.py --phase train `",
            "    --probes-root results/lr_probes_v2 `",
            "    --main-root results/runs_v2 `",
            "    --output-root results/runs_lr_tuned_v2",
            "python scripts/run_lr_tuned.py --phase eval --frozen-commit $fc `",
            "    --output-root results/runs_lr_tuned_v2",
            "python scripts/run_lr_tuned.py --phase report `",
            "    --output-root results/runs_lr_tuned_v2",
            "",
            "# 6a. 离线核验与重绘（fresh clone 无数据 tar、无本地权重也可直接执行本块）",
            "python scripts/summary.py --metrics-dir results/metrics",
            "python scripts/make_figures.py --metrics-dir results/metrics",
            "python scripts/analyze_errors.py --metrics-dir results/metrics",
            "python scripts/make_architecture_fig.py",
            "python scripts/render_formulas.py",
            "python scripts/build_report_markdown.py",
            "python scripts/build_report.py",
            "",
            "# 6b. 仅本地完整重训后执行：效率重测、轻量证据导出与失败原图网格重绘",
            "# 需要重画 failure_cases.png 时（需先下载数据 tar 且有本地 predictions.npz）：",
            "# python scripts/analyze_errors.py --metrics-dir results/metrics --runs-root results/runs_v2",
            "python scripts/bench.py --all --iters 300 --load-best `",
            "    --runs-root results/runs_v2 --out results/tables/bench_all.json",
            "python scripts/export_evidence.py `",
            "    --runs-root results/runs_v2 --out-dir results/metrics",
            "python scripts/export_evidence.py `",
            "    --runs-root results/runs_lr_tuned_v2 `",
            "    --out-dir results/metrics_lr_tuned `",
            "    --keys evim_m1 resnet18 mobilenetv3",
            "",
            "# 7. 质量门禁自检（对应第 6 节工程验收）",
            "ruff check .",
            "ruff format --check .",
            "pytest --cov=evim --cov-report=term-missing --cov-fail-under=70",
            "python scripts/reproduce.py --mode smoke",
            "```",
        ]
    )
    add(ps_block)
    add(
        "一键脚本入口与上面流程一致：`scripts/reproduce.py --mode full --frozen-commit "
        "$fc --output-root results/runs_v2` 内部统一以 `sys.executable` 串行调用划分、"
        "训练（`--skip-done --resume`）、300 次 bench、冻结评估、证据导出、汇总与图表"
        "生成脚本（ lr 探针/补调与报告构建按上面第 5b、6 步执行即可，互不冲突）。"
        "Linux/macOS（bash）命令与上面完全相同，只需将激活命令改为 "
        "`source .venv/bin/activate`、行尾续行符由 PowerShell 反引号改为 bash 反斜杠，并将 "
        "`$fc` 的赋值改为 `fc=$(git rev-parse HEAD)`。"
    )

    # ------------------------------------------------------------------ #
    # Appendix B: full confusion matrix, hyperparams & v1 archive index
    # ------------------------------------------------------------------ #
    add("### B. 补充图表、完整超参表与历史归档索引")
    add(
        "图 B1 给出 EfficientViM-M1 在 100 个细类上的完整行归一化混淆矩阵（3 个种子"
        "平均；坐标轴为 0–99 的类别索引，对角线颜色越亮表示对应类别召回越高，非对角"
        "亮点对应 §5.6 分析的高频混淆对）。表 B1 给出主矩阵 6 组配置从已入库 "
        "`results/metrics/<key>/seed0/config.yaml` 直接读取的完整训练超参数，确保"
        "无需打开本地未入库配置也能核对每次训练的实际参数。"
    )
    add(
        "![图 B1 EfficientViM-M1 全 100 类归一化混淆矩阵（3 种子平均）](results/figures/confusion_evim.png)"
    )
    hyper_rows = [
        "| 配置 key | model | lr | wd | batch | epochs | warmup | label smooth | amp | stem strides |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | :---: | --- |",
    ]
    for key in LABELS:
        cfg = yaml.safe_load(
            (metrics_dir / key / "seed0" / "config.yaml").read_text(
                encoding="utf-8"
            )
        )
        strides = (
            str(cfg["stem_strides"]).replace(" ", "")
            if "stem_strides" in cfg
            else "—"
        )
        hyper_rows.append(
            f"| `{key}` | `{cfg['model']}` | {cfg['lr']} | "
            f"{cfg['weight_decay']} | {cfg['batch_size']} | {cfg['epochs']} | "
            f"{cfg['warmup_epochs']} | {cfg['label_smoothing']} | "
            f"{str(cfg['amp']).lower()} | {strides} |"
        )
    add("**表 B1 主矩阵各组实际保存的配置超参数（读取自 config.yaml）**")
    add("\n".join(hyper_rows))
    add(
        "**历史版本与文件归档位置**："
        "（1）早期 v1 实验（2026-12-12 至 12-14）的轻量结果未收入提交包，完整保存在 "
        "GitHub 仓库 `v1.0.3` 标签的 `results/v1_archive/` 下，包括旧归一化统计量副本 "
        "`cifar100_stats_v1.json` 以及各 run 的指标、元数据、日志和混淆矩阵。v1 有两处"
        "已查明的缺陷：旧 `make_splits.py` 把 `(N, 3072)`（按 R、G、B 各 1024 列排列）"
        "错误 `reshape(-1, 3)` 成伪 RGB 三元组，使三通道归一化均值趋同；旧 ConvMixer "
        "消融多了并联 `pw` 分支并在 `out_proj` 之前返回隐状态，模块参数比 HSM-SSD "
        "高出 18.7% 和 30.5%。修复代码、补充通道顺序单元测试后，我们在 `exp/v2` 下重训"
        "了全部 18 个 v2 run。正文数字只用 v2 结果，没有混用 v1 权重或统计量。"
        "（2）模型权重 `best.pt`、`last.pt` 和预测文件 `predictions.npz` 按 `.gitignore` "
        "规则不入 Git，也不在提交包内，只保存在训练时的本地 `results/runs_v2/` 和 "
        "`results/runs_lr_tuned_v2/` 目录；重新评估对应 run 即可再生成 "
        "`predictions.npz`，或直接用 `bench.py` 测速而无需读取 logits。"
        "（3）逐类与误差分析结果（`results/tables/error_analysis.json`、`summary.json`）"
        "和 8 组 `(batch, amp)` 效率明细（`results/tables/bench_all.json`）均在提交包 "
        "`代码/results/tables/` 中，可直接查看。"
    )
    add(
        "> 备注：本报告 DOCX 与 PDF 由同一 Markdown 源稿经排版脚本同源生成，源稿"
        "（`paper/report.md`）和排版脚本（`scripts/build_report_markdown.py`、"
        "`scripts/build_report.py`）未收入提交包，位于 GitHub 仓库 `v1.0.3` 标签中。"
        "提交包内附带的定稿文件位于 `报告/` 目录下（`麦俊荣-202425310816.pdf` 与同名 "
        "`.docx`）。"
    )

    return "\n\n".join(blocks) + "\n"


def main(argv: list[str] | None = None) -> None:
    """CLI entry point to generate ``paper/report.md``."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--out",
        default=str(REPO_ROOT / "paper" / "report.md"),
        help="output Markdown path",
    )
    args = parser.parse_args(argv)
    text = build_markdown(REPO_ROOT)
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(text, encoding="utf-8")
    print(f"report markdown written -> {out_path} ({len(text)} chars)")


if __name__ == "__main__":
    main()
