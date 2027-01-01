"""脚本驱动的误差与失败分析：逐类、超类、混淆矩阵、top 混淆对与失败样本图。

所有表格与混淆矩阵均从 ``results/metrics`` 入库轻量证据脚本计算，离线无
数据 tar 时使用 ``data/splits/cifar100_label_meta.json`` 静态官方标签；只有
本地同时具备数据 tar 与 ``predictions.npz`` 时才重绘失败样本原图网格
``failure_cases.png``（缺失则跳过原图网格并保留 0 退出码）。测试集样本仅用于
方案冻结后的最终诊断展示，绝不参与任何调参。

用法：
    python scripts/analyze_errors.py --metrics-dir results/metrics \
        --runs-root results/runs_v2 --out-tables results/tables \
        --out-figs results/figures
"""

import argparse
import json
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import textwrap

import matplotlib.pyplot as plt
import numpy as np

from evim.cifar_tar import CIFAR100Tar
from evim.experiments import MAIN_MATRIX

LABELS = {
    "resnet18": "ResNet-18",
    "resnet18_w65": "ResNet-18 w0.65",
    "evim_m1": "EfficientViM-M1",
    "evim_m1_ablate_hsm": "EfficientViM (ConvMixer)",
    "mobilenetv3": "MobileNetV3-S",
    "mobilenetv3_large": "MobileNetV3-L",
}

BUNDLED_META_PATH = (
    Path(__file__).resolve().parents[1]
    / "data"
    / "splits"
    / "cifar100_label_meta.json"
)


def _softmax(x: np.ndarray, axis: int = -1) -> np.ndarray:
    e = np.exp(x - x.max(axis=axis, keepdims=True))
    return e / e.sum(axis=axis, keepdims=True)


def _read_label_names_from_tar(
    tar_path: str | Path,
) -> tuple[list[str], np.ndarray, list[str]]:
    base = CIFAR100Tar(tar_path)
    meta = base.meta
    fine_names = [s.decode("utf-8") for s in meta[b"fine_label_names"]]
    coarse_names = [s.decode("utf-8") for s in meta[b"coarse_label_names"]]
    fine_to_coarse = np.zeros(len(fine_names), dtype=np.int64)
    # map each fine label to its coarse label from training tuples
    seen: dict[int, int] = {}
    for f_lab, c_lab in zip(
        base.train[b"fine_labels"], base.train[b"coarse_labels"], strict=False
    ):
        f_int, c_int = int(f_lab), int(c_lab)
        if f_int in seen and seen[f_int] != c_int:
            raise ValueError(f"inconsistent fine->coarse mapping for {f_int}")
        seen[f_int] = c_int
    for f in range(len(fine_names)):
        fine_to_coarse[f] = seen[f]
    return fine_names, fine_to_coarse, coarse_names


def _read_label_names_from_meta(
    meta_path: str | Path,
) -> tuple[list[str], np.ndarray, list[str]]:
    meta = json.loads(Path(meta_path).read_text(encoding="utf-8"))
    fine_names = [str(s) for s in meta["fine_label_names"]]
    coarse_names = [str(s) for s in meta["coarse_label_names"]]
    fine_to_coarse = np.asarray(meta["fine_to_coarse"], dtype=np.int64)
    return fine_names, fine_to_coarse, coarse_names


def load_label_names(
    tar_path: str | Path,
    meta_path: str | Path | None = None,
) -> tuple[list[str], np.ndarray, list[str]]:
    """Return fine_names, fine_to_coarse array and coarse_names.

    Read official tar ``meta`` when ``tar_path`` exists (cross-checking bundled
    JSON metadata); otherwise fall back to bundled JSON label metadata so that
    all metric tables can be recomputed offline without the 169 MB tar archive.
    """
    meta_file = Path(meta_path) if meta_path is not None else BUNDLED_META_PATH
    tar_file = Path(tar_path)
    if tar_file.exists():
        fine_names, fine_to_coarse, coarse_names = _read_label_names_from_tar(
            tar_file
        )
        if meta_file.exists():
            jf, jf2c, jc = _read_label_names_from_meta(meta_file)
            if (
                fine_names != jf
                or coarse_names != jc
                or fine_to_coarse.tolist() != jf2c.tolist()
            ):
                raise ValueError(
                    f"dataset tar meta disagrees with bundled {meta_file}"
                )
        return fine_names, fine_to_coarse, coarse_names
    if not meta_file.exists():
        raise FileNotFoundError(
            f"neither dataset tar ({tar_file}) nor bundled label metadata "
            f"({meta_file}) is available"
        )
    print(
        f"INFO: dataset tar not found ({tar_file}), "
        "using bundled label metadata"
    )
    return _read_label_names_from_meta(meta_file)


def run_analysis(
    metrics_dir: str | Path,
    runs_root: str | Path,
    tar_path: str | Path,
    out_tables: str | Path,
    out_figs: str | Path,
    seed_for_samples: int = 0,
    strict_samples: bool = False,
) -> dict[str, Any]:
    """Compute per-class/superclass/confusion tables and diagnostic figures."""
    metrics_root = Path(metrics_dir)
    runs = Path(runs_root)
    tables = Path(out_tables)
    figs = Path(out_figs)
    tar_file = Path(tar_path)
    tables.mkdir(parents=True, exist_ok=True)
    figs.mkdir(parents=True, exist_ok=True)

    fine_names, fine_to_coarse, coarse_names = load_label_names(tar_file)

    per_class_means: dict[str, np.ndarray] = {}
    confusion_means: dict[str, np.ndarray] = {}
    mismatches: list[str] = []
    for spec in MAIN_MATRIX:
        pcs, mats = [], []
        for s in spec.seeds:
            tm_path = (
                metrics_root / spec.key / f"seed{s}" / "test_metrics.json"
            )
            tm = json.loads(tm_path.read_text(encoding="utf-8"))
            pcs.append(tm["per_class_acc"])
            cm_path = metrics_root / spec.key / f"seed{s}" / "confusion.npy"
            if cm_path.exists():
                mats.append(np.load(cm_path).astype(np.float64))
        arr = np.asarray(pcs, dtype=float).mean(axis=0)
        per_class_means[spec.key] = arr
        if mats:
            confusion_means[spec.key] = np.mean(mats, axis=0)

    # 真实自洽校验：1) confusion.npy 对角线比例与 per_class_acc 一致；
    # 2) test_metrics.json 的 worst/best 类与该种子排序一致。
    consistency_notes = []
    for spec in MAIN_MATRIX:
        seed_consistent = True
        for s in spec.seeds:
            tm = json.loads(
                (
                    metrics_root / spec.key / f"seed{s}" / "test_metrics.json"
                ).read_text(encoding="utf-8")
            )
            pc = np.array(tm["per_class_acc"])
            if set(np.argsort(pc)[:5].tolist()) != set(tm["worst_classes"]):
                seed_consistent = False
            if set(np.argsort(pc)[-5:].tolist()) != set(tm["best_classes"]):
                seed_consistent = False
            cm_p = metrics_root / spec.key / f"seed{s}" / "confusion.npy"
            if cm_p.exists():
                cm = np.load(cm_p).astype(float)
                rc = cm.diagonal() / np.maximum(cm.sum(axis=1), 1)
                if not np.allclose(rc, pc, atol=2e-3):
                    seed_consistent = False
                    mismatches.append(
                        f"{spec.key} seed{s}: cm diag != per_class_acc"
                    )
        consistency_notes.append(
            f"{LABELS[spec.key]}: per-seed top5/bottom5 and confusion-derived "
            f"per_class_acc consistent = {seed_consistent}"
        )
    # mismatches 仅记录不一致项；consistency_notes 记录逐模型核验结论

    verification_rows = [
        "| 模型 | 均值最高 5 类 | 均值最低 5 类 | 说明 |",
        "| --- | --- | --- | --- |",
    ]
    best_worst_details = {}
    for key, arr in per_class_means.items():
        top_idx = np.argsort(arr)[::-1][:5]
        bot_idx = np.argsort(arr)[:5]
        top_str = ", ".join(
            f"{fine_names[i]} ({arr[i] * 100:.1f}%)" for i in top_idx
        )
        bot_str = ", ".join(
            f"{fine_names[i]} ({arr[i] * 100:.1f}%)" for i in bot_idx
        )
        verification_rows.append(
            f"| {LABELS[key]} | {top_str} | {bot_str} | 三种子均值排序 |"
        )
        best_worst_details[key] = {
            "top5": {fine_names[i]: round(float(arr[i]), 4) for i in top_idx},
            "bottom5": {
                fine_names[i]: round(float(arr[i]), 4) for i in bot_idx
            },
        }

    # 指定受检类别的全模型准确率对照（防止手写概括失真）
    spotlight_names = [
        "road",
        "wardrobe",
        "orange",
        "motorcycle",
        "skunk",
        "sunflower",
        "seal",
        "otter",
        "possum",
        "woman",
        "man",
        "bear",
        "lizard",
        "girl",
        "boy",
    ]
    name_to_idx = {n: i for i, n in enumerate(fine_names)}
    spotlight_rows = [
        "| 类别 | " + " | ".join(LABELS[s.key] for s in MAIN_MATRIX) + " |",
        "| --- | " + " | ".join("---:" for _ in MAIN_MATRIX) + " |",
    ]
    spotlight_data = {}
    for cls_name in spotlight_names:
        if cls_name not in name_to_idx:
            continue
        ci = name_to_idx[cls_name]
        vals = [per_class_means[s.key][ci] * 100 for s in MAIN_MATRIX]
        spotlight_rows.append(
            f"| {cls_name} | " + " | ".join(f"{v:.1f}%" for v in vals) + " |"
        )
        spotlight_data[cls_name] = {
            LABELS[s.key]: round(float(per_class_means[s.key][ci]), 4)
            for s in MAIN_MATRIX
        }

    # 超类平均准确率表
    sup_lines = [
        "| 超类 (superclass) | "
        + " | ".join(LABELS[s.key] for s in MAIN_MATRIX)
        + " |",
        "| --- | " + " | ".join("---:" for _ in MAIN_MATRIX) + " |",
    ]
    sup_acc: dict[str, list[float]] = {}
    for sc in range(len(coarse_names)):
        cls_idx = np.where(fine_to_coarse == sc)[0]
        vals = [
            float(per_class_means[s.key][cls_idx].mean()) * 100
            for s in MAIN_MATRIX
        ]
        sup_acc[coarse_names[sc]] = [round(v, 2) for v in vals]
        sup_lines.append(
            f"| {coarse_names[sc]} | "
            + " | ".join(f"{v:.2f}%" for v in vals)
            + " |"
        )
    (tables / "superclass_acc.md").write_text(
        "> 注：超类内 5 个细类的三种子平均 per-class acc 取均值（%）。\n\n"
        + "\n".join(sup_lines)
        + "\n",
        encoding="utf-8",
    )

    # 主方法 Evim top-10 混淆对表（三种子平均混淆矩阵，行归一化比例）
    target_key = "evim_m1"
    if target_key not in confusion_means:
        raise FileNotFoundError(
            f"confusion.npy missing under {target_key}; evaluate first"
        )
    cm_mean = confusion_means[target_key]
    row_sums = cm_mean.sum(axis=1, keepdims=True)
    cm_rate = cm_mean / np.maximum(row_sums, 1.0)
    off_diag = cm_rate.copy()
    np.fill_diagonal(off_diag, 0.0)
    flat_order = np.argsort(off_diag.ravel())[::-1]
    top_pairs = []
    for flat in flat_order:
        t, p = divmod(int(flat), cm_rate.shape[1])
        if t == p:
            continue
        rate = float(cm_rate[t, p])
        top_pairs.append((t, p, rate))
        if len(top_pairs) == 10:
            break
    top_conf_lines = [
        "| 排名 | 真实类 → 预测类 | Evim 混淆率 | RN18 同对比例 | 随机倍数 |",
        "| ---: | --- | ---: | ---: | ---: |",
    ]
    rn_cm_rate = (
        confusion_means["resnet18"]
        / np.maximum(
            confusion_means["resnet18"].sum(axis=1, keepdims=True), 1.0
        )
        if "resnet18" in confusion_means
        else None
    )
    top_conf_data = []
    for rank, (t, p, rate) in enumerate(top_pairs, start=1):
        rn_r = float(rn_cm_rate[t, p]) if rn_cm_rate is not None else 0.0
        top_conf_lines.append(
            f"| {rank} | {fine_names[t]}→{fine_names[p]} | {rate * 100:.2f}% "
            f"| {rn_r * 100:.2f}% | {rate * 100:.1f}× |"
        )
        top_conf_data.append(
            {
                "true": fine_names[t],
                "pred": fine_names[p],
                "evim_rate": round(rate, 4),
                "resnet18_rate": round(rn_r, 4),
            }
        )
    (tables / "top_confusions.md").write_text(
        "> 注：三种子平均混淆矩阵按真实类总数行归一化后的非对角比例；"
        "随机乱猜的单个特定混淆对期望比例约为 1%（100 类均匀时）。\n\n"
        + "\n".join(top_conf_lines)
        + "\n",
        encoding="utf-8",
    )

    # per_class.md：汇总最佳/最差 5 类表 + 指定类别全模型对照 + 验证说明
    pc_md = (
        "> 注：由脚本读取三种子 per_class_acc 均值生成（%）；"
        "与 confusion 行比例一致（每类 100 图）。\n\n"
        "## 各模型最高 / 最低 Top-5 类别\n\n"
        + "\n".join(verification_rows)
        + "\n\n## 代表性类别跨模型准确率对照（脚本实测）\n\n"
        + "\n".join(spotlight_rows)
        + "\n"
    )
    (tables / "per_class.md").write_text(pc_md, encoding="utf-8")

    # 图 1：完整 100 类混淆矩阵高清图（附录）
    fig, ax = plt.subplots(figsize=(12, 10))
    im = ax.imshow(cm_rate, cmap="viridis", vmin=0, vmax=1)
    ax.set_title("Normalized confusion matrix - EfficientViM-M1 (3-seed mean)")
    ax.set_xlabel("Predicted class index (0-99)")
    ax.set_ylabel("True class index (0-99)")
    fig.colorbar(im, ax=ax, label="Fraction of true class")
    fig.tight_layout()
    full_cm_path = figs / "confusion_evim.png"
    fig.savefig(full_cm_path, dpi=180)
    plt.close(fig)

    # 图 2：最容易混淆的 top-20 相关类别子矩阵（带可读类名标签）
    involved: list[int] = []
    for t, p, _ in top_pairs:
        for idx in (t, p):
            if idx not in involved:
                involved.append(idx)
    involved = involved[:20]
    sub = cm_rate[np.ix_(involved, involved)]
    sub_labels = [fine_names[i] for i in involved]
    fig, ax = plt.subplots(figsize=(9, 8))
    im = ax.imshow(sub, cmap="magma", vmin=0, vmax=max(0.4, float(sub.max())))
    ax.set_xticks(range(len(involved)))
    ax.set_xticklabels(sub_labels, rotation=45, ha="right", fontsize=9)
    ax.set_yticks(range(len(involved)))
    ax.set_yticklabels(sub_labels, fontsize=9)
    ax.set_xlabel("Predicted class")
    ax.set_ylabel("True class")
    ax.set_title("Top-confused classes submatrix (Evim-M1, row-normalized)")
    for i in range(len(involved)):
        for j in range(len(involved)):
            if i != j and sub[i, j] >= 0.05:
                ax.text(
                    j,
                    i,
                    f"{sub[i, j] * 100:.0f}%",
                    ha="center",
                    va="center",
                    fontsize=8,
                    color="white" if sub[i, j] < 0.3 else "black",
                )
    fig.colorbar(im, ax=ax, label="Fraction of true class")
    fig.tight_layout()
    top_cm_path = figs / "confusion_evim_top20.png"
    fig.savefig(top_cm_path, dpi=180)
    plt.close(fig)

    # 图 3：高置信度误分失败样本网格（16 张，CPU 读取测试集原图 + 本地 logits）
    # 只有数据 tar 与本地 predictions.npz 同时存在时才重绘原图网格；
    # 离线 fresh clone 下跳过该图并保留已有元数据，保证表格与 JSON 零 diff。
    npz_path = (
        runs / target_key / f"seed{seed_for_samples}" / "predictions.npz"
    )
    can_draw_samples = npz_path.exists() and tar_file.exists()
    if strict_samples and not can_draw_samples:
        raise FileNotFoundError(
            "--strict-samples requires dataset tar and local "
            f"predictions.npz (tar={tar_file}, predictions={npz_path})"
        )
    failure_path = figs / "failure_cases.png"
    failure_meta: list[dict[str, Any]] = []
    if can_draw_samples:
        npz = np.load(npz_path)
        logits, labels = npz["logits"], npz["labels"]
        probs = _softmax(logits, axis=1)
        preds = logits.argmax(axis=1)
        conf = probs.max(axis=1)
        wrong_idx = np.where(preds != labels)[0]
        wrong_idx = wrong_idx[np.argsort(conf[wrong_idx])[::-1]]

        # 多样化挑选：每个真实类最多取 2 个，避免网格全被同一类占据
        chosen = []
        cls_count: dict[int, int] = {}
        for idx in wrong_idx:
            t = int(labels[idx])
            if cls_count.get(t, 0) < 2:
                chosen.append(int(idx))
                cls_count[t] = cls_count.get(t, 0) + 1
            if len(chosen) == 16:
                break

        base = CIFAR100Tar(tar_path)
        test_data = base.test[b"data"]
        fig, axes = plt.subplots(4, 4, figsize=(11, 11.5))
        for ax, idx in zip(axes.flat, chosen, strict=False):
            rgb = test_data[idx].reshape(3, 32, 32).transpose(1, 2, 0)
            t_lab, p_lab = int(labels[idx]), int(preds[idx])
            ax.imshow(rgb, interpolation="nearest")
            ax.set_xticks([])
            ax.set_yticks([])
            true_short = "\n".join(textwrap.wrap(fine_names[t_lab], 14))
            pred_short = "\n".join(textwrap.wrap(fine_names[p_lab], 14))
            ax.set_title(
                f"True: {true_short}\nPred: {pred_short} ({conf[idx]:.2f})",
                fontsize=8.5,
                color="#B22222",
            )
            failure_meta.append(
                {
                    "test_index": idx,
                    "true": fine_names[t_lab],
                    "pred": fine_names[p_lab],
                    "confidence": round(float(conf[idx]), 4),
                }
            )
        fig.suptitle(
            "High-confidence errors on CIFAR-100 official test set\n"
            f"({LABELS[target_key]}, s{seed_for_samples}; post-freeze, "
            "not used for tuning)",
            fontsize=11,
        )
        fig.tight_layout(rect=(0, 0, 1, 0.95))
        fig.savefig(failure_path, dpi=180)
        plt.close(fig)
    else:
        print(
            "SKIP failure_cases.png: dataset tar or local predictions.npz "
            f"not found (tar={tar_file}, predictions={npz_path}); "
            "all metric tables and confusion plots have been generated"
        )
        prev_json = tables / "error_analysis.json"
        if prev_json.exists():
            prev = json.loads(prev_json.read_text(encoding="utf-8"))
            failure_meta = prev.get("failure_samples", [])

    machine_summary = {
        "best_worst_by_model": best_worst_details,
        "spotlight_per_class": spotlight_data,
        "superclass_acc_pct": sup_acc,
        "top10_confusions_evim": top_conf_data,
        "failure_samples": failure_meta,
        "verification_notes": consistency_notes,
        "inconsistencies": mismatches,
    }
    (tables / "error_analysis.json").write_text(
        json.dumps(machine_summary, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return machine_summary


def main() -> None:
    """CLI entry point for error analysis."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--metrics-dir", default="results/metrics")
    parser.add_argument("--runs-root", default="results/runs_v2")
    parser.add_argument("--tar", default="data/raw/cifar-100-python.tar.gz")
    parser.add_argument("--out-tables", default="results/tables")
    parser.add_argument("--out-figs", default="results/figures")
    parser.add_argument("--seed-for-samples", type=int, default=0)
    parser.add_argument(
        "--strict-samples",
        action="store_true",
        help="require dataset tar and predictions.npz for failure_cases.png",
    )
    args = parser.parse_args()
    run_analysis(
        args.metrics_dir,
        args.runs_root,
        args.tar,
        args.out_tables,
        args.out_figs,
        args.seed_for_samples,
        strict_samples=args.strict_samples,
    )
    print("error analysis tables and figures saved")


if __name__ == "__main__":
    main()
