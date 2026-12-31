"""生成与代码数据流一致的方法结构框图 ``results/figures/architecture.png``。

纯 matplotlib patches 绘制，标签全英文避免跨平台中文字体缺字方框。
数据流对照 ``src/evim/models/efficientvim.py`` 的 forward / HSMSSD.forward。
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch


def _box(ax, x, y, w, h, text, fc="#EEF4FF", ec="#2F5597", fs=8.5):
    patch = FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle="round,pad=0.02,rounding_size=0.03",
        facecolor=fc,
        edgecolor=ec,
        linewidth=1.2,
    )
    ax.add_patch(patch)
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs)


def _arrow(ax, x1, y1, x2, y2, color="#333333", ls="-"):
    arr = FancyArrowPatch(
        (x1, y1),
        (x2, y2),
        arrowstyle="-|>",
        mutation_scale=11,
        color=color,
        linewidth=1.2,
        linestyle=ls,
    )
    ax.add_patch(arr)


def build_architecture_figure(
    out_path: str | Path = "results/figures/architecture.png",
) -> Path:
    """Draw backbone, hidden-state heads, fusion and block internals."""
    fig = plt.figure(figsize=(14, 9.2), dpi=200)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 14)
    ax.set_ylim(0, 9.2)
    ax.axis("off")

    ax.text(
        7.0,
        8.95,
        "EfficientViM-M1 Course Architecture & MSF Dataflow",
        ha="center",
        va="center",
        fontsize=12.5,
        weight="bold",
    )

    y_main = 6.3
    _box(
        ax,
        0.25,
        y_main,
        1.15,
        1.05,
        "Input\n32 x 32\nRGB (3 ch)",
        fc="#F2F2F2",
        ec="#666666",
    )
    _box(
        ax,
        1.85,
        y_main,
        1.95,
        1.05,
        "Conv Stem\n2 x stride-2 Conv\n3->32->128 ch\nout: 8x8, 128 ch",
        fc="#E2EFDA",
        ec="#548235",
    )
    _box(
        ax, 4.3, y_main, 1.7, 1.05, "Stage 0\n2 x Block\nd=128, N=49\nin: 8x8"
    )
    _box(
        ax,
        6.35,
        y_main,
        1.45,
        1.05,
        "PatchMerging\nstride 2\n8x8 -> 4x4\n128 -> 192 ch",
        fc="#FFF2CC",
        ec="#BF9000",
        fs=8,
    )
    _box(
        ax, 8.15, y_main, 1.7, 1.05, "Stage 1\n2 x Block\nd=192, N=25\nin: 4x4"
    )
    _box(
        ax,
        10.2,
        y_main,
        1.45,
        1.05,
        "PatchMerging\nstride 2\n4x4 -> 2x2\n192 -> 320 ch",
        fc="#FFF2CC",
        ec="#BF9000",
        fs=8,
    )
    _box(
        ax, 12.0, y_main, 1.7, 1.05, "Stage 2\n2 x Block\nd=320, N=9\nin: 2x2"
    )

    _arrow(ax, 1.4, 6.825, 1.85, 6.825)
    _arrow(ax, 3.8, 6.825, 4.3, 6.825)
    _arrow(ax, 6.0, 6.825, 6.35, 6.825)
    _arrow(ax, 7.8, 6.825, 8.15, 6.825)
    _arrow(ax, 9.85, 6.825, 10.2, 6.825)
    _arrow(ax, 11.65, 6.825, 12.0, 6.825)

    _box(ax, 12.05, 4.7, 1.6, 0.9, "Final x\n2x2, 320 ch", fc="#D9E1F2")
    _arrow(ax, 12.85, 6.3, 12.85, 5.6)

    hx = [0.4, 3.8, 7.2]
    dims = [128, 192, 320]
    sds = [49, 25, 9]
    for i, xpos in enumerate(hx):
        label = (
            f"Head {i + 1}: hidden state h_{i + 1}\n"
            f"LayerNorm1D + GAP1d + Linear\n"
            f"(d={dims[i]}, state N={sds[i]}) -> logits"
        )
        _box(ax, xpos, 4.6, 3.0, 1.0, label, fc="#FCE4D6", ec="#C55A11", fs=8)

    # dashed arrows representing last-block hidden state h_i tapped per stage
    _arrow(ax, 5.1, 6.3, 1.9, 5.6, color="#C55A11", ls="--")
    _arrow(ax, 8.95, 6.3, 5.3, 5.6, color="#C55A11", ls="--")
    _arrow(ax, 12.4, 6.3, 8.7, 5.6, color="#C55A11", ls="--")

    _box(
        ax,
        11.55,
        3.2,
        2.2,
        1.0,
        "Head 4: feature map x\nLayerNorm2D + GAP2d\n+ Linear (320->100)",
        fc="#FCE4D6",
        ec="#C55A11",
        fs=8,
    )
    _arrow(ax, 12.85, 4.7, 12.85, 4.2, color="#C55A11")

    fusion_cx = 6.3
    for xpos in hx:
        _arrow(ax, xpos + 1.5, 4.6, fusion_cx - 0.8, 2.85, color="#C55A11")
    _arrow(ax, 11.55, 3.5, fusion_cx + 2.2, 2.85, color="#C55A11")

    _box(
        ax,
        fusion_cx - 2.4,
        1.9,
        4.8,
        0.95,
        "Softmax-weighted fusion (learnable w)\n"
        "z = sum_i [exp(w_i) / sum_j exp(w_j)] * Head_i",
        fc="#FCE4D6",
        ec="#C55A11",
        fs=9,
    )
    _arrow(ax, fusion_cx, 1.9, fusion_cx, 1.2)
    _box(
        ax,
        fusion_cx - 1.5,
        0.35,
        3.0,
        0.85,
        "Logits z (100 classes)\nCE loss (label_smoothing=0.1)",
        fc="#E2EFDA",
        ec="#548235",
        fs=9,
    )

    # Bottom-left inset: block & HSM-SSD internal pipeline
    ax.add_patch(
        FancyBboxPatch(
            (0.2, 0.12),
            3.5,
            3.3,
            boxstyle="round,pad=0.04",
            facecolor="#FAFAFA",
            edgecolor="#888888",
            linestyle="--",
        )
    )
    ax.text(
        1.95,
        3.2,
        "Block & HSM-SSD internals",
        ha="center",
        fontsize=9,
        weight="bold",
    )
    ax.text(
        0.3,
        1.7,
        "alpha = sigmoid(p), init 1e-4\n"
        "x <- (1-a1)x + a1*DWConv1(x)\n"
        "u <- LN1D(flatten(x))  (B,d,L)\n"
        "y, h = HSMSSD(u)  (y:B,d,H,W; h:B,d,N)\n"
        "x <- (1-a2)x + a2*y\n"
        "x <- (1-a3)x + a3*DWConv2(x)\n"
        "x <- (1-a4)x + a4*FFN(x)\n"
        "\nHSM-SSD on u (B,d,L):\n"
        "B,C,dt = split(DWConv(BCdt(u)))  (B,N,L)\n"
        "A = softmax(dt + A_param, dim=-1)\n"
        "h0 = u @ (A*B)^T  (B,d_in,N)\n"
        "h,z = split(hz_proj(h0))\n"
        "h_out = out_proj(h*SiLU(z)+h*D)  (B,d,N)\n"
        "y = reshape(h_out @ C, (B,d,H,W))\n"
        "return y, h_out  (h used by heads)",
        ha="left",
        va="center",
        fontsize=6.2,
        family="monospace",
    )
    # right-bottom small legend
    ax.text(
        11.6,
        0.85,
        "Black: feature map x\nOrange dash: hidden h\nOrange: logits",
        ha="left",
        fontsize=8,
        color="#444444",
    )

    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return out


def main() -> None:
    """CLI entry point for architecture diagram generation."""
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--out",
        default="results/figures/architecture.png",
        help="Output PNG path.",
    )
    args = parser.parse_args()
    p = build_architecture_figure(args.out)
    print("saved architecture figure:", p)


if __name__ == "__main__":
    main()
