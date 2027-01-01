"""用 matplotlib mathtext 将方法章公式渲染为 300dpi PNG，嵌入 Word/PDF 不乱码。

输出到 ``results/figures/formula_*.png``。所有公式符号与
``src/evim/models/efficientvim.py`` 的 HSMSSD/Block/forward 逐行对应。
"""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

FORMULAS: dict[str, str] = {
    "formula_ce": (
        r"$\mathcal{L}_{\mathrm{LS}} = -\frac{1}{B}\sum_{i=1}^{B}"
        r"\,\sum_{c=1}^{K} q_{i,c}\,\log p_{i,c},\quad "
        r"q_{i,c} = (1-\varepsilon)\,\delta_{c,y_i} + \frac{\varepsilon}{K}$"
    ),
    "formula_layerscale": (
        r"$x \leftarrow (1-\alpha_k)\odot x + \alpha_k \odot F_k(x),\quad"
        r" \alpha_k = \mathrm{sigmoid}(p_k),\quad p_k^{(0)} = 10^{-4}$"
    ),
    "formula_hsm_proj": (
        r"$(\mathcal{B},\, C,\, dt) = \mathrm{split}\left(\mathrm{DWConv}"
        r"(\mathrm{proj}_{BCdt}(u))\right),\quad"
        r" A = \mathrm{softmax}(dt + A_{\mathrm{param}})$"
    ),
    "formula_hsm_state": (
        r"$H_{\mathrm{state}} = u\,(A \odot \mathcal{B})^{\top},\quad"
        r" (\hat{h},\, z) = \mathrm{split}(W_{hz}\, H_{\mathrm{state}})$"
    ),
    "formula_hsm_out": (
        r"$h = W_{\mathrm{out}}\left(\hat{h} \odot \mathrm{SiLU}(z)"
        r" + D \odot \hat{h}\right),\quad y = \mathrm{reshape}(h\, C)$"
    ),
    "formula_fusion": (
        r"$z = \sum_{i=1}^{4} \frac{\exp(w_i)}{\sum_{j=1}^{4}\exp(w_j)}"
        r"\,\mathrm{Head}_i(v_i)$"
    ),
    "formula_pool": (
        r"$v_{1..3} = \mathrm{GAP1d}(\mathrm{LN1D}(h_i)),\quad"
        r" v_{4} = \mathrm{GAP2d}(\mathrm{LN2D}(x))$"
    ),
}


def render_formulas(out_dir: Path) -> list[Path]:
    """Render each formula into a tight 300dpi white-background PNG."""
    out_dir.mkdir(parents=True, exist_ok=True)
    saved = []
    for name, math_str in FORMULAS.items():
        fig = plt.figure(figsize=(10, 0.85), dpi=300, facecolor="white")
        fig.text(0.5, 0.5, math_str, ha="center", va="center", fontsize=17)
        path = out_dir / f"{name}.png"
        fig.savefig(
            path,
            dpi=300,
            bbox_inches="tight",
            pad_inches=0.06,
            facecolor="white",
        )
        plt.close(fig)
        saved.append(path)
        print("saved formula:", path)
    return saved


def main() -> None:
    """CLI entry point for formula PNG rendering."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", default="results/figures")
    args = parser.parse_args()
    render_formulas(Path(args.out_dir))


if __name__ == "__main__":
    main()
