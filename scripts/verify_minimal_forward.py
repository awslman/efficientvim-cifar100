"""最小前向验证与官方结构核对脚本（生成审计日志）。

用法：
    python scripts/verify_minimal_forward.py

可选传入 ``--official-dir``（存放官方 ``classification/models`` 下
``EfficientViM.py`` 与 ``utils.py`` 的目录）做逐键 state_dict 比对；
不传时仅用本包模型完成全部形状与参数量检查，干净环境可直接运行。
"""

import argparse
import platform
from datetime import datetime
from pathlib import Path

import timm
import torch
import torch.nn.functional as F

from evim.models import build_model
from evim.models.efficientvim import EfficientViM


def _nparams(model: torch.nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())


def inspect_course_model() -> list[str]:
    """Trace stage/hidden-state shapes of course M1 and return log lines."""
    lines: list[str] = []
    model = build_model(
        "efficientvim_m1", num_classes=100, stem_strides=(2, 2)
    ).eval()
    x_img = torch.randn(2, 3, 32, 32)
    lines.append(
        "course M1 config: embed_dim=[128,192,320], depths=[2,2,2], "
        f"state_dim=[49,25,9], stem_strides={model.stem_strides}"
    )
    with torch.no_grad():
        x = model.patch_embed(x_img)
        lines.append(
            f"input: {tuple(x_img.shape)} -> patch_embed: {tuple(x.shape)}"
        )
        z_manual = torch.zeros((x.shape[0], model.num_classes))
        weights = model.weights.softmax(-1)
        for i, stage in enumerate(model.stages):
            x_next, x_out, h = stage(x)
            h_norm = model.norm[i](h)
            h_pool = F.adaptive_avg_pool1d(h_norm, 1).flatten(1)
            z_manual = z_manual + weights[i] * model.heads[i](h_pool)
            lines.append(
                f"stage{i}: input={tuple(x.shape)}, "
                f"x_out(pre-downsample)={tuple(x_out.shape)}, "
                f"x_next(post-downsample)={tuple(x_next.shape)}, "
                f"h(last block hidden)={tuple(h.shape)} "
                f"[last dim=state_dim, NOT spatial size], "
                f"after LN1D+GAP1d={tuple(h_pool.shape)}"
            )
            x = x_next
        final_pool = F.adaptive_avg_pool2d(model.norm[3](x), 1).flatten(1)
        z_manual = z_manual + weights[3] * model.heads[3](final_pool)
        logits = model(x_img)

    assert torch.allclose(z_manual, logits, atol=1e-5)
    lines.append(
        f"head4 input: final x={tuple(x.shape)} -> LN2D+GAP2d="
        f"{tuple(final_pool.shape)}"
    )
    lines.append(
        f"final logits shape: {tuple(logits.shape)} (num_classes=100); "
        "manual 4-head fusion matches model.forward (atol=1e-5)"
    )
    lines.append(
        f"course M1 params (stem=(2,2), classes=100): {_nparams(model)}"
    )
    return lines


def compare_official(official_dir: Path) -> list[str]:
    """Import official EfficientViM.py (stubbing missing fvcore for import)."""
    import sys
    import types

    lines: list[str] = []
    pkg_dir = official_dir / "official_pkg"
    pkg_dir.mkdir(parents=True, exist_ok=True)
    (pkg_dir / "__init__.py").write_text("", encoding="utf-8")
    for name in ("EfficientViM.py", "utils.py"):
        (pkg_dir / name).write_bytes((official_dir / name).read_bytes())

    if "fvcore.nn" not in sys.modules:
        fv = types.ModuleType("fvcore")
        fv_nn = types.ModuleType("fvcore.nn")
        fv_nn.flop_count = None  # type: ignore[attr-defined]
        fv.nn = fv_nn  # type: ignore[attr-defined]
        sys.modules["fvcore"] = fv
        sys.modules["fvcore.nn"] = fv_nn
        lines.append(
            "note: fvcore not installed; stubbed empty fvcore.nn.flop_count "
            "ONLY to import official module for param/state_dict audit "
            "(no FLOPs computed via fvcore)."
        )

    sys.path.insert(0, str(official_dir))
    import importlib

    off_mod = importlib.import_module("official_pkg.EfficientViM")
    off1000 = off_mod.EfficientViM_M1(num_classes=1000)
    loc1000 = EfficientViM(
        num_classes=1000,
        embed_dim=[128, 192, 320],
        depths=[2, 2, 2],
        state_dim=[49, 25, 9],
        stem_strides=(2, 2, 2, 2),
    )
    off_sd, loc_sd = off1000.state_dict(), loc1000.state_dict()
    key_diff = set(off_sd) ^ set(loc_sd)
    shape_diff = [
        k
        for k in (set(off_sd) & set(loc_sd))
        if off_sd[k].shape != loc_sd[k].shape
    ]
    lines.append(
        f"official M1(1000 classes) params={_nparams(off1000)}; "
        f"local stem(2,2,2,2) params={_nparams(loc1000)}"
    )
    lines.append(
        f"state_dict comparison: keys={len(off_sd)}, "
        f"key_diffs={len(key_diff)}, shape_mismatches={len(shape_diff)}"
    )
    off100 = off_mod.EfficientViM_M1(num_classes=100)
    lines.append(
        f"official M1(100 classes, official stem) params={_nparams(off100)}"
    )
    assert not key_diff and not shape_diff
    return lines


def main(argv: list[str] | None = None) -> None:
    """Run minimal forward audit and write UTF-8 log."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--log", default="results/logs/minimal_forward.log")
    parser.add_argument("--official-dir", default=None)
    args = parser.parse_args(argv)

    lines = [
        f"generated_at: {datetime.now().isoformat(timespec='seconds')}",
        f"python: {platform.python_version()}",
        f"torch: {torch.__version__}",
        f"cuda_available: {torch.cuda.is_available()}",
        f"timm: {timm.__version__}",
        "=== course M1 minimal forward ===",
        *inspect_course_model(),
    ]
    if args.official_dir:
        lines += [
            "=== official vs local state_dict audit ===",
            *compare_official(Path(args.official_dir)),
        ]
    text = "\n".join(lines) + "\n"
    out = Path(args.log)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
