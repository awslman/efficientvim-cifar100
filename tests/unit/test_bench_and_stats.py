"""统一汇总、统计口径与 bench CLI 测试。"""

import csv
import json
from pathlib import Path

import pytest

from evim import bench as bench_mod
from evim.experiments import MAIN_MATRIX
from evim.stats import mean_std, paired_diff


def test_mean_std_uses_ddof1_and_paired_diff() -> None:
    m, s = mean_std([1.0, 2.0, 3.0])
    assert m == 2.0 and s == pytest.approx(1.0)
    m1, s1 = mean_std([5.0])
    assert m1 == 5.0 and s1 == 0.0
    with pytest.raises(ValueError):
        mean_std([])

    d = paired_diff([0.6, 0.61, 0.62], [0.5, 0.5, 0.6])
    assert d["n"] == 3
    assert d["mean_diff"] == pytest.approx(0.23 / 3.0)
    with pytest.raises(ValueError):
        paired_diff([0.5], [0.5, 0.6])


def test_bench_cli_single_and_all(monkeypatch, tmp_path: Path) -> None:
    fake = {"params_M": 1.0, "flops_M": 2.0}
    monkeypatch.setattr(bench_mod, "run_benchmark", lambda *a, **k: dict(fake))
    out1 = tmp_path / "single.json"
    bench_mod.main(
        [
            "--config",
            "configs/cifar100_efficientvim_m1.yaml",
            "--out",
            str(out1),
            "--iters",
            "3",
        ]
    )
    assert out1.exists()

    out2 = tmp_path / "all.json"
    bench_mod.main(
        [
            "--all",
            "--out",
            str(out2),
            "--runs-root",
            str(tmp_path / "runs"),
            "--iters",
            "3",
        ]
    )
    data = json.loads(out2.read_text(encoding="utf-8"))
    assert set(data) == {s.key for s in MAIN_MATRIX}


def _fake_metrics_tree(root: Path) -> None:
    for i, spec in enumerate(MAIN_MATRIX):
        for s in spec.seeds:
            d = root / spec.key / f"seed{s}"
            d.mkdir(parents=True)
            (d / "metrics.json").write_text(
                json.dumps(
                    {
                        "history": [{"epoch": 0, "peak_mem_MiB": 500 + i}],
                        "summary": {
                            "best_val_acc": 0.60 + 0.01 * i + 0.001 * s,
                            "total_s": 1800 + 60 * s,
                            "mean_epoch_s": 20.0,
                        },
                    }
                ),
                encoding="utf-8",
            )
            (d / "test_metrics.json").write_text(
                json.dumps({"test_acc": 0.60 + 0.01 * i + 0.001 * s}),
                encoding="utf-8",
            )
            (d / "config.yaml").write_text(
                f"lr: 0.001\nmodel: {spec.key}\n", encoding="utf-8"
            )


def _load_summary():
    import importlib.util

    script_path = (
        Path(__file__).resolve().parents[2] / "scripts" / "summary.py"
    )
    spec = importlib.util.spec_from_file_location("sum_mod", script_path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_summary_from_metrics_only(tmp_path: Path) -> None:
    summary_script = _load_summary()
    m_dir = tmp_path / "metrics"
    _fake_metrics_tree(m_dir)
    out_dir = tmp_path / "tables"
    summary = summary_script.build_tables(
        m_dir, out_dir, bench_path=tmp_path / "no_bench.json"
    )
    assert summary["efficiency_table_written"] is False
    md = (out_dir / "main.md").read_text(encoding="utf-8")
    assert "**" not in md and "ddof=1" in md
    assert "EfficientViM-M1" in md
    assert (out_dir / "paired_diffs.md").exists()
    rows = list(csv.reader((out_dir / "main.csv").open(encoding="utf-8")))
    assert len(rows) == 7  # header + 6 main configs
