"""scripts/analyze_errors.py 在无数据 tar / 无本地权重时的离线重算测试。"""

import importlib.util
import shutil
from pathlib import Path

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]


def _load_analyze_mod():
    spec = importlib.util.spec_from_file_location(
        "analyze_errors_mod", REPO_ROOT / "scripts" / "analyze_errors.py"
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_offline_tables_match_committed(tmp_path: Path) -> None:
    mod = _load_analyze_mod()
    out_tables = tmp_path / "tables"
    out_figs = tmp_path / "figs"
    summary = mod.run_analysis(
        metrics_dir=REPO_ROOT / "results" / "metrics",
        runs_root=tmp_path / "no_runs_root",
        tar_path=tmp_path / "no_dataset.tar.gz",
        out_tables=out_tables,
        out_figs=out_figs,
    )
    assert summary["inconsistencies"] == []
    for name in ("per_class.md", "top_confusions.md", "superclass_acc.md"):
        assert (out_tables / name).read_bytes() == (
            REPO_ROOT / "results" / "tables" / name
        ).read_bytes()
    assert (out_tables / "error_analysis.json").exists()
    assert (out_figs / "confusion_evim.png").stat().st_size > 0
    assert (out_figs / "confusion_evim_top20.png").stat().st_size > 0
    # 离线缺输入时不重绘原图网格，也不报错
    assert not (out_figs / "failure_cases.png").exists()


def test_offline_preserves_committed_json_zero_diff(tmp_path: Path) -> None:
    mod = _load_analyze_mod()
    out_tables = tmp_path / "tables"
    out_tables.mkdir()
    committed_json = REPO_ROOT / "results" / "tables" / "error_analysis.json"
    shutil.copyfile(committed_json, out_tables / "error_analysis.json")
    mod.run_analysis(
        metrics_dir=REPO_ROOT / "results" / "metrics",
        runs_root=tmp_path / "no_runs_root",
        tar_path=tmp_path / "no_dataset.tar.gz",
        out_tables=out_tables,
        out_figs=tmp_path / "figs",
    )
    assert (out_tables / "error_analysis.json").read_bytes() == (
        committed_json.read_bytes()
    )


def test_load_label_names_fallback_and_tar_agree() -> None:
    mod = _load_analyze_mod()
    jf, jf2c, jc = mod.load_label_names(
        REPO_ROOT / "definitely_missing_dataset.tar.gz"
    )
    assert len(jf) == 100 and len(jc) == 20
    assert jf2c.shape == (100,) and jf2c.dtype == np.int64
    tar_path = REPO_ROOT / "data" / "raw" / "cifar-100-python.tar.gz"
    if tar_path.exists():
        tf, tf2c, tc = mod.load_label_names(tar_path)
        assert jf == tf and jc == tc
        assert np.array_equal(jf2c, tf2c)


def test_strict_samples_raises_without_inputs(tmp_path: Path) -> None:
    mod = _load_analyze_mod()
    with pytest.raises(FileNotFoundError):
        mod.run_analysis(
            metrics_dir=REPO_ROOT / "results" / "metrics",
            runs_root=tmp_path / "no_runs_root",
            tar_path=tmp_path / "no_dataset.tar.gz",
            out_tables=tmp_path / "t",
            out_figs=tmp_path / "f",
            strict_samples=True,
        )
