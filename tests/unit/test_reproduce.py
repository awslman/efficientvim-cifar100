"""scripts/reproduce.py 冒烟与参数校验测试。"""

import importlib.util
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]


def _load_reproduce():
    spec = importlib.util.spec_from_file_location(
        "reproduce_mod", REPO_ROOT / "scripts" / "reproduce.py"
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_reproduce_smoke_function(tmp_path: Path) -> None:
    mod = _load_reproduce()
    run_dir = mod.run_smoke(tmp_path / "smoke_runs")
    assert (run_dir / "best.pt").exists()
    assert (run_dir / "test_metrics.json").exists()
    # 冒烟模式允许重复运行覆盖自己的产物（不触发默认防覆盖报错）
    mod.run_smoke(tmp_path / "smoke_runs")


def test_reproduce_full_requires_frozen_commit() -> None:
    mod = _load_reproduce()
    with pytest.raises(SystemExit, match="frozen-commit"):
        mod.main(["--mode", "full"])
