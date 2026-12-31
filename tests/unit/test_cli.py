"""CLI 子命令参数转发测试。"""

import pytest

import evim.cli as cli
from evim import evaluate as evaluate_mod
from evim import train as train_mod


def test_cli_forwards_train_args(monkeypatch: pytest.MonkeyPatch) -> None:
    captured: list[list[str]] = []
    monkeypatch.setattr(train_mod, "main", lambda argv: captured.append(argv))
    cli.main(
        [
            "train",
            "--config",
            "configs/x.yaml",
            "--seed",
            "2",
            "--resume",
        ]
    )
    assert captured == [
        [
            "--config",
            "configs/x.yaml",
            "--seed",
            "2",
            "--resume",
        ]
    ]


def test_cli_forwards_evaluate_flags(monkeypatch: pytest.MonkeyPatch) -> None:
    captured: list[list[str]] = []
    monkeypatch.setattr(
        evaluate_mod, "main", lambda argv: captured.append(argv)
    )
    cli.main(
        [
            "evaluate",
            "--config",
            "c.yaml",
            "--frozen-commit",
            "abc1234",
            "--allow-dirty",
            "--overwrite",
        ]
    )
    assert captured == [
        [
            "--config",
            "c.yaml",
            "--frozen-commit",
            "abc1234",
            "--allow-dirty",
            "--overwrite",
        ]
    ]


def test_cli_requires_valid_subcommand() -> None:
    with pytest.raises(SystemExit):
        cli.main(["unknown"])
