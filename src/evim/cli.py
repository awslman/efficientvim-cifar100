"""命令行入口：train / evaluate（统一参数转发）。"""

import argparse
from typing import Any

from evim import evaluate as evaluate_module
from evim import train as train_module


def _forward_argv(
    args: argparse.Namespace, fields: list[tuple[str, str, bool]]
) -> list[str]:
    """Build forwarded CLI argv from namespace fields.

    Args:
        args: Parsed subcommand namespace.
        fields: Triples of ``(attr_name, flag, is_flag_bool)``.

    Returns:
        Flattened argument list for the target module ``main``.
    """
    argv: list[str] = []
    for attr, flag, is_bool in fields:
        value: Any = getattr(args, attr)
        if value is None:
            continue
        if is_bool:
            if value:
                argv.append(flag)
        elif value is True:
            argv.append(flag)
        else:
            argv.extend([flag, str(value)])
    return argv


def main(argv: list[str] | None = None) -> None:
    """Dispatch train / evaluate subcommands."""
    parser = argparse.ArgumentParser(prog="evim")
    subparsers = parser.add_subparsers(dest="command", required=True)

    train_parser = subparsers.add_parser("train")
    train_parser.add_argument("--config", required=True)
    train_parser.add_argument("--seed", type=int, default=None)
    train_parser.add_argument("--epochs", type=int, default=None)
    train_parser.add_argument("--output-dir", default=None)
    train_parser.add_argument("--resume", nargs="?", const=True, default=None)

    eval_parser = subparsers.add_parser("evaluate")
    eval_parser.add_argument("--config", required=True)
    eval_parser.add_argument("--seed", type=int, default=None)
    eval_parser.add_argument("--checkpoint", default=None)
    eval_parser.add_argument("--frozen-commit", required=True)
    eval_parser.add_argument("--allow-dirty", action="store_true")
    eval_parser.add_argument("--overwrite", action="store_true")

    args = parser.parse_args(argv)
    if args.command == "train":
        fields = [
            ("config", "--config", False),
            ("seed", "--seed", False),
            ("epochs", "--epochs", False),
            ("output_dir", "--output-dir", False),
            ("resume", "--resume", False),
        ]
        train_module.main(_forward_argv(args, fields))
    else:
        fields = [
            ("config", "--config", False),
            ("seed", "--seed", False),
            ("checkpoint", "--checkpoint", False),
            ("frozen_commit", "--frozen-commit", False),
            ("allow_dirty", "--allow-dirty", True),
            ("overwrite", "--overwrite", True),
        ]
        evaluate_module.main(_forward_argv(args, fields))


if __name__ == "__main__":
    main()
