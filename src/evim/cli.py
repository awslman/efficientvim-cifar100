"""命令行入口：train / evaluate / bench。"""

import argparse

from evim import evaluate as evaluate_module
from evim import train as train_module


def main(argv=None):
    """分发子命令。"""
    parser = argparse.ArgumentParser(prog="evim")
    subparsers = parser.add_subparsers(dest="command", required=True)

    train_parser = subparsers.add_parser("train")
    train_parser.add_argument("--config", required=True)
    train_parser.add_argument("--seed", type=int, default=None)
    train_parser.add_argument("--epochs", type=int, default=None)
    train_parser.add_argument("--output-dir", default=None)

    eval_parser = subparsers.add_parser("evaluate")
    eval_parser.add_argument("--config", required=True)
    eval_parser.add_argument("--seed", type=int, default=None)
    eval_parser.add_argument("--checkpoint", default=None)
    eval_parser.add_argument("--frozen-commit", required=True)

    args = parser.parse_args(argv)
    if args.command == "train":
        train_module.main(
            ["--config", args.config]
            + (["--seed", str(args.seed)] if args.seed is not None else [])
            + (
                ["--epochs", str(args.epochs)]
                if args.epochs is not None
                else []
            )
            + (["--output-dir", args.output_dir] if args.output_dir else [])
        )
    else:
        evaluate_module.main(
            ["--config", args.config]
            + (["--seed", str(args.seed)] if args.seed is not None else [])
            + (["--checkpoint", args.checkpoint] if args.checkpoint else [])
            + ["--frozen-commit", args.frozen_commit]
        )


if __name__ == "__main__":
    main()
