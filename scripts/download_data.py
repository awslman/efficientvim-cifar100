"""下载 CIFAR-100 到 data/raw。"""

import argparse
from pathlib import Path

from torchvision import datasets


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", default="data/raw")
    args = parser.parse_args()
    root = Path(args.root)
    datasets.CIFAR100(root, train=True, download=True)
    datasets.CIFAR100(root, train=False, download=True)
    print(f"CIFAR-100 ready at {root}")


if __name__ == "__main__":
    main()
