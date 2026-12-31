"""串行训练全部实验，进度打印到控制台（前台窗口可见）。"""

import argparse
import time
from pathlib import Path

from evim.config import load_config
from evim.train import run_training

EXPERIMENTS = [
    ("configs/cifar100_resnet18.yaml", [0, 1, 2]),
    ("configs/cifar100_mobilenetv3.yaml", [0, 1, 2]),
    ("configs/cifar100_efficientvim_m1.yaml", [0, 1, 2]),
    ("configs/cifar100_resnet18_w65.yaml", [0, 1, 2]),
    ("configs/cifar100_evim_ablate_hsm.yaml", [0, 1, 2]),
    # E5：等容量对照（MobileNetV3-Large ≈ 4.33M），主矩阵跑完后自动补跑
    ("configs/cifar100_mobilenetv3_large.yaml", [0, 1, 2]),
]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--skip-done", action="store_true")
    parser.add_argument("--only", default=None)
    args = parser.parse_args()

    total = sum(len(seeds) for _, seeds in EXPERIMENTS)
    index = 0
    for config_path, seeds in EXPERIMENTS:
        if args.only and args.only not in config_path:
            continue
        for seed in seeds:
            index += 1
            config = load_config(config_path)
            config["seed"] = seed
            run_dir = Path(config["output_dir"]) / f"seed{seed}"
            done = (run_dir / "metrics.json").exists()
            if args.skip_done and done:
                print(
                    f"[{index}/{total}] 跳过 {config_path} seed={seed}",
                    flush=True,
                )
                continue
            print(
                f"[{index}/{total}] 开始 {config_path} seed={seed} "
                f"({time.strftime('%H:%M:%S')})",
                flush=True,
            )
            run_training(config)
            print(
                f"[{index}/{total}] 完成 {config_path} seed={seed} "
                f"({time.strftime('%H:%M:%S')})",
                flush=True,
            )
    print("全部训练结束", flush=True)


if __name__ == "__main__":
    main()
