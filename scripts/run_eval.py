"""对全部 run 做测试集评估（每个 commit 一次）。

测试集只评一次：每个 run 的 checkpoint 只评估一次，结果写入 test_metrics.json。
"""

import subprocess

from evim import evaluate

CONFIGS = [
    ("resnet18", "configs/cifar100_resnet18.yaml"),
    ("resnet18_w65", "configs/cifar100_resnet18_w65.yaml"),
    ("evim_m1", "configs/cifar100_efficientvim_m1.yaml"),
    ("evim_m1_ablate_hsm", "configs/cifar100_evim_ablate_hsm.yaml"),
    ("mobilenetv3", "configs/cifar100_mobilenetv3.yaml"),
    ("mobilenetv3_large", "configs/cifar100_mobilenetv3_large.yaml"),
]


def main():
    commit = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()
    print("frozen commit:", commit, flush=True)
    for name, config_path in CONFIGS:
        for seed in (0, 1, 2):
            print(f"评估 {name} seed={seed}", flush=True)
            evaluate.main(
                [
                    "--config",
                    config_path,
                    "--seed",
                    str(seed),
                    "--frozen-commit",
                    commit,
                ]
            )
    print("全部测试评估完成", flush=True)


if __name__ == "__main__":
    main()
