"""EfficientViM 学习率搜索（seed 0，按 val 选择，不动 test）。"""

from evim.config import load_config
from evim.train import run_training

CONFIGS = [
    "configs/cifar100_evim_lr3e4.yaml",
    "configs/cifar100_evim_lr2e3.yaml",
]


def main():
    for path in CONFIGS:
        config = load_config(path)
        print(f"开始 {path} lr={config['lr']}", flush=True)
        run_training(config)
        print(f"完成 {path}", flush=True)
    print("lr 搜索结束", flush=True)


if __name__ == "__main__":
    main()
