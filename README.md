# EfficientViM CIFAR-100 课程复现

《深度学习》课程项目 1：在 CIFAR-100（32×32）上复现 EfficientViM 的核心结构思想，
并与 ResNet-18、MobileNetV3-Small 做精度—成本对比。

## 安装

```bash
python -m venv .venv
.venv/Scripts/pip install -e ".[dev]"
```

本机网络较慢时可用 `scripts/setup_env.py` 从 pip 缓存还原（见 docs/p1-project-plan.md）。

## 数据

```bash
python scripts/download_data.py --root data/raw
python scripts/make_splits.py --seed 0
```

## 训练

```bash
python -m evim.cli train --config configs/cifar100_efficientvim_m1.yaml --seed 0
```

## 评估与效率

```bash
python -m evim.cli evaluate --config configs/cifar100_efficientvim_m1.yaml --seed 0
python scripts/bench.py --config configs/cifar100_efficientvim_m1.yaml
```

## 目录

- `src/evim/`：模型、数据、训练、评估、效率测量
- `configs/`：每个模型/实验一份 YAML
- `tests/`：单元与集成测试
- `docs/`：实验计划、设置差异表、实验记录
