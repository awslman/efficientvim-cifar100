"""实验矩阵单一事实来源（供训练、评估、测速、汇总脚本共同引用）。"""

from dataclasses import dataclass

DEFAULT_SEEDS: tuple[int, ...] = (0, 1, 2)
LR_SEARCH_CANDIDATES: tuple[float, ...] = (3e-4, 1e-3, 2e-3)


@dataclass(frozen=True)
class ExperimentSpec:
    """One named experiment configuration and its random seeds.

    Attributes:
        key: Short result group name (directory/table identifier).
        config_path: Repository-root-relative YAML config path.
        seeds: Random seeds for multi-seed runs.
    """

    key: str
    config_path: str
    seeds: tuple[int, ...] = DEFAULT_SEEDS


MAIN_MATRIX: tuple[ExperimentSpec, ...] = (
    ExperimentSpec("resnet18", "configs/cifar100_resnet18.yaml"),
    ExperimentSpec("resnet18_w65", "configs/cifar100_resnet18_w65.yaml"),
    ExperimentSpec("evim_m1", "configs/cifar100_efficientvim_m1.yaml"),
    ExperimentSpec(
        "evim_m1_ablate_hsm", "configs/cifar100_evim_ablate_hsm.yaml"
    ),
    ExperimentSpec("mobilenetv3", "configs/cifar100_mobilenetv3.yaml"),
    ExperimentSpec(
        "mobilenetv3_large", "configs/cifar100_mobilenetv3_large.yaml"
    ),
)

# 主方法 v1 学习率敏感性探针（仅 seed 0，val 选择）
EVIM_LR_PROBE_MATRIX: tuple[ExperimentSpec, ...] = (
    ExperimentSpec("evim_m1_lr3e4", "configs/cifar100_evim_lr3e4.yaml", (0,)),
    ExperimentSpec("evim_m1_lr2e3", "configs/cifar100_evim_lr2e3.yaml", (0,)),
)

# ISS-09 增强方案：基线与 Evim 同等 lr 搜索预算的 seed-0 val 探针配置
# （对应 YAML 文件在实验阶段生成，统一使用矩阵输出根目录隔离）
BASELINE_LR_PROBE_MODELS: tuple[str, ...] = ("resnet18", "mobilenetv3")
