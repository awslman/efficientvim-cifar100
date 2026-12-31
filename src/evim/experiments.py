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

# ISS-09 等预算探针的主配置 key（基于主配置派生，只改 lr/seed/输出目录）
LR_PROBE_MODEL_KEYS: tuple[str, ...] = ("evim_m1", "resnet18", "mobilenetv3")
