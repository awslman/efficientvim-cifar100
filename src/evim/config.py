"""配置加载。"""

from pathlib import Path

import yaml


def load_config(path):
    """读取 YAML 配置。

    Args:
        path: 配置文件路径。

    Returns:
        配置字典。

    Raises:
        FileNotFoundError: 配置文件不存在。
    """
    config_path = Path(path)
    if not config_path.exists():
        raise FileNotFoundError(f"config not found: {path}")
    with config_path.open(encoding="utf-8") as handle:
        return yaml.safe_load(handle)
