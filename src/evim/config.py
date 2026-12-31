"""配置加载、字段白名单与范围校验。"""

from pathlib import Path
from typing import Any

import yaml

REQUIRED_KEYS: tuple[str, ...] = (
    "model",
    "num_classes",
    "data_root",
    "split_file",
    "stats_file",
    "epochs",
    "batch_size",
    "lr",
    "weight_decay",
    "seed",
    "output_dir",
)

OPTIONAL_KEYS: frozenset[str] = frozenset(
    {
        "stem_strides",
        "width",
        "warmup_epochs",
        "label_smoothing",
        "amp",
        "num_workers",
        "ablate_hsm",
        "input_size",
        "resume",
    }
)

DEFAULTS: dict[str, Any] = {
    "warmup_epochs": 5,
    "label_smoothing": 0.1,
    "amp": False,
    "num_workers": 0,
}

_PATH_KEYS: tuple[str, ...] = (
    "data_root",
    "split_file",
    "stats_file",
    "output_dir",
)


def _is_number(value: object) -> bool:
    return isinstance(value, int | float) and not isinstance(value, bool)


def _is_int(value: object) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def validate_config(
    config: dict[str, Any],
    overrides: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Validate a config dict and return a normalized copy with defaults.

    Args:
        config: Raw configuration mapping.
        overrides: Optional key-value overrides (``None`` values ignored).

    Returns:
        A new plain-dict configuration with defaults filled in.

    Raises:
        ValueError: On unknown keys, missing required keys, or invalid
            types/ranges. Unknown keys are listed explicitly in the message.
    """
    if not isinstance(config, dict):
        raise ValueError(
            f"config must be a mapping, got {type(config).__name__}"
        )
    merged: dict[str, Any] = dict(config)
    if overrides:
        merged.update({k: v for k, v in overrides.items() if v is not None})

    allowed = set(REQUIRED_KEYS) | OPTIONAL_KEYS
    unknown = sorted(set(merged) - allowed)
    if unknown:
        raise ValueError(f"unknown config keys (check for typos): {unknown}")
    missing = [k for k in REQUIRED_KEYS if k not in merged]
    if missing:
        raise ValueError(f"missing required config keys: {missing}")

    out = dict(DEFAULTS)
    out.update(merged)

    for key in _PATH_KEYS:
        if isinstance(out[key], Path):
            out[key] = str(out[key])
        if not isinstance(out[key], str) or not out[key]:
            raise ValueError(f"{key} must be a non-empty path string")

    if not isinstance(out["model"], str) or not out["model"]:
        raise ValueError("model must be a non-empty string")

    int_ranges = {
        "num_classes": 2,
        "epochs": 1,
        "batch_size": 1,
        "seed": 0,
        "num_workers": 0,
        "warmup_epochs": 0,
    }
    for key, minimum in int_ranges.items():
        if not _is_int(out[key]) or out[key] < minimum:
            raise ValueError(f"{key} must be an integer >= {minimum}")

    if not _is_number(out["lr"]) or out["lr"] <= 0:
        raise ValueError("lr must be a number > 0")
    if not _is_number(out["weight_decay"]) or out["weight_decay"] < 0:
        raise ValueError("weight_decay must be a number >= 0")
    if not _is_number(out["label_smoothing"]) or not (
        0 <= out["label_smoothing"] < 1
    ):
        raise ValueError("label_smoothing must satisfy 0 <= value < 1")

    for flag_key in ("amp", "ablate_hsm"):
        if flag_key in out and not isinstance(out[flag_key], bool):
            raise ValueError(f"{flag_key} must be a boolean")

    if "resume" in out and not isinstance(out["resume"], bool | str):
        raise ValueError("resume must be a boolean or checkpoint path string")

    if "stem_strides" in out:
        strides = out["stem_strides"]
        if (
            not isinstance(strides, list | tuple)
            or not all(_is_int(s) for s in strides)
            or tuple(strides) not in {(2, 2), (2, 2, 2, 2)}
        ):
            raise ValueError("stem_strides must be [2, 2] or [2, 2, 2, 2]")
        out["stem_strides"] = [int(s) for s in strides]

    if "width" in out and (not _is_number(out["width"]) or out["width"] <= 0):
        raise ValueError("width must be a number > 0")

    return out


def load_config(
    path: str | Path, overrides: dict[str, Any] | None = None
) -> dict[str, Any]:
    """Read and validate a YAML configuration file.

    Args:
        path: YAML configuration file path.
        overrides: Optional CLI/programmatic overrides (``None`` ignored).

    Returns:
        Validated configuration dictionary.

    Raises:
        FileNotFoundError: Configuration file does not exist.
        ValueError: YAML root is not a mapping or validation fails.
    """
    config_path = Path(path)
    if not config_path.exists():
        raise FileNotFoundError(f"config not found: {path}")
    with config_path.open(encoding="utf-8") as handle:
        data = yaml.safe_load(handle)
    if not isinstance(data, dict):
        raise ValueError(f"config root must be a mapping: {config_path}")
    return validate_config(data, overrides)
