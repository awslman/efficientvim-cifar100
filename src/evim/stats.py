"""统一统计口径：样本标准差 (ddof=1) 与配对种子差值分析。"""

from collections.abc import Sequence

import numpy as np


def mean_std(
    values: Sequence[float] | np.ndarray, ddof: int = 1
) -> tuple[float, float]:
    """Compute sample mean and sample standard deviation (default ddof=1).

    Args:
        values: Non-empty sequence of numeric measurements.
        ddof: Delta degrees of freedom for standard deviation (default 1,
            i.e. sample std for n=3 seeds).

    Returns:
        ``(mean, std)`` as Python floats (``std=0.0`` for single sample).

    Raises:
        ValueError: If ``values`` is empty.
    """
    arr = np.asarray(list(values), dtype=float)
    if arr.size == 0:
        raise ValueError("mean_std requires at least one value")
    mean = float(np.mean(arr))
    std = float(np.std(arr, ddof=ddof)) if arr.size > 1 else 0.0
    return mean, std


def paired_diff(
    model_a: Sequence[float], model_b: Sequence[float]
) -> dict[str, object]:
    """Compute per-seed paired differences ``A - B`` and their statistics.

    Args:
        model_a: Metric values for model A aligned by seed index.
        model_b: Metric values for model B aligned by seed index.

    Returns:
        Dict with ``per_seed_diff`` list, ``mean_diff``, ``std_diff`` (ddof=1)
        and ``n`` seed count.

    Raises:
        ValueError: If inputs have mismatched lengths or fewer than 1 element.
    """
    a = list(model_a)
    b = list(model_b)
    if len(a) != len(b) or not a:
        raise ValueError("paired inputs must be non-empty and equal length")
    diffs = [x - y for x, y in zip(a, b, strict=True)]
    mean_d, std_d = mean_std(diffs, ddof=1)
    return {
        "per_seed_diff": diffs,
        "mean_diff": mean_d,
        "std_diff": std_d,
        "n": len(diffs),
    }
