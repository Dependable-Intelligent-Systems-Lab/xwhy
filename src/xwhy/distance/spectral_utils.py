"""Spectral vector normalization and empirical CDF distance utilities.

Adapted from ``fun.py`` in the ``graph-distance-for-complex-networks``
repository (https://github.com/msarrias/graph-distance-for-complex-networks).
Verify and preserve the upstream repository's license terms when distributing
or publishing derived code.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Sequence

import numpy as np


def normalize_eigenv(eigenvc: Sequence[float] | np.ndarray) -> np.ndarray:
    """Min-max normalizes an eigenvector or numeric 1-D sequence to ``[0, 1]``.

    Args:
        eigenvc: Input 1-D sequence or NumPy array of numeric values.

    Returns:
        A 1-D ``np.ndarray`` of dtype ``float64`` scaled to ``[0.0, 1.0]``.
        Returns a zero array of the same shape if all values are equal or
        empty.

    """
    arr = np.asarray(eigenvc, dtype=np.float64).ravel()
    if arr.size == 0:
        return np.zeros(0, dtype=np.float64)

    min_val = float(np.min(arr))
    max_val = float(np.max(arr))
    denom = max_val - min_val

    if not np.isfinite(denom) or denom <= 1e-12:
        return np.zeros_like(arr, dtype=np.float64)

    return (arr - min_val) / denom


def cdf_dist(
    vri: Sequence[float] | np.ndarray,
    vrj: Sequence[float] | np.ndarray,
) -> float:
    """Compute the empirical CDF distance (L1 area between ECDFs) of two vectors.

    Args:
        vri: First 1-D numeric sequence or array.
        vrj: Second 1-D numeric sequence or array.

    Returns:
        Non-negative empirical CDF distance as a ``float``.

    """
    arr_i = np.asarray(vri, dtype=np.float64).ravel()
    arr_j = np.asarray(vrj, dtype=np.float64).ravel()

    if arr_i.size == 0 or arr_j.size == 0:
        return 0.0

    unique_vals = sorted(set(arr_i.tolist()) | set(arr_j.tolist()))
    if len(unique_vals) <= 1:
        return 0.0

    counter_i = Counter(arr_i.tolist())
    counter_j = Counter(arr_j.tolist())

    count_i = counter_i.get(unique_vals[0], 0)
    count_j = counter_j.get(unique_vals[0], 0)

    n_i = float(arr_i.size)
    n_j = float(arr_j.size)
    cdf_distance = 0.0

    for idx in range(len(unique_vals) - 1):
        width = float(unique_vals[idx + 1] - unique_vals[idx])
        height = abs((count_i / n_i) - (count_j / n_j))
        cdf_distance += width * height

        next_val = unique_vals[idx + 1]
        count_i += counter_i.get(next_val, 0)
        count_j += counter_j.get(next_val, 0)

    return float(cdf_distance)
