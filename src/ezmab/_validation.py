"""Shared validation for scalar parameters and arm indices."""

import math
import operator

import numpy as np


def _index(value: int, name: str) -> int:
    if isinstance(value, (bool, np.bool_)):
        raise TypeError(f"{name} must be an integer, not a boolean")
    try:
        return operator.index(value)
    except TypeError:
        raise TypeError(f"{name} must be an integer") from None


def integer(value: int, name: str, *, minimum: int = 0) -> int:
    result = _index(value, name)
    if result < minimum:
        raise ValueError(f"{name} must be at least {minimum}")
    return result


def arm_index(value: int, n_arms: int) -> int:
    result = _index(value, "arm")
    if not 0 <= result < n_arms:
        raise IndexError(f"arm must be between 0 and {n_arms - 1}")
    return result


def finite_float(value: float, name: str) -> float:
    result = float(value)
    if not math.isfinite(result):
        raise ValueError(f"{name} must be finite")
    return result
