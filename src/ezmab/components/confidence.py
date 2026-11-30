"""Confidence bounds interchangeable between index policies."""

from dataclasses import dataclass
from typing import Protocol

import numpy as np

from .._validation import finite_float
from .divergences import GaussianKL


class ConfidenceBound(Protocol):
    def __call__(self, mean: float, count: int, budget: float) -> float: ...


@dataclass(frozen=True)
class GaussianConfidence:
    """Known sub-Gaussian variance proxy; unit variance by default."""

    variance: float = 1.0

    def __post_init__(self):
        if finite_float(self.variance, "variance") <= 0:
            raise ValueError("variance must be positive")

    def __call__(self, mean, count, budget):
        return float(mean + np.sqrt(2 * self.variance * budget / count))


def invert_divergence(mean, level, divergence, *, upper=np.inf):
    """Largest mean whose divergence is at most level; monotone upper branch."""
    if level <= 0:
        return float(mean)
    lo, hi = float(mean), float(upper)
    if np.isinf(hi):
        hi = max(1.0, lo + 1.0)
        for _ in range(1024):
            if divergence(hi) > level:
                break
            hi = lo + 2 * (hi - lo)
        else:
            raise RuntimeError("could not bracket the confidence bound")
    if divergence(hi) <= level:
        return hi
    for _ in range(60):
        mid = (lo + hi) / 2
        if divergence(mid) <= level:
            lo = mid
        else:
            hi = mid
    return lo


@dataclass(frozen=True)
class KLConfidence:
    divergence: object = GaussianKL()
    upper: float | None = None

    def __call__(self, mean, count, budget):
        d = self.divergence
        if isinstance(d, GaussianKL):
            bound = mean + np.sqrt(2 * d.variance * budget / count)
            return min(bound, self.upper if self.upper is not None else d.upper)
        return invert_divergence(mean, budget / count, lambda target: d(mean, target),
                                 upper=self.upper if self.upper is not None else getattr(d, "upper", np.inf))
