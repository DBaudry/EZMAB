"""Explicit assumptions on observations; independent of the reward generator."""

from dataclasses import dataclass

import numpy as np

from .._validation import finite_float


@dataclass(frozen=True)
class BoundedSupport:
    """Known support, [0, 1] by default."""

    lower: float = 0.0
    upper: float = 1.0

    def __post_init__(self):
        lo, hi = finite_float(self.lower, "lower"), finite_float(self.upper, "upper")
        if lo >= hi:
            raise ValueError("lower must be less than upper")

    def validate(self, reward: float) -> None:
        if not self.lower <= reward <= self.upper:
            raise ValueError(f"reward must lie in [{self.lower}, {self.upper}]")


@dataclass(frozen=True)
class UpperBoundedSupport:
    """Known finite upper bound with no finite lower bound."""

    upper: float = 1.0

    def __post_init__(self):
        finite_float(self.upper, "upper")

    @property
    def lower(self):
        return -np.inf

    def validate(self, reward):
        if not np.isfinite(reward) or reward > self.upper:
            raise ValueError(f"reward must be finite and at most {self.upper}")


@dataclass(frozen=True)
class PowerMoment:
    """Assume E|X|**power <= bound (or the centered counterpart).

    Centered constraints are used by the centered h-NPTS/h-MED variants.
    Uncentered constraints specify an actual class of reward distributions.
    """

    bound: float = 1.0
    power: float = 2.0
    centered: bool = False

    def __post_init__(self):
        if finite_float(self.bound, "bound") <= 0:
            raise ValueError("moment bound must be positive")
        if finite_float(self.power, "power") <= 1:
            raise ValueError("power must exceed one")

    def h(self, values):
        return np.abs(values) ** self.power

    def inverse(self, value):
        return np.asarray(value) ** (1 / self.power)
