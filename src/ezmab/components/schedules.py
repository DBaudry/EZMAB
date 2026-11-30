"""Small, inspectable exploration and learning-rate schedules."""

from dataclasses import dataclass

import numpy as np

from .._validation import finite_float


@dataclass(frozen=True)
class LogExploration:
    loglog: float = 0.0

    def __post_init__(self):
        if finite_float(self.loglog, "loglog") < 0:
            raise ValueError("loglog must be nonnegative")

    def __call__(self, time: int) -> float:
        logt = np.log(max(2, time))
        return float(logt + self.loglog * np.log(max(1, logt)))


@dataclass(frozen=True)
class PowerDecay:
    initial: float = 0.1
    power: float = 0.5

    def __post_init__(self):
        if finite_float(self.initial, "initial") < 0 or finite_float(self.power, "power") < 0:
            raise ValueError("initial and power must be nonnegative")

    def __call__(self, time: int) -> float:
        return self.initial / max(1, time) ** self.power


@dataclass(frozen=True)
class LogPower:
    """offset + multiplier * log(1+t)**power (bonuses or memory budgets)."""

    power: float = .5
    multiplier: float = 1.
    offset: float = 0.

    def __post_init__(self):
        for name in ("power", "multiplier", "offset"):
            if finite_float(getattr(self, name), name) < 0:
                raise ValueError(f"{name} must be nonnegative")

    def __call__(self, time):
        return float(self.offset + self.multiplier * np.log1p(max(0, time)) ** self.power)
