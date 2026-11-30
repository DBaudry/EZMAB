"""Bernoulli reward distribution."""

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from .._validation import finite_float


@dataclass(frozen=True)
class Bernoulli:
    """Rewards in {0, 1}, with success probability ``p``."""

    p: float

    def __post_init__(self) -> None:
        p = finite_float(self.p, "p")
        if not 0 <= p <= 1:
            raise ValueError("p must be between 0 and 1")
        object.__setattr__(self, "p", p)

    @property
    def mean(self) -> float:
        return self.p

    @property
    def variance(self) -> float:
        return self.p * (1 - self.p)

    @property
    def support(self) -> tuple[float, float]:
        return (0.0, 1.0)

    def sample(
        self, rng: np.random.Generator, size: int | None = None
    ) -> float | NDArray[np.float64]:
        if size is None:
            return float(rng.binomial(1, self.p))
        return rng.binomial(1, self.p, size=size).astype(float)
