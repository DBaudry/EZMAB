"""Gaussian reward distribution."""

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from .._validation import finite_float


@dataclass(frozen=True)
class Gaussian:
    """Normal rewards parameterized by mean and standard deviation."""

    mean: float
    std: float = 1.0

    def __post_init__(self) -> None:
        mean = finite_float(self.mean, "mean")
        std = finite_float(self.std, "std")
        if std <= 0:
            raise ValueError("std must be positive")
        object.__setattr__(self, "mean", mean)
        object.__setattr__(self, "std", std)

    @property
    def variance(self) -> float:
        return self.std**2

    @property
    def support(self) -> tuple[float, float]:
        return (-np.inf, np.inf)

    def sample(
        self, rng: np.random.Generator, size: int | None = None
    ) -> float | NDArray[np.float64]:
        return rng.normal(self.mean, self.std, size=size)
