"""Interface implemented by independent-arm reward distributions."""

from typing import Protocol

import numpy as np
from numpy.typing import NDArray


class RewardDistribution(Protocol):
    @property
    def mean(self) -> float: ...

    @property
    def variance(self) -> float: ...

    @property
    def support(self) -> tuple[float, float]: ...

    def sample(
        self, rng: np.random.Generator, size: int | None = None
    ) -> float | NDArray[np.float64]: ...
