"""Stationary, independent-arm stochastic bandits."""

from collections.abc import Iterable

import numpy as np
from numpy.typing import NDArray

from .._validation import arm_index, finite_float
from ..distributions import RewardDistribution


class StationaryBandit:
    """A fixed collection of independent reward distributions.

    True arm means are available for evaluation. Policies receive only their
    observed rewards and are never passed the environment by the simulator.
    """

    def __init__(self, arms: Iterable[RewardDistribution]) -> None:
        self._arms = tuple(arms)
        if not self._arms:
            raise ValueError("a bandit must contain at least one arm")
        self._means = np.array(
            [finite_float(arm.mean, "arm mean") for arm in self._arms]
        )

    @property
    def arms(self) -> tuple[RewardDistribution, ...]:
        return self._arms

    @property
    def n_arms(self) -> int:
        return len(self._arms)

    @property
    def means(self) -> NDArray[np.float64]:
        return self._means.copy()

    def pull(self, arm: int, rng: np.random.Generator) -> float:
        arm = arm_index(arm, self.n_arms)
        return finite_float(self._arms[arm].sample(rng), "reward")
