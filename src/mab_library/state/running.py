"""Sufficient statistics for policies that need counts and reward sums."""

import numpy as np
from numpy.typing import NDArray

from .._validation import arm_index, finite_float, integer
from .history import RewardHistory


class RunningStatistics:
    """Counts and sums, with optional full per-arm reward histories.

    The default requires O(number of arms) memory. Enabling history adds one
    stored value per observation; this state remains separate from run logs.
    """

    def __init__(self, n_arms: int, *, store_history: bool = False) -> None:
        self.n_arms = integer(n_arms, "n_arms", minimum=1)
        self.counts = np.zeros(self.n_arms, dtype=np.int64)
        self.reward_sums = np.zeros(self.n_arms, dtype=float)
        self.history = RewardHistory(self.n_arms) if store_history else None

    @property
    def n_observations(self) -> int:
        return int(self.counts.sum())

    @property
    def means(self) -> NDArray[np.float64]:
        """Empirical means, with zero used for unobserved arms."""
        return np.divide(
            self.reward_sums,
            self.counts,
            out=np.zeros(self.n_arms),
            where=self.counts > 0,
        )

    def reset(self) -> None:
        self.counts.fill(0)
        self.reward_sums.fill(0)
        if self.history is not None:
            self.history.reset()

    def update(self, arm: int, reward: float) -> None:
        arm = arm_index(arm, self.n_arms)
        reward = finite_float(reward, "reward")
        self.counts[arm] += 1
        self.reward_sums[arm] += reward
        if self.history is not None:
            self.history.append(arm, reward)
