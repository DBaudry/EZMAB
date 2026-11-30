"""Windowed and discounted posterior/index rules; windows count global pulls."""

from mab_library.policies.base import Policy
from mab_library.policies.nonstationary.memory import ForgettingStatistics


class _ForgettingPolicy(Policy):
    def __init__(self, n_arms, *, window=None, discount=None):
        super().__init__(n_arms)
        self.learning = ForgettingStatistics(n_arms, window=window, discount=discount)

    def reset(self):
        super().reset()
        self.learning.reset()

    def update(self, arm, reward):
        super().update(arm, reward)
        self.learning.update(arm, reward)
