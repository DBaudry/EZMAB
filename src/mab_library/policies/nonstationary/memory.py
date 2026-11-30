"""Learning statistics that forget observations without changing the audit counts."""

from collections import deque
import numpy as np
from mab_library._validation import integer, finite_float


class ForgettingStatistics:
    def __init__(self, n_arms, *, window=None, discount=None):
        if (window is None) == (discount is None):
            raise ValueError("choose exactly one of window or discount")
        self.n_arms = n_arms
        self.window = None if window is None else integer(window, "window", minimum=1)
        self.discount = None if discount is None else finite_float(discount, "discount")
        if self.discount is not None and not 0 < self.discount <= 1:
            raise ValueError("discount must lie in (0, 1]")
        self.counts = np.zeros(n_arms)
        self.reward_sums = np.zeros(n_arms)
        self.observations = deque()

    @property
    def means(self):
        return np.divide(
            self.reward_sums,
            self.counts,
            out=np.zeros(self.n_arms),
            where=self.counts > 0,
        )

    @property
    def n_observations(self):
        return float(self.counts.sum())

    def update(self, arm, reward):
        if self.discount is not None:
            self.counts *= self.discount
            self.reward_sums *= self.discount
        else:
            self.observations.append((arm, reward))
            if len(self.observations) > self.window:
                old_arm, old_reward = self.observations.popleft()
                self.counts[old_arm] -= 1
                self.reward_sums[old_arm] -= old_reward
                if self.counts[old_arm] == 0:
                    self.reward_sums[old_arm] = 0  # avoid cancellation after expiration
        self.counts[arm] += 1
        self.reward_sums[arm] += reward

    def reset(self):
        self.counts.fill(0)
        self.reward_sums.fill(0)
        self.observations.clear()
