"""Windowed and discounted posterior/index rules; windows count global pulls."""

import numpy as np
from mab_library.policies.base import _random_argmax
from mab_library.policies.nonstationary._base import _ForgettingPolicy


class ForgettingIndexPolicy(_ForgettingPolicy):
    """Historical window/discount index framework with a learning-state callback."""

    def __init__(self, n_arms, index, *, window=None, discount=None, stochastic=False):
        super().__init__(n_arms, window=window, discount=discount)
        if not callable(index):
            raise TypeError("index must be callable")
        self.index, self.stochastic = index, bool(stochastic)

    def select(self, rng):
        initial = self._unpulled_arm()
        if initial is not None:
            return initial
        unseen = np.flatnonzero(self.learning.counts < 1e-12)
        if unseen.size:
            return int(rng.choice(unseen))
        score = np.asarray(
            (
                self.index(self.learning, rng)
                if self.stochastic
                else self.index(self.learning)
            ),
            float,
        )
        if score.shape != (self.n_arms,) or np.any(np.isnan(score)):
            raise ValueError("index must return one non-NaN score per arm")
        return _random_argmax(score, rng)
