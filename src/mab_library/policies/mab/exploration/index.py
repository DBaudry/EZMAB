"""Adapters for user-supplied historical index functions."""

import numpy as np
from mab_library._validation import integer
from mab_library.policies.base import Policy, _random_argmax


class IndexPolicy(Policy):
    """Maximize index(stats), after initial_pulls per arm.

    index may accept (stats, rng) when stochastic=True. History retention is
    explicit; callbacks cannot access environment parameters through this API.
    """

    def __init__(
        self, n_arms, index, *, initial_pulls=1, store_history=False, stochastic=False
    ):
        super().__init__(n_arms, store_history=store_history)
        if not callable(index):
            raise TypeError("index must be callable")
        self.index, self.stochastic = index, bool(stochastic)
        self.initial_pulls = integer(initial_pulls, "initial_pulls")

    def select(self, rng):
        if self.stats.n_observations < self.n_arms * self.initial_pulls:
            return self.stats.n_observations % self.n_arms
        indices = np.asarray(
            self.index(self.stats, rng) if self.stochastic else self.index(self.stats),
            float,
        )
        if indices.shape != (self.n_arms,) or np.any(np.isnan(indices)):
            raise ValueError("index must return one non-NaN score per arm")
        return _random_argmax(indices, rng)
