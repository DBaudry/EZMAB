"""Shared-parameter linear policies with finite, known action features."""

import numpy as np
from scipy.stats import norm
from mab_library._validation import finite_float
from mab_library.policies.base import _random_argmax
from mab_library.policies.bayesian.optimism.gp import gp_budget
from mab_library.policies.linear._base import _LinearPolicy


class LinearUCB(_LinearPolicy):
    def __init__(self, n_arms, features, *, alpha=1.0, ridge=1.0, **kwargs):
        super().__init__(n_arms, features, prior_precision=ridge, **kwargs)
        self.alpha = finite_float(alpha, "alpha")
        if self.alpha < 0:
            raise ValueError("alpha must be nonnegative")

    def select(self, rng):
        mean, std = self.predictions()
        return _random_argmax(mean + self.alpha * std, rng)


class LinearBayesUCB(_LinearPolicy):
    def select(self, rng):
        mean, std = self.predictions()
        # t=1 at the first recorded pull, avoiding the archived ppf(0) bug.
        t = self.stats.n_observations + 1
        return _random_argmax(mean + norm.ppf(t / (t + 1)) * std, rng)


class LinearGPUCB(_LinearPolicy):
    def __init__(self, n_arms, features, *, delta=0.1, tuned=None, **kwargs):
        super().__init__(n_arms, features, **kwargs)
        self.delta = finite_float(delta, "delta")
        self.tuned = None if tuned is None else finite_float(tuned, "tuned")
        if not 0 < self.delta < 1 or (self.tuned is not None and self.tuned < 0):
            raise ValueError("delta must lie in (0,1) and tuned must be nonnegative")

    def select(self, rng):
        mean, std = self.predictions()
        return _random_argmax(
            mean
            + np.sqrt(
                gp_budget(
                    self.stats.n_observations + 1, self.n_arms, self.delta, self.tuned
                )
            )
            * std,
            rng,
        )
