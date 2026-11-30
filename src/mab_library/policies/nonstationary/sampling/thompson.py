"""Windowed and discounted posterior/index rules; windows count global pulls."""

import numpy as np
from mab_library.components.posteriors import GaussianPosterior, BetaBernoulliPosterior
from mab_library.policies.base import _random_argmax
from mab_library.policies.nonstationary._base import _ForgettingPolicy


class _ForgettingTS(_ForgettingPolicy):
    def __init__(self, n_arms, *, posterior=None, window=None, discount=None):
        self.posterior = posterior or GaussianPosterior()
        if not isinstance(self.posterior, (GaussianPosterior, BetaBernoulliPosterior)):
            raise TypeError(
                "forgetting TS supports Gaussian and Beta-Bernoulli conjugate models"
            )
        super().__init__(n_arms, window=window, discount=discount)
        if isinstance(self.posterior, GaussianPosterior):
            self.posterior.parameters(self.learning)

    def select(self, rng):
        initial = self._unpulled_arm()
        if initial is not None:
            return initial
        unseen = np.flatnonzero(self.learning.counts < 1e-12)
        if unseen.size:
            return int(rng.choice(unseen))
        return _random_argmax(self.posterior.sample(self.learning, rng), rng)

    def update(self, arm, reward):
        self.posterior.validate(reward)
        super().update(arm, reward)


class SlidingWindowThompsonSampling(_ForgettingTS):
    def __init__(self, n_arms, window=200, *, posterior=None):
        super().__init__(n_arms, window=window, posterior=posterior)


class DiscountedThompsonSampling(_ForgettingTS):
    def __init__(self, n_arms, discount=0.99, *, posterior=None):
        super().__init__(n_arms, discount=discount, posterior=posterior)
