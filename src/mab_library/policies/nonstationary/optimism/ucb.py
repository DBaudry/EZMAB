"""Windowed and discounted posterior/index rules; windows count global pulls."""

import numpy as np
from mab_library.components.confidence import GaussianConfidence, KLConfidence
from mab_library.components.divergences import BernoulliKL
from mab_library.policies.base import _random_argmax
from mab_library.policies.nonstationary._base import _ForgettingPolicy


class _ForgettingUCB(_ForgettingPolicy):
    def __init__(
        self, n_arms, *, confidence=None, window=None, discount=None, budget=None
    ):
        super().__init__(n_arms, window=window, discount=discount)
        self.confidence = confidence or GaussianConfidence()
        self.budget = budget or (lambda effective_time: np.log(max(2, effective_time)))

    def update(self, arm, reward):
        divergence = getattr(self.confidence, "divergence", None)
        if hasattr(divergence, "validate"):
            divergence.validate(reward)
        super().update(arm, reward)

    def select(self, rng):
        initial = self._unpulled_arm()
        if initial is not None:
            return initial
        unseen = np.flatnonzero(self.learning.counts < 1e-12)
        if unseen.size:
            return int(rng.choice(unseen))
        budget = float(self.budget(self.learning.n_observations))
        if not np.isfinite(budget) or budget < 0:
            raise ValueError("confidence budget must be finite and nonnegative")
        return _random_argmax(
            [
                self.confidence(m, n, budget)
                for m, n in zip(self.learning.means, self.learning.counts)
            ],
            rng,
        )


class SlidingWindowUCB(_ForgettingUCB):
    def __init__(self, n_arms, window=200, *, confidence=None, budget=None):
        super().__init__(n_arms, window=window, confidence=confidence, budget=budget)


class DiscountedUCB(_ForgettingUCB):
    def __init__(self, n_arms, discount=0.99, *, confidence=None, budget=None):
        super().__init__(
            n_arms, discount=discount, confidence=confidence, budget=budget
        )


class SlidingWindowKLUCB(SlidingWindowUCB):
    """Bernoulli KL by historical convention; pass divergence for another model."""

    def __init__(self, n_arms, window=200, *, divergence=None, budget=None):
        super().__init__(
            n_arms,
            window,
            confidence=KLConfidence(divergence or BernoulliKL()),
            budget=budget,
        )


class DiscountedKLUCB(DiscountedUCB):
    def __init__(self, n_arms, discount=0.99, *, divergence=None, budget=None):
        super().__init__(
            n_arms,
            discount,
            confidence=KLConfidence(divergence or BernoulliKL()),
            budget=budget,
        )
