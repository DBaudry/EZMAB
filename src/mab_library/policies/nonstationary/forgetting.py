"""Windowed and discounted posterior/index rules; windows count global pulls."""

import numpy as np
from ...components.posteriors import GaussianPosterior, BetaBernoulliPosterior
from ...components.confidence import GaussianConfidence, KLConfidence
from ...components.divergences import BernoulliKL
from ..base import Policy, _random_argmax
from .memory import ForgettingStatistics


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
