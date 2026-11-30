"""Shared-parameter linear policies with finite, known action features."""

import numpy as np
from scipy.stats import norm
from ..._validation import finite_float, integer
from ...components.linear import LinearGaussianPosterior
from ...components.information import (
    information_ratio_allocation,
    sample_optimal_moments,
    information_scores,
)
from ..base import Policy, _random_argmax
from ..bayesian.knowledge import gp_budget


class _LinearPolicy(Policy):
    def __init__(
        self,
        n_arms,
        features,
        *,
        prior_mean=0.0,
        prior_precision=1.0,
        observation_variance=1.0,
    ):
        super().__init__(n_arms)
        x = np.asarray(features, float)
        if x.ndim != 2 or x.shape[0] != n_arms or not np.all(np.isfinite(x)):
            raise ValueError("features must be a finite n_arms by dimension array")
        self.features = x.copy()
        self.posterior = LinearGaussianPosterior(
            x.shape[1],
            prior_mean=prior_mean,
            prior_precision=prior_precision,
            observation_variance=observation_variance,
        )

    def update(self, arm, reward):
        super().update(arm, reward)
        self.posterior.update(self.features[arm], reward)

    def reset(self):
        super().reset()
        self.posterior.reset()

    def predictions(self):
        mean = self.features @ self.posterior.mean
        variance = np.einsum(
            "ij,jk,ik->i", self.features, self.posterior.covariance, self.features
        )
        return mean, np.sqrt(np.maximum(variance, 0))


class LinearThompsonSampling(_LinearPolicy):
    def select(self, rng):
        return _random_argmax(self.features @ self.posterior.sample(rng), rng)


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


class LinearVIDS(_LinearPolicy):
    def __init__(
        self,
        n_arms,
        features,
        *,
        samples=1000,
        randomized=False,
        commit_threshold=None,
        **kwargs,
    ):
        super().__init__(n_arms, features, **kwargs)
        self.samples = integer(samples, "samples", minimum=2)
        self.randomized, self.commit_threshold = bool(randomized), commit_threshold
        if (
            commit_threshold is not None
            and not 0.5 < finite_float(commit_threshold, "commit_threshold") <= 1
        ):
            raise ValueError("commit_threshold must lie in (.5,1]")
        self.committed_arm = None
        self.last_allocation = np.full(n_arms, 1 / n_arms)

    def select(self, rng):
        if self.committed_arm is not None:
            return self.committed_arm
        draws = self.features @ self.posterior.sample(rng, self.samples).T
        p, conditional, mean = sample_optimal_moments(draws)
        self.last_allocation = information_ratio_allocation(
            *information_scores(p, conditional, mean), randomized=self.randomized
        )
        if self.commit_threshold is not None and p.max() >= self.commit_threshold:
            self.committed_arm = int(np.argmax(p))
            self.last_allocation = np.eye(self.n_arms)[self.committed_arm]
        return int(rng.choice(self.n_arms, p=self.last_allocation))

    def reset(self):
        super().reset()
        self.committed_arm = None
        self.last_allocation.fill(1 / self.n_arms)
