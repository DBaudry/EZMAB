"""Independent Gaussian GP-UCB and one-step/optimized knowledge gradient."""

import numpy as np
from scipy.stats import norm
from ..._validation import finite_float, integer
from ...components.posteriors import GaussianPosterior, BetaBernoulliPosterior
from ..base import Policy, _random_argmax


def gp_budget(time, n_arms, delta=0.1, tuned=None):
    return (
        tuned * np.log(time)
        if tuned is not None
        else 2 * np.log(n_arms * (time * np.pi) ** 2 / (6 * delta))
    )


class GPUCB(Policy):
    def __init__(self, n_arms, *, posterior=None, delta=0.1, tuned=None):
        super().__init__(n_arms)
        self.posterior = posterior or GaussianPosterior(prior_precision=1.0)
        if (
            not isinstance(self.posterior, GaussianPosterior)
            or self.posterior.prior_precision <= 0
        ):
            raise ValueError("GP-UCB requires a proper Gaussian prior")
        self.posterior.parameters(self.stats)
        self.delta = finite_float(delta, "delta")
        self.tuned = None if tuned is None else finite_float(tuned, "tuned")
        if not 0 < self.delta < 1 or (self.tuned is not None and self.tuned < 0):
            raise ValueError("delta must lie in (0,1) and tuned must be nonnegative")

    def select(self, rng):
        mean, var = self.posterior.parameters(self.stats)
        budget = gp_budget(
            self.stats.n_observations + 1, self.n_arms, self.delta, self.tuned
        )
        return _random_argmax(mean + np.sqrt(budget * var), rng)


class GaussianKnowledgeGradient(GPUCB):
    def __init__(self, n_arms, horizon=2000, *, posterior=None, optimized=False):
        super().__init__(n_arms, posterior=posterior)
        self.horizon = integer(horizon, "horizon", minimum=1)
        self.optimized = bool(optimized)

    def select(self, rng):
        if self.n_arms == 1:
            return 0
        mean, var = self.posterior.parameters(self.stats)
        other = np.array([np.max(np.delete(mean, arm)) for arm in range(self.n_arms)])
        delta = mean - other
        noise_var = np.broadcast_to(self.posterior.observation_variance, mean.shape)
        remaining = max(0, self.horizon - self.stats.n_observations)
        if self.optimized:
            # Preserve the archived KG* approximation (eta denotes noise std).
            r = delta**2 / var
            lower = (
                np.sqrt(noise_var) / (4 * var) * (-1 + r + np.sqrt(1 + 6 * r + r * r))
            )
            upper = (
                np.sqrt(noise_var) / (4 * var) * (1 + r + np.sqrt(1 + 10 * r + r * r))
            )
            m = np.where(
                remaining <= lower,
                remaining,
                np.where((delta == 0) | (upper <= 1), 1, np.ceil((lower + upper) / 2)),
            )
            change_std = np.sqrt((m + 1) * var / (noise_var / var + m + 1))
        else:
            change_std = var / np.sqrt(var + noise_var)
        z = -np.abs(delta) / np.maximum(change_std, np.finfo(float).tiny)
        gain = change_std * (z * norm.cdf(z) + norm.pdf(z))
        return _random_argmax(mean + remaining * np.maximum(gain, 0), rng)


class BernoulliKnowledgeGradient(Policy):
    """Empirical Bernoulli KG and Approx_KG_star from the IDS archive."""

    def __init__(self, n_arms, horizon=2000, *, optimized=False):
        super().__init__(n_arms)
        self.horizon = integer(horizon, "horizon", minimum=1)
        self.optimized = bool(optimized)

    def select(self, rng):
        unseen = self._unpulled_arm()
        if unseen is not None:
            return unseen
        if self.n_arms == 1:
            return 0
        mean, n = self.stats.means, self.stats.counts
        other = np.array([np.max(np.delete(mean, arm)) for arm in range(self.n_arms)])
        if self.optimized:
            below = mean <= other
            distance = np.where(below, other - mean, mean - other)
            denominator = np.where(below, 1 - other, other)
            ta = np.maximum(n * distance / np.maximum(denominator, 1e-12), 1e-12)
            gain = np.power(np.where(below, mean, 1 - mean), ta) / ta
        else:
            up = (self.stats.reward_sums + 1) / (n + 1)
            down = self.stats.reward_sums / (n + 1)
            gain = np.where(
                mean <= other,
                mean * np.maximum(up - other, 0),
                (1 - mean) * np.maximum(other - down, 0),
            )
        return _random_argmax(
            mean + max(0, self.horizon - self.stats.n_observations) * gain, rng
        )

    def update(self, arm, reward):
        BetaBernoulliPosterior().validate(reward)
        super().update(arm, reward)
