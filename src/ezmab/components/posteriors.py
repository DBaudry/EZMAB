"""Conjugate posterior models, separate from Thompson action selection."""

from dataclasses import dataclass
from typing import Protocol, ClassVar

import numpy as np
from scipy import stats as scipy_stats

from .._validation import finite_float


class Posterior(Protocol):
    needs_history: bool

    def validate(self, reward: float) -> None: ...
    def sample(self, stats, rng: np.random.Generator) -> np.ndarray: ...


@dataclass(frozen=True)
class GaussianPosterior:
    """Known variance likelihood, improper flat prior unless precision > 0."""

    observation_variance: object = 1.0
    prior_mean: float = 0.0
    prior_precision: float = 0.0
    needs_history: ClassVar[bool] = False

    def __post_init__(self):
        variance = np.asarray(self.observation_variance, dtype=float)
        if variance.ndim > 1 or not np.all(np.isfinite(variance)) or np.any(variance <= 0):
            raise ValueError("observation variances must be finite and positive")
        variance = variance.copy()
        variance.setflags(write=False)
        object.__setattr__(self, "observation_variance", variance)
        finite_float(self.prior_mean, "prior_mean")
        if finite_float(self.prior_precision, "prior_precision") < 0:
            raise ValueError("prior_precision must be nonnegative")

    def validate(self, reward):
        finite_float(reward, "reward")

    def parameters(self, stats):
        variance = np.broadcast_to(self.observation_variance, (stats.n_arms,))
        precision = self.prior_precision + stats.counts / variance
        posterior_variance = np.divide(1, precision, out=np.full(stats.n_arms, np.inf), where=precision > 0)
        mean = np.divide(self.prior_precision*self.prior_mean + stats.reward_sums/variance,
                         precision, out=np.full(stats.n_arms, np.nan), where=precision > 0)
        return mean, posterior_variance

    def sample(self, stats, rng):
        mean, variance = self.parameters(stats)
        return rng.normal(mean, np.sqrt(variance))

    def quantile(self, stats, probability):
        mean, variance = self.parameters(stats)
        return scipy_stats.norm.ppf(probability, loc=mean, scale=np.sqrt(variance))


@dataclass(frozen=True)
class BetaBernoulliPosterior:
    alpha: float = 1.0
    beta: float = 1.0
    needs_history: ClassVar[bool] = False

    def __post_init__(self):
        if finite_float(self.alpha, "alpha") <= 0 or finite_float(self.beta, "beta") <= 0:
            raise ValueError("alpha and beta must be positive")

    def validate(self, reward):
        if reward not in (0, 1):
            raise ValueError("Bernoulli posterior requires rewards in {0, 1}")

    def parameters(self, stats):
        return self.alpha + stats.reward_sums, self.beta + stats.counts - stats.reward_sums

    def sample(self, stats, rng):
        return rng.beta(*self.parameters(stats))

    def quantile(self, stats, probability):
        return scipy_stats.beta.ppf(probability, *self.parameters(stats))


@dataclass(frozen=True)
class GammaExponentialPosterior:
    """Gamma prior on rate; (0, 0) denotes the improper 1/rate prior."""

    shape: float = 0.0
    rate: float = 0.0
    needs_history: ClassVar[bool] = False

    def __post_init__(self):
        a, b = finite_float(self.shape, "shape"), finite_float(self.rate, "rate")
        if a < 0 or b < 0 or (a == 0) != (b == 0):
            raise ValueError("shape/rate must both be positive or both zero")

    def validate(self, reward):
        if finite_float(reward, "reward") <= 0:
            raise ValueError("exponential posterior requires strictly positive observations")

    def sample(self, stats, rng):
        rate = rng.gamma(self.shape + stats.counts, 1/(self.rate + stats.reward_sums))
        return 1/rate

    def quantile(self, stats, probability):
        return scipy_stats.invgamma.ppf(probability, self.shape+stats.counts,
                                       scale=self.rate+stats.reward_sums)


@dataclass(frozen=True)
class GammaPoissonPosterior:
    shape: float = 1.0
    rate: float = 1.0
    needs_history: ClassVar[bool] = False

    def __post_init__(self):
        if finite_float(self.shape, "shape") <= 0 or finite_float(self.rate, "rate") <= 0:
            raise ValueError("shape and rate must be positive")

    def validate(self, reward):
        if not np.isfinite(reward) or reward < 0 or reward != int(reward):
            raise ValueError("Poisson posterior requires nonnegative integer rewards")

    def sample(self, stats, rng):
        return rng.gamma(self.shape + stats.reward_sums, 1/(self.rate + stats.counts))

    def quantile(self, stats, probability):
        return scipy_stats.gamma.ppf(probability, self.shape+stats.reward_sums,
                                    scale=1/(self.rate+stats.counts))


@dataclass(frozen=True)
class FiniteSupportPosterior:
    values: tuple
    concentration: object = 1.0
    needs_history: ClassVar[bool] = True

    def __post_init__(self):
        x = np.asarray(self.values, dtype=float)
        if x.ndim != 1 or not len(x) or not np.all(np.isfinite(x)) or len(np.unique(x)) != len(x):
            raise ValueError("support values must be finite, nonempty and distinct")
        a = np.broadcast_to(np.asarray(self.concentration, dtype=float), x.shape).copy()
        if not np.all(np.isfinite(a)) or np.any(a <= 0):
            raise ValueError("concentrations must be positive")
        object.__setattr__(self, "values", tuple(x))
        object.__setattr__(self, "concentration", tuple(a))

    def validate(self, reward):
        if reward not in self.values:
            raise ValueError("reward is outside the posterior's finite support")

    def sample(self, stats, rng):
        assert stats.history is not None
        samples = []
        for arm in range(stats.n_arms):
            observations = stats.history.values(arm)
            alpha = np.array(self.concentration) + [observations.count(x) for x in self.values]
            samples.append(rng.dirichlet(alpha) @ self.values)
        return np.asarray(samples)
