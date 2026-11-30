"""Posterior sampling action rules and convenience constructors."""

import numpy as np

from mab_library._validation import arm_index, finite_float, integer
from mab_library.components.constraints import BoundedSupport
from mab_library.components.posteriors import (
    BetaBernoulliPosterior,
    GaussianPosterior,
    GammaExponentialPosterior,
    GammaPoissonPosterior,
    FiniteSupportPosterior,
)
from mab_library.policies.base import Policy, _random_argmax


class ThompsonSampling(Policy):
    """Posterior sampling, defaulting to flat-prior, unit-variance Gaussian TS.

    ``star=True`` samples uniformly among the empirical reference arm and arms
    whose posterior draw exceeds the reference's empirical mean (TS*).
    Initialization pulls each arm once, including for proper priors.
    """

    def __init__(self, n_arms, *, posterior=None, star=False, initial_pulls=1):
        self.posterior = posterior or GaussianPosterior()
        self.star = bool(star)
        self.initial_pulls = integer(initial_pulls, "initial_pulls")
        if self.initial_pulls == 0 and (
            isinstance(self.posterior, GaussianPosterior)
            and self.posterior.prior_precision == 0
            or isinstance(self.posterior, GammaExponentialPosterior)
            and self.posterior.shape == 0
        ):
            raise ValueError(
                "improper posterior requires at least one initial pull per arm"
            )
        super().__init__(n_arms, store_history=self.posterior.needs_history)
        if isinstance(self.posterior, GaussianPosterior):
            self.posterior.parameters(self.stats)  # validate variance dimensions now

    def _initial_arm(self):
        counts = self.stats.counts
        if counts.min() < self.initial_pulls:
            return int(np.flatnonzero(counts == counts.min())[0])
        return None

    def select(self, rng):
        arm = self._initial_arm()
        if arm is not None:
            return arm
        draws = self.posterior.sample(self.stats, rng)
        if self.star:
            reference = _random_argmax(self.stats.means, rng)
            candidates = np.flatnonzero(draws >= self.stats.means[reference])
            return int(rng.choice(np.union1d(candidates, [reference])))
        return _random_argmax(draws, rng)

    def update(self, arm, reward):
        reward = finite_float(reward, "reward")
        self.posterior.validate(reward)
        super().update(arm, reward)


class BernoulliThompsonSampling(ThompsonSampling):
    def __init__(self, n_arms, alpha=1.0, beta=1.0, *, star=False, initial_pulls=1):
        super().__init__(
            n_arms,
            posterior=BetaBernoulliPosterior(alpha, beta),
            star=star,
            initial_pulls=initial_pulls,
        )
        self.alpha, self.beta = alpha, beta

    @property
    def posterior_alpha(self):
        return self.posterior.parameters(self.stats)[0]

    @property
    def posterior_beta(self):
        return self.posterior.parameters(self.stats)[1]


class GaussianThompsonSampling(ThompsonSampling):
    """Flat/improper Gaussian prior by default; observation variance is one.

    With n observations, posterior N(empirical mean, observation_variance/n).
    A proper normal prior can be selected explicitly with prior_precision > 0.
    """

    def __init__(
        self,
        n_arms,
        observation_variance=1.0,
        *,
        prior_mean=0.0,
        prior_precision=0.0,
        star=False,
        initial_pulls=1,
    ):
        super().__init__(
            n_arms,
            posterior=GaussianPosterior(
                observation_variance, prior_mean, prior_precision
            ),
            star=star,
            initial_pulls=initial_pulls,
        )
        self.observation_variance = np.broadcast_to(
            self.posterior.observation_variance, (self.n_arms,)
        )

    @property
    def posterior_mean(self):
        return self.posterior.parameters(self.stats)[0]

    @property
    def posterior_variance(self):
        return self.posterior.parameters(self.stats)[1]


class ExponentialThompsonSampling(ThompsonSampling):
    def __init__(self, n_arms, *, shape=0.0, rate=0.0, star=False):
        super().__init__(
            n_arms, posterior=GammaExponentialPosterior(shape, rate), star=star
        )


class PoissonThompsonSampling(ThompsonSampling):
    def __init__(self, n_arms, *, shape=1.0, rate=1.0, star=False):
        super().__init__(
            n_arms, posterior=GammaPoissonPosterior(shape, rate), star=star
        )


class FiniteThompsonSampling(ThompsonSampling):
    def __init__(self, n_arms, values, *, concentration=1.0, star=False):
        super().__init__(
            n_arms,
            posterior=FiniteSupportPosterior(tuple(values), concentration),
            star=star,
        )


class BinarizedThompsonSampling(Policy):
    """Beta TS after stochastic binarization of rewards, default support [0,1].

    The uniform coin is drawn in select so no hidden RNG is needed in update.
    Actual reward statistics remain on the original scale.
    """

    def __init__(self, n_arms, *, support=BoundedSupport(), alpha=1.0, beta=1.0):
        super().__init__(n_arms)
        self.support = support
        self._inner = BernoulliThompsonSampling(n_arms, alpha, beta)
        self._pending = None

    def select(self, rng):
        if self._pending is None:
            self._pending = (self._inner.select(rng), rng.random())
        return self._pending[0]

    def update(self, arm, reward):
        arm = arm_index(arm, self.n_arms)
        reward = finite_float(reward, "reward")
        self.support.validate(reward)
        if self._pending is None or self._pending[0] != arm:
            raise ValueError("update must follow select for the selected arm")
        p = (reward - self.support.lower) / (self.support.upper - self.support.lower)
        self._inner.update(arm, float(self._pending[1] < p))
        super().update(arm, reward)
        self._pending = None

    def reset(self):
        super().reset()
        self._inner.reset()
        self._pending = None


class RademacherThompsonSampling(BinarizedThompsonSampling):
    def __init__(self, n_arms, **kwargs):
        super().__init__(n_arms, support=BoundedSupport(-1, 1), **kwargs)

    def update(self, arm, reward):
        if reward not in (-1, 1):
            raise ValueError("Rademacher observations must be -1 or 1")
        super().update(arm, reward)


class BinarizedPolicy(BinarizedThompsonSampling):
    """Apply any sequential policy to stochastic [0,1] reward binarization."""

    def __init__(self, n_arms, inner_policy, *, support=BoundedSupport()):
        super().__init__(n_arms, support=support)
        if not isinstance(inner_policy, Policy) or inner_policy.n_arms != n_arms:
            raise ValueError("inner_policy must be a Policy with the same arm count")
        self._inner = inner_policy
