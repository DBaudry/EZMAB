"""Independent Gaussian GP-UCB and one-step/optimized knowledge gradient."""

import numpy as np
from mab_library._validation import finite_float
from mab_library.components.posteriors import GaussianPosterior
from mab_library.policies.base import Policy, _random_argmax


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
