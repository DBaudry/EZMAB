"""Posterior quantile indices."""

import numpy as np

from mab_library._validation import finite_float
from mab_library.components.schedules import LogExploration
from mab_library.policies.base import _random_argmax
from mab_library.policies.mab.sampling.thompson import ThompsonSampling


class BayesUCB(ThompsonSampling):
    """Maximize a posterior quantile; flat Gaussian prior by default.

    Uses probability 1-exp(-schedule(t+1)), default 1-1/(t+1). Posterior models
    must implement quantile(stats, probability) as well as validate/sample.
    """

    def __init__(self, n_arms, *, posterior=None, schedule=None, initial_pulls=1):
        super().__init__(n_arms, posterior=posterior, initial_pulls=initial_pulls)
        if not callable(getattr(self.posterior, "quantile", None)):
            raise TypeError(
                "BayesUCB requires a posterior with quantile(stats, probability)"
            )
        self.schedule = schedule or LogExploration()

    def select(self, rng):
        arm = self._initial_arm()
        if arm is not None:
            return arm
        budget = finite_float(
            self.schedule(max(2, self.stats.n_observations + 1)), "exploration budget"
        )
        if budget <= 0:
            raise ValueError("BayesUCB exploration budget must be positive")
        probability = min(np.nextafter(1.0, 0.0), -np.expm1(-budget))
        return _random_argmax(
            np.asarray(self.posterior.quantile(self.stats, probability)), rng
        )
