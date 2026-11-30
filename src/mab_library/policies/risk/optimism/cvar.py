"""CVaR policies for the lower reward tail (known [0,1] support by default)."""

import numpy as np
from mab_library._validation import finite_float, integer
from mab_library.components import BoundedSupport
from mab_library.policies.base import _random_argmax
from mab_library.policies.risk._base import _CVaRPolicy


class BrownUCB(_CVaRPolicy):
    def select(self, rng):
        arm = self._unpulled_arm()
        if arm is not None:
            return arm
        n, t = self.stats.counts, max(2, self.stats.n_observations)
        radius = (
            (self.support.upper - self.support.lower)
            / self.risk_level
            * np.sqrt(np.log(t) / n)
        )
        return _random_argmax(self.empirical_cvars() + radius, rng)


class MARAB(_CVaRPolicy):
    """Historical MARAB index, with explicit horizon and coefficient C."""

    def __init__(
        self, n_arms, alpha=0.1, *, horizon=2000, C=1e-4, support=BoundedSupport()
    ):
        super().__init__(n_arms, alpha, support=support)
        self.horizon = integer(horizon, "horizon", minimum=1)
        self.C = finite_float(C, "C")
        if self.C < 0:
            raise ValueError("C must be nonnegative")

    def select(self, rng):
        arm = self._unpulled_arm()
        if arm is not None:
            return arm
        return _random_argmax(
            self.empirical_cvars()
            + np.sqrt(
                11
                * self.C
                * np.log(max(2, self.horizon))
                / (self.risk_level * self.stats.counts)
            ),
            rng,
        )


class CVaRUCB(_CVaRPolicy):
    """Optimistic CVaR under a one-sided DKW empirical CDF band.

    Corrects negative CDF probabilities in the original implementation.
    """

    def __init__(self, n_arms, alpha=0.1, *, horizon=2000, support=BoundedSupport()):
        super().__init__(n_arms, alpha, support=support)
        self.horizon = integer(horizon, "horizon", minimum=1)

    def select(self, rng):
        arm = self._unpulled_arm()
        if arm is not None:
            return arm
        scores = []
        for a in range(self.n_arms):
            x = np.sort(self.stats.history.values(a))
            n = len(x)
            epsilon = np.sqrt(np.log(2 * self.horizon**2) / (2 * n))
            cdf = np.clip(np.arange(1, n + 1) / n - epsilon, 0, self.risk_level)
            scores.append(
                self.support.upper
                - np.diff(np.append(x, self.support.upper)) @ cdf / self.risk_level
            )
        return _random_argmax(np.asarray(scores), rng)
