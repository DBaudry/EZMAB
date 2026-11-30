"""CVaR policies for the lower reward tail (known [0,1] support by default)."""

import numpy as np
from ezmab._validation import finite_float, integer
from ezmab.components import BoundedSupport
from ezmab.policies.base import _random_argmax
from ezmab.policies.risk._base import _CVaRPolicy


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
    """Optimistic empirical-CVaR index, with explicit horizon and coefficient C."""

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

    CDF probabilities are clipped to their valid range.
    """

    def __init__(
        self,
        n_arms,
        alpha=0.1,
        *,
        horizon=2000,
        support=BoundedSupport(),
        clip_cdf=True
    ):
        super().__init__(n_arms, alpha, support=support)
        self.horizon = integer(horizon, "horizon", minimum=1)
        # False reproduces the CVaR paper's experimental confidence index,
        # whose negative lower-band values can produce indices above support.
        self.clip_cdf = bool(clip_cdf)

    def select(self, rng):
        arm = self._unpulled_arm()
        if arm is not None:
            return arm
        scores = []
        for a in range(self.n_arms):
            x = np.sort(self.stats.history.values(a))
            n = len(x)
            epsilon = np.sqrt(np.log(2 * self.horizon**2) / (2 * n))
            lower_band = np.arange(1, n + 1) / n - epsilon
            cdf = (
                np.clip(lower_band, 0, self.risk_level)
                if self.clip_cdf
                else np.minimum(lower_band, self.risk_level)
            )
            scores.append(
                self.support.upper
                - np.diff(np.append(x, self.support.upper)) @ cdf / self.risk_level
            )
        return _random_argmax(np.asarray(scores), rng)
