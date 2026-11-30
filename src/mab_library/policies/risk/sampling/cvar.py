"""CVaR policies for the lower reward tail (known [0,1] support by default)."""

import numpy as np
from mab_library._validation import finite_float
from mab_library.components import BoundedSupport
from mab_library.evaluation.risk import lower_cvar
from mab_library.policies.base import _random_argmax
from mab_library.policies.risk._base import _CVaRPolicy


class CVaRNPTS(_CVaRPolicy):
    """Dirichlet posterior over rewards plus the upper anchor; [0,1], anchor 1.

    A sampled law is scored by its exact lower CVaR, including partial atoms.
    Pseudo-observations stay separate from actual observed counts.
    """

    def __init__(self, n_arms, alpha=0.1, *, anchor=1.0, support=BoundedSupport()):
        super().__init__(n_arms, alpha, support=support)
        self.anchor = finite_float(anchor, "anchor")
        if self.anchor < support.upper:
            raise ValueError("anchor must be at least the support upper endpoint")

    def select(self, rng):
        scores = []
        for arm in range(self.n_arms):
            x = np.sort(np.append(self.stats.history.values(arm), self.anchor))
            scores.append(
                lower_cvar(x, self.risk_level, rng.dirichlet(np.ones(len(x))))
            )
        return _random_argmax(np.asarray(scores), rng)


class CVaRBootstrap(_CVaRPolicy):
    """Legacy CVAR_NPTSb: bootstrap CVaR mixed with a Beta(1,n) upper bonus."""

    def select(self, rng):
        arm = self._unpulled_arm()
        if arm is not None:
            return arm
        scores = []
        for a in range(self.n_arms):
            x = np.sort(self.stats.history.values(a))
            cv = lower_cvar(x, self.risk_level, rng.dirichlet(np.ones(len(x))))
            p = rng.beta(1, len(x))
            scores.append(p * self.support.upper + (1 - p) * cv)
        return _random_argmax(np.asarray(scores), rng)


class CVaRThompsonSampling(_CVaRPolicy):
    """Known finite support, Dirichlet probabilities and lower-tail scoring."""

    def __init__(self, n_arms, values, alpha=0.1, *, concentration=1.0):
        x = np.asarray(values, dtype=float)
        if (
            x.ndim != 1
            or not x.size
            or len(np.unique(x)) != len(x)
            or not np.all(np.isfinite(x))
        ):
            raise ValueError("finite support values must be nonempty and distinct")
        lo, hi = float(x.min()), float(x.max())
        super().__init__(
            n_arms,
            alpha,
            support=(
                BoundedSupport(lo, hi) if lo < hi else BoundedSupport(lo - 1, hi + 1)
            ),
        )
        self.values = np.sort(x)
        self.concentration = np.broadcast_to(
            np.asarray(concentration, dtype=float), x.shape
        ).copy()
        # Concentrations correspond to the caller's support order.
        self.concentration = self.concentration[np.argsort(x)]
        if np.any(self.concentration <= 0) or not np.all(
            np.isfinite(self.concentration)
        ):
            raise ValueError("concentrations must be positive")
        self._counts = np.zeros((self.n_arms, len(x)))

    def select(self, rng):
        return _random_argmax(
            np.array(
                [
                    lower_cvar(
                        self.values,
                        self.risk_level,
                        rng.dirichlet(self.concentration + c),
                    )
                    for c in self._counts
                ]
            ),
            rng,
        )

    def update(self, arm, reward):
        if reward not in self.values:
            raise ValueError("observation is outside the known finite support")
        super().update(arm, reward)
        self._counts[arm, np.flatnonzero(self.values == reward)[0]] += 1

    def reset(self):
        super().reset()
        self._counts.fill(0)
