"""CVaR policies for the lower reward tail (known [0,1] support by default)."""

import numpy as np

from ..._validation import finite_float, integer
from ...components import BoundedSupport
from ...evaluation.risk import lower_cvar, risk_level
from ..base import Policy, _random_argmax
from ..subsampling.sda import _SDA, sqrt_log_exploration


class _CVaRPolicy(Policy):
    def __init__(self, n_arms, alpha=0.1, *, support=BoundedSupport()):
        super().__init__(n_arms, store_history=True)
        self.risk_level = risk_level(alpha)
        self.support = support

    def update(self, arm, reward):
        reward = finite_float(reward, "reward")
        self.support.validate(reward)
        super().update(arm, reward)

    def empirical_cvars(self):
        return np.array(
            [
                lower_cvar(self.stats.history.values(a), self.risk_level)
                for a in range(self.n_arms)
            ]
        )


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


class CVaRRBSDA(_SDA):
    def __init__(
        self,
        n_arms,
        alpha=0.1,
        *,
        support=BoundedSupport(),
        upper_bonus=True,
        forced_exploration=sqrt_log_exploration,
        include_last_block=False,
    ):
        super().__init__(n_arms, forced_exploration=forced_exploration)
        self.risk_level = risk_level(alpha)
        self.support = support
        self.upper_bonus = bool(upper_bonus)
        self.include_last_block = bool(include_last_block)

    def _leader_block_mean(self, leader, size, rng):
        start = int(
            rng.integers(
                int(self.stats.counts[leader]) - size + int(self.include_last_block)
            )
        )
        return lower_cvar(
            self.stats.history.values(leader)[start : start + size], self.risk_level
        )

    def _plan_round(self, rng):
        leader = self._choose_leader(rng)
        threshold = (
            0
            if self.forced_exploration is None
            else finite_float(
                self.forced_exploration(self.round_number + 1), "forced exploration"
            )
        )
        if threshold < 0:
            raise ValueError("forced exploration must be nonnegative")
        winners = []
        for a, n in enumerate(self.stats.counts):
            if a == leader or n >= self.stats.counts[leader]:
                continue
            wins = n < threshold
            if not wins:
                reference = self._leader_block_mean(leader, int(n), rng)
                score = lower_cvar(self.stats.history.values(a), self.risk_level)
                if self.upper_bonus:
                    p = rng.beta(1, n)
                    score = (1 - p) * score + p * self.support.upper
                wins = score >= reference
            if wins:
                winners.append(a)
        if winners:
            rng.shuffle(winners)
            self._pending.extend(winners)
        else:
            self._pending.append(leader)
        self.leader = leader
        self.round_number += 1

    def update(self, arm, reward):
        reward = finite_float(reward, "reward")
        self.support.validate(reward)
        super().update(arm, reward)
