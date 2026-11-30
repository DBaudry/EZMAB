"""NPTS and Dirichlet dueling implementations."""

import numpy as np

from mab_library._validation import finite_float, integer
from mab_library.components.anchors import FixedAnchor, GapAnchor, GeneralizedAnchor
from mab_library.components.constraints import BoundedSupport, PowerMoment
from mab_library.components.empirical import (
    RawEmpirical,
    QuantileEmpirical,
    dirichlet_mean,
)
from mab_library.policies.base import Policy, _random_argmax
from mab_library.policies.mab.subsampling.sda import _SDA


class NPTS(Policy):
    """Bounded nonparametric Thompson sampling, default support [0,1].

    The default anchor is 1, with unit Dirichlet concentration. It represents
    prior mass, not an observed pull. No compulsory initial observations are
    needed. For another support, supply both support and its upper anchor.
    ``star=True`` uses the NPTS* candidate rule and actual empirical means.
    """

    def __init__(
        self,
        n_arms,
        *,
        anchor=1.0,
        support=BoundedSupport(),
        representation=None,
        prior_weight=1.0,
        star=False,
    ):
        super().__init__(n_arms, store_history=True)
        self.anchor = anchor if callable(anchor) else FixedAnchor(anchor)
        self.support = support
        self.representation = representation or RawEmpirical()
        self.prior_weight = finite_float(prior_weight, "prior_weight")
        if self.prior_weight <= 0:
            raise ValueError("prior_weight must be positive")
        if isinstance(self.anchor, FixedAnchor) and self.anchor.value < support.upper:
            raise ValueError(
                "bounded NPTS requires an anchor at least the support upper bound"
            )
        self.star = bool(star)

    def _draw(self, arm, reference, rng):
        x = np.asarray(self.stats.history.values(arm))
        values, weights = self.representation(x)
        anchor = finite_float(self.anchor(x, reference), "anchor")
        if anchor < self.support.upper:
            raise ValueError(
                "bounded NPTS requires an anchor at least the support upper bound"
            )
        return dirichlet_mean(
            np.insert(values, 0, anchor), np.insert(weights, 0, self.prior_weight), rng
        )

    def select(self, rng):
        means = self.stats.means
        reference = float(means.max())
        if self.star and self._unpulled_arm() is None:
            leader = _random_argmax(means, rng)
            candidates = [leader]
            for arm in range(self.n_arms):
                if arm != leader and self._draw(arm, reference, rng) >= reference:
                    candidates.append(arm)
            return int(rng.choice(candidates))
        return _random_argmax(
            np.array([self._draw(arm, reference, rng) for arm in range(self.n_arms)]),
            rng,
        )

    def update(self, arm, reward):
        reward = finite_float(reward, "reward")
        self.support.validate(reward)
        super().update(arm, reward)


class NPTSStar(NPTS):
    """NPTS* with default anchor 1 and known support [0,1]."""

    def __init__(self, n_arms, **kwargs):
        super().__init__(n_arms, star=True, **kwargs)


class DirichletDueling(_SDA):
    """Round-based challengers using a configurable anchor and representation."""

    def __init__(
        self, n_arms, *, anchor=None, representation=None, forced_exploration=None
    ):
        super().__init__(n_arms, forced_exploration=forced_exploration)
        self.anchor = anchor or GapAnchor()
        self.representation = representation or RawEmpirical()

    def _leader_block_mean(self, leader, size, rng):
        raise NotImplementedError("Dirichlet dueling compares challenger draws")

    def _plan_round(self, rng):
        leader = self._choose_leader(rng)
        reference = self.stats.means[leader]
        threshold = (
            0.0
            if self.forced_exploration is None
            else finite_float(
                self.forced_exploration(self.round_number + 1), "forced exploration"
            )
        )
        if threshold < 0:
            raise ValueError("forced exploration must be nonnegative")
        winners = []
        for arm in range(self.n_arms):
            if arm == leader or self.stats.counts[arm] >= self.stats.counts[leader]:
                continue
            wins = (
                self.stats.counts[arm] < threshold or self.stats.means[arm] >= reference
            )
            if not wins:
                x = np.asarray(self.stats.history.values(arm))
                values, mass = self.representation(x)
                bonus = finite_float(self.anchor(x, reference), "anchor")
                wins = (
                    dirichlet_mean(np.append(values, bonus), np.append(mass, 1.0), rng)
                    >= reference
                )
            if wins:
                winners.append(arm)
        if winners:
            rng.shuffle(winners)
            self._pending.extend(winners)
        else:
            self._pending.append(leader)
        self.leader = leader
        self.round_number += 1


class BDS(DirichletDueling):
    def __init__(self, n_arms, rho=1.0, gamma=0.0, **kwargs):
        super().__init__(n_arms, anchor=GapAnchor(rho, gamma), **kwargs)


class RDS(DirichletDueling):
    def __init__(self, n_arms, rho=np.log1p, **kwargs):
        super().__init__(n_arms, anchor=GapAnchor(rho), **kwargs)


class QDS(DirichletDueling):
    def __init__(self, n_arms, rho=1.0, q_left=0.05, q_right=0.95, **kwargs):
        super().__init__(
            n_arms,
            anchor=GapAnchor(rho),
            representation=QuantileEmpirical(q_left, q_right),
            **kwargs,
        )


class GeneralizedNPTS(DirichletDueling):
    def __init__(self, n_arms, bonus_type="fixed", coefficient=1.0, **kwargs):
        super().__init__(
            n_arms, anchor=GeneralizedAnchor(bonus_type, coefficient), **kwargs
        )


class HNPTS(Policy):
    """Centered h-NPTS candidate test from unified_MED_TS.

    ``h`` may be any nonnegative convex increasing function on [0,infinity).
    PowerMoment supplies a convenient default (centered second moment <= 1).
    """

    def __init__(
        self,
        n_arms,
        *,
        constraint=PowerMoment(centered=True),
        h=None,
        bound=None,
        gamma=0.0,
    ):
        super().__init__(n_arms, store_history=True)
        self.h = h or constraint.h
        self.bound = finite_float(constraint.bound if bound is None else bound, "bound")
        self.gamma = finite_float(gamma, "gamma")
        if self.bound <= 0 or self.gamma < 0:
            raise ValueError("bound must be positive and gamma nonnegative")

    def select(self, rng):
        arm = self._unpulled_arm()
        if arm is not None:
            return arm
        reference = _random_argmax(self.stats.means, rng)
        mu = self.stats.means[reference]
        candidates = [reference]
        for arm in range(self.n_arms):
            if arm == reference:
                continue
            x = np.asarray(self.stats.history.values(arm))
            if np.mean(self.h(np.abs(x - x.mean()))) > self.bound + self.gamma:
                candidates.append(arm)
                continue
            w = rng.exponential(size=len(x) + 1)
            lhs = self.h(max(0, w[:-1] @ (mu - x) / w[-1]))
            rhs = (
                self.bound
                + self.gamma
                + w[:-1] @ (self.bound - self.h(np.abs(x - mu))) / w[-1]
            )
            if lhs <= rhs:
                candidates.append(arm)
        return int(rng.choice(candidates))


class ConstrainedDS(Policy):
    """Moment-constrained Dirichlet candidate rule from unifying-npts (DS).

    Uses an uncentered moment bound and anchor h_inverse(bound). The bound is
    checked on each sampled empirical law as well as its sampled mean.
    """

    def __init__(self, n_arms, *, constraint=PowerMoment(), initial_pulls=10):
        super().__init__(n_arms, store_history=True)
        if constraint.centered:
            raise ValueError("ConstrainedDS requires an uncentered moment constraint")
        self.constraint = constraint
        self.initial_pulls = integer(initial_pulls, "initial_pulls", minimum=1)

    def select(self, rng):
        if self.stats.n_observations < self.n_arms * self.initial_pulls:
            return self.stats.n_observations % self.n_arms
        c = self.constraint
        reference = _random_argmax(self.stats.means, rng)
        candidates = []
        for arm in range(self.n_arms):
            x = np.append(self.stats.history.values(arm), c.inverse(c.bound))
            hx = c.h(x)
            if hx.mean() > c.bound:
                candidates.append(arm)
            elif arm != reference:
                w = rng.dirichlet(np.ones(len(x)))
                if w @ x >= self.stats.means[reference] and w @ hx <= c.bound:
                    candidates.append(arm)
        return int(rng.choice(candidates)) if candidates else reference


__all__ = [
    "NPTS",
    "NPTSStar",
    "DirichletDueling",
    "BDS",
    "QDS",
    "RDS",
    "GeneralizedNPTS",
    "HNPTS",
    "ConstrainedDS",
]
