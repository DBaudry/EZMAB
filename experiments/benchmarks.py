"""Deterministic comparators for paper figures, independent of policy code."""

import numpy as np
from ezmab.components import BoundedKinf, UpperBoundedSupport
from ezmab.evaluation.risk import lower_cvar


def finite_cvar_kinf(values, probabilities, target, alpha):
    """inf KL(p,q) over finite-support laws with lower CVaR(q)>=target.

    CVaR(q)=max_m m-E_q[(m-X)+]/alpha. Enumerate support quantiles m;
    each alternative is a linear moment constraint, whose reverse-KL dual
    is the same scalar dual used by BoundedKinf. No nonconvex optimizer or
    extra solver dependency is needed.
    """
    x, p = np.asarray(values, dtype=float), np.asarray(probabilities, dtype=float)
    if lower_cvar(x, alpha, p) >= target:
        return 0.0
    values = []
    oracle = BoundedKinf(UpperBoundedSupport(0.0))
    for m in np.unique(x[x > target]):
        observations = -np.maximum(m - x, 0.0)
        threshold = -alpha * (m - target)
        values.append(oracle.value_and_gradient(observations, threshold, p)[0])
    return min(values, default=np.inf)


def finite_cvar_lower_bound(arms, alpha):
    cvars = np.array([lower_cvar(a.values, alpha, a.probabilities) for a in arms])
    target = cvars.max()
    terms = []
    for arm, cvar in zip(arms, cvars):
        gap = target - cvar
        if gap > 0:
            divergence = finite_cvar_kinf(arm.values, arm.probabilities, target, alpha)
            terms.append(gap / divergence)
    return float(sum(terms))
