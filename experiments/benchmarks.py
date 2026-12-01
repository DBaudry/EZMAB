"""Deterministic comparators for paper figures, independent of policy code."""

import numpy as np
from ezmab.components import BoundedKinf, UpperBoundedSupport
from ezmab.evaluation.risk import lower_cvar


def sgb_two_arm_bound(steps, gap, eta):
    """SGB Theorem 1 for two arms with rewards in [-1,1]."""
    from scipy.special import hyp1f1

    c_eta = float(hyp1f1(1, 3, 2 * eta))
    if eta <= 0 or gap <= eta * c_eta:
        raise ValueError("The bound requires eta > 0 and eta*C_eta < gap")
    return np.log1p(4 * eta * gap * np.asarray(steps)) / (2 * eta) + gap / (
        2 * eta * (gap - eta * c_eta)
    )


def confidence_inversion_diagnostic():
    """Counterexample to the companion code's one-sided stopping condition.

    Binary observations let Bernoulli KL evaluate empirical K-inf exactly.
    This diagnostic is not an alternative policy or a recommended solver.
    """
    from ezmab.components import BernoulliKL
    from ezmab.components.confidence import invert_divergence

    mean, count, time = 0.5, 2000, 2000
    level = float((np.log(time) + 3 * np.log(np.log(time))) / count)
    divergence = lambda target: BernoulliKL()(mean, target)
    correct = invert_divergence(mean, level, divergence, upper=1.0)
    low, high = mean, 1.0
    candidate = (low + high) / 2
    value = divergence(candidate)
    stopped = abs(level - value) <= 1e-9
    while not stopped:
        if value <= level:
            low = candidate
        else:
            high = candidate
        candidate = (low + high) / 2
        value = divergence(candidate)
        stopped = level - value <= 1e-9 or high - low <= 1e-9
    return {
        "citation": "fast2023",
        "observations": {"zeros": 1000, "ones": 1000},
        "time": time,
        "level": level,
        "converged_index": correct,
        "converged_divergence": divergence(correct),
        "companion_index": candidate,
        "companion_divergence": value,
        "finding": "The companion loop stops after an overshoot: its returned index violates the stated confidence budget. This is a deterministic solver counterexample, not a Monte Carlo comparison.",
    }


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
