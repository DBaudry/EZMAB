"""Lower-tail CVaR of rewards, with fractional probability at the quantile."""

import numpy as np
from scipy.integrate import quad
from scipy.optimize import brentq
from scipy.stats import norm

from .._validation import finite_float
from ..distributions import Bernoulli, Gaussian
from ..distributions.catalog import (
    FiniteSupport,
    Mixture,
    NegativeExponential,
    ClippedGaussian,
)


def risk_level(alpha):
    alpha = finite_float(alpha, "alpha")
    if not 0 < alpha <= 1:
        raise ValueError("alpha must lie in (0,1]")
    return alpha


def lower_cvar(values, alpha, weights=None):
    """Average of the worst alpha probability mass, including partial atoms.

    alpha=1 is the mean; alpha close to zero focuses on the worst rewards.
    This convention maximizes reward CVaR, rather than minimizing loss CVaR.
    """
    alpha = risk_level(alpha)
    x = np.asarray(values, dtype=float)
    if x.ndim != 1 or not x.size or not np.all(np.isfinite(x)):
        raise ValueError("CVaR requires a nonempty finite reward vector")
    w = np.ones(x.size) if weights is None else np.asarray(weights, dtype=float)
    if (
        w.shape != x.shape
        or not np.all(np.isfinite(w))
        or np.any(w < 0)
        or not np.any(w > 0)
    ):
        raise ValueError("weights must be finite, nonnegative, and have positive mass")
    if np.all(x == x[0]):
        return float(x[0])
    order = np.argsort(x, kind="stable")
    x, w = x[order], w[order] / w.max()
    w /= w.sum()
    before = np.concatenate(([0.0], np.cumsum(w)[:-1]))
    mass = np.minimum(w, np.maximum(0, alpha - before))
    # Subtract the prefix directly and normalize before multiplying rewards:
    # tiny alpha must neither cancel against a weight nor underflow in mass*x.
    return float((mass / alpha) @ x)


def distribution_cdf(law, x):
    """CDF of catalogue laws; custom laws may implement cdf(x)."""
    if isinstance(law, Bernoulli):
        return float(0 if x < 0 else 1 - law.p if x < 1 else 1)
    if isinstance(law, Gaussian):
        return float(norm.cdf(x, loc=law.mean, scale=law.std))
    if isinstance(law, FiniteSupport):
        return float(law.probabilities[law.values <= x].sum())
    if hasattr(law, "_distribution"):
        return float(law._distribution.cdf(x))
    if isinstance(law, NegativeExponential):
        return float(np.exp((x - law.loc) / law.scale) if x < law.loc else 1)
    if isinstance(law, ClippedGaussian):
        return float(
            0
            if x < law.lower
            else 1 if x >= law.upper else norm.cdf(x, loc=law.loc, scale=law.scale)
        )
    if isinstance(law, Mixture):
        return float(
            sum(
                w * distribution_cdf(c, x)
                for c, w in zip(law.components, law.weights)
                if w
            )
        )
    if callable(getattr(law, "cdf", None)):
        return float(law.cdf(x))
    raise TypeError("this reward law needs cdf(x), or explicit CVaR reference values")


def distribution_cvar(law, alpha):
    """Analytic finite/Gaussian CVaR; CDF quadrature for other catalogue laws.

    Quadrature is an explicit numerical reference calculation, never sampled
    from or supplied to the learner. For custom laws supply exact references.
    """
    alpha = risk_level(alpha)
    if isinstance(law, Bernoulli):
        return lower_cvar([0, 1], alpha, [1 - law.p, law.p])
    if isinstance(law, FiniteSupport):
        return lower_cvar(law.values, alpha, law.probabilities)
    if alpha == 1:
        return finite_float(law.mean, "mean at alpha=1")
    if isinstance(law, Gaussian):
        return float(law.mean - law.std * norm.pdf(norm.ppf(alpha)) / alpha)
    if isinstance(law, NegativeExponential):
        return float(law.loc + law.scale * (np.log(alpha) - 1))
    lower, upper = law.support
    lo = lower if np.isfinite(lower) else -1.0
    hi = upper if np.isfinite(upper) else 1.0
    for _ in range(1024):
        if distribution_cdf(law, lo) <= alpha:
            break
        lo = 2 * lo - 1
    for _ in range(1024):
        if distribution_cdf(law, hi) >= alpha:
            break
        hi = 2 * hi + 1
    if distribution_cdf(law, lo) >= alpha:
        q = lo
    else:
        q = brentq(lambda z: distribution_cdf(law, z) - alpha, lo, hi)
    shortfall, error = quad(
        lambda z: distribution_cdf(law, z), lower, q, epsabs=1e-9, limit=300
    )
    result = q - shortfall / alpha
    return finite_float(result, "reference CVaR")
