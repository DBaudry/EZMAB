"""Non-bandit appendix diagnostics and finite-horizon extreme benchmarks."""

from functools import lru_cache
import json

import numpy as np
from scipy.integrate import quad
from scipy.special import gammaln
from scipy.stats import norm, expon, lognorm, gennorm, binom

from ezmab.components import (
    BoundedKinf,
    UpperBoundedSupport,
    GaussianKL,
    ExponentialKL,
    BernoulliKL,
)
from ezmab.state.maxima import SuffixMaxima
from ._models import distribution


@lru_cache(maxsize=4)
def _quantile_condition(model, length):
    # Probability quadrature integrates the continuous lower tail; the upper
    # alpha mass is replaced by its conditional mean, exactly as T_alpha.
    u, w = np.polynomial.legendre.leggauss(512)
    u, w = (u + 1) / 2, w / 2
    law = norm() if model == "gaussian" else expon(scale=2)
    target = 1.0 if model == "gaussian" else 3.0
    expected_shortfall = target * law.cdf(target) - law.expect(lambda x: x, ub=target)
    true_kl = 0.5 if model == "gaussian" else ExponentialKL()(2.0, 3.0)
    rhos = np.linspace(0.05, 5 if model == "gaussian" else 15, length)
    alphas = np.linspace(0.01, 0.5, length)

    def value(alpha, rho):
        q = law.ppf(1 - alpha)
        tail_mean = law.expect(lambda x: x, lb=q) / alpha
        x = np.r_[law.ppf((1 - alpha) * u), tail_mean]
        weights = np.r_[(1 - alpha) * w, alpha]
        upper = max(tail_mean, target + rho * expected_shortfall)
        return BoundedKinf(UpperBoundedSupport(upper)).value_and_gradient(
            x, target, weights
        )[0]

    return {
        "rho": rhos,
        "alpha": alphas,
        "kinf_vary_rho": np.array([value(0.05, r) for r in rhos]),
        "kinf_vary_alpha": np.array(
            [value(a, 1 if model == "gaussian" else 8) for a in alphas]
        ),
        "model_kinf": np.full(length, true_kl),
    }


def trajectory(problem, horizon, seed, steps):
    kind = problem["kind"]
    if kind == "quantile_condition":
        # This figure is deterministic quadrature, not 100 random experiments.
        return _quantile_condition(problem["model"], len(steps))
    rng = np.random.default_rng(np.random.SeedSequence(seed).spawn(2)[0])
    law = distribution(problem["arms"][0])
    observations = law.sample(rng, size=horizon)
    if kind == "suffix_storage":
        stack, saved, harmonic = SuffixMaxima(), [], []
        h, wanted = 0.0, set(steps)
        for n, value in enumerate(observations, 1):
            stack.append(value)
            h += 1 / n
            if n in wanted:
                saved.append(stack.retained_count)
                harmonic.append(h)
        return {
            "stored_values": np.array(saved),
            "harmonic_prediction": np.array(harmonic),
        }
    target = problem["target"]
    oracle = {
        "gaussian": GaussianKL(),
        "exponential": ExponentialKL(),
        "bernoulli": BernoulliKL(),
    }[problem["model"]]
    values = []
    for n in steps:
        x = observations[:n]
        # The observed maximum, rather than a known bound, defines this figure.
        values.append(BoundedKinf(UpperBoundedSupport(float(x.max())))(x, target))
    return {
        "empirical_kinf": np.array(values),
        "model_kinf": np.full(len(steps), oracle(law.mean, target)),
    }


@lru_cache(maxsize=64)
def extreme_oracle(encoded, horizon):
    """Return E[max of T dominant draws] and F_max(E[max])."""
    spec = json.loads(encoded)
    name, p = spec["distribution"], spec.get("parameters", {})
    if name == "Pareto":
        a, scale = p["shape"], p.get("scale", 1.0)
        expected = scale * np.exp(
            gammaln(horizon + 1) + gammaln(1 - 1 / a) - gammaln(horizon + 1 - 1 / a)
        )
        log_cdf = np.log1p(-((scale / expected) ** a))
    elif name == "Exponential":
        scale = p.get("scale", 1.0)
        expected = scale * np.sum(1 / np.arange(1, horizon + 1))
        log_cdf = np.log1p(-np.exp(-expected / scale))
    elif name == "Mixture":
        # The paper's heavy-tail/Dirac example: condition on the number of
        # active Pareto draws, including the zero-active atom.
        weights = p["weights"]
        a = p["components"][1]["parameters"]["shape"]
        n = np.arange(1, horizon + 1)
        means = np.exp(gammaln(n + 1) + gammaln(1 - 1 / a) - gammaln(n + 1 - 1 / a))
        expected = float(binom.pmf(n, horizon, weights[1]) @ means)
        log_cdf = np.log1p(-weights[1] * expected ** (-a))
    else:
        if name == "Gaussian":
            law = norm(loc=p.get("mean", 0), scale=p.get("std", 1))
        elif name == "LogNormal":
            law = lognorm(s=p["log_std"], scale=np.exp(p["log_mean"]))
        elif name == "GeneralizedNormal":
            law = gennorm(beta=p["shape"], loc=p.get("loc", 0), scale=p.get("scale", 1))
        else:
            raise ValueError(f"no extreme benchmark for {name}")
        # If U~Uniform, F^-1(U^(1/T)) has the maximum distribution. isf and
        # expm1 avoid catastrophic cancellation at high quantiles.
        expected = quad(
            lambda u: law.isf(-np.expm1(np.log(u) / horizon)),
            0,
            1,
            epsabs=1e-7,
            epsrel=1e-7,
            limit=500,
        )[0]
        log_cdf = law.logcdf(expected)
    return float(expected), float(np.exp(horizon * log_cdf))
