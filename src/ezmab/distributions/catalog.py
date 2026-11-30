"""Scalar reward laws for bandit simulation.

All sampling uses the caller's Generator. Parameters describe the actual law;
reported moments include truncation, clipping and between-component variance.
"""

import numpy as np
from scipy import stats

from .._validation import finite_float
from .gaussian import Gaussian


def _positive(value, name):
    value = finite_float(value, name)
    if value <= 0:
        raise ValueError(f"{name} must be positive")
    return value


class _ScipyReward:
    def __init__(self, distribution):
        self._distribution = distribution

    @property
    def mean(self):
        return float(self._distribution.mean())

    @property
    def variance(self):
        return float(self._distribution.var())

    @property
    def support(self):
        return tuple(float(x) for x in self._distribution.support())

    def sample(self, rng, size=None):
        result = self._distribution.rvs(size=size, random_state=rng)
        return float(result) if size is None else np.asarray(result, dtype=float)


class Beta(_ScipyReward):
    def __init__(self, alpha, beta):
        super().__init__(stats.beta(_positive(alpha, "alpha"), _positive(beta, "beta")))


class LogNormal(_ScipyReward):
    """log(X) ~ Normal(log_mean, log_std**2)."""

    def __init__(self, log_mean=0.0, log_std=1.0):
        super().__init__(stats.lognorm(_positive(log_std, "log_std"),
                                      scale=np.exp(finite_float(log_mean, "log_mean"))))


class Exponential(_ScipyReward):
    def __init__(self, scale=1.0):
        super().__init__(stats.expon(scale=_positive(scale, "scale")))


class NegativeExponential:
    def __init__(self, scale=1.0, loc=0.0):
        self.scale = _positive(scale, "scale")
        self.loc = finite_float(loc, "loc")

    @property
    def mean(self):
        return self.loc - self.scale

    @property
    def variance(self):
        return self.scale ** 2

    @property
    def support(self):
        return (-np.inf, self.loc)

    def sample(self, rng, size=None):
        return self.loc - rng.exponential(self.scale, size=size)


class Poisson(_ScipyReward):
    def __init__(self, rate=1.0):
        rate = finite_float(rate, "rate")
        if rate < 0:
            raise ValueError("rate must be nonnegative")
        super().__init__(stats.poisson(rate))


class Pareto(_ScipyReward):
    """Type I Pareto: support [scale, infinity), mean shape*scale/(shape-1)."""

    def __init__(self, shape, scale=1.0):
        super().__init__(stats.pareto(_positive(shape, "shape"), scale=_positive(scale, "scale")))


class Lomax(_ScipyReward):
    """Shifted Pareto: support [0, infinity); NumPy's pareto sampling law."""

    def __init__(self, shape, scale=1.0):
        super().__init__(stats.lomax(_positive(shape, "shape"), scale=_positive(scale, "scale")))


class Uniform(_ScipyReward):
    def __init__(self, lower=0.0, upper=1.0):
        lower, upper = finite_float(lower, "lower"), finite_float(upper, "upper")
        if lower >= upper:
            raise ValueError("lower must be less than upper")
        super().__init__(stats.uniform(loc=lower, scale=upper - lower))


class GeneralizedNormal(_ScipyReward):
    def __init__(self, shape=2.0, loc=0.0, scale=1.0):
        super().__init__(stats.gennorm(_positive(shape, "shape"),
                                     loc=finite_float(loc, "loc"), scale=_positive(scale, "scale")))


class AsymmetricLaplace(_ScipyReward):
    def __init__(self, asymmetry=1.0, loc=0.0, scale=1.0):
        super().__init__(stats.laplace_asymmetric(_positive(asymmetry, "asymmetry"),
                                                loc=finite_float(loc, "loc"), scale=_positive(scale, "scale")))


class TruncatedGaussian(_ScipyReward):
    """Conditional Gaussian on [lower, upper]; loc is the untruncated mean."""

    def __init__(self, loc=0.0, scale=1.0, lower=0.0, upper=1.0):
        loc, scale = finite_float(loc, "loc"), _positive(scale, "scale")
        if np.isnan(lower) or np.isnan(upper) or lower >= upper:
            raise ValueError("lower must be less than upper")
        super().__init__(stats.truncnorm((lower-loc)/scale, (upper-loc)/scale, loc=loc, scale=scale))


class ClippedGaussian:
    """Gaussian clipped to an interval, including atoms at finite endpoints.

    This is the sampling law called ArmTG in the CVaR and SDA repositories.
    ``upper=0, lower=-inf`` reproduces ArmRTG.
    """

    def __init__(self, loc=0.0, scale=1.0, lower=0.0, upper=1.0):
        self.loc, self.scale = finite_float(loc, "loc"), _positive(scale, "scale")
        if np.isnan(lower) or np.isnan(upper) or lower >= upper:
            raise ValueError("lower must be less than upper")
        self.lower, self.upper = float(lower), float(upper)
        a, b = (lower-loc)/scale, (upper-loc)/scale
        pa, pb = stats.norm.cdf(a), stats.norm.sf(b)
        phi_a, phi_b = stats.norm.pdf(a), stats.norm.pdf(b)
        mass = stats.norm.cdf(b) - stats.norm.cdf(a)
        first = loc * mass + scale * (phi_a - phi_b)
        second = (loc**2 + scale**2) * mass + 2*loc*scale*(phi_a-phi_b)
        second += scale**2 * ((a*phi_a if np.isfinite(a) else 0) - (b*phi_b if np.isfinite(b) else 0))
        if np.isfinite(lower):
            first += lower * pa
            second += lower**2 * pa
        if np.isfinite(upper):
            first += upper * pb
            second += upper**2 * pb
        self.mean = float(first)
        self.variance = float(max(0, second - first**2))

    @property
    def support(self):
        return self.lower, self.upper

    def sample(self, rng, size=None):
        x = np.clip(rng.normal(self.loc, self.scale, size=size), self.lower, self.upper)
        return float(x) if size is None else x


class FiniteSupport:
    """Categorical scalar rewards on an explicit finite support."""

    def __init__(self, values, probabilities=None):
        values = np.asarray(values, dtype=float)
        if values.ndim != 1 or not values.size or not np.all(np.isfinite(values)):
            raise ValueError("values must be a nonempty finite vector")
        p = np.full(values.size, 1/values.size) if probabilities is None else np.asarray(probabilities, dtype=float)
        if p.shape != values.shape or not np.all(np.isfinite(p)) or np.any(p < 0) or not np.isclose(p.sum(), 1):
            raise ValueError("probabilities must be nonnegative, match values and sum to one")
        self.values, self.probabilities = values.copy(), (p / p.sum()).copy()
        self.values.setflags(write=False)
        self.probabilities.setflags(write=False)

    @property
    def mean(self):
        return float(self.values @ self.probabilities)

    @property
    def variance(self):
        return float((self.values-self.mean)**2 @ self.probabilities)

    @property
    def support(self):
        positive = self.values[self.probabilities > 0]
        return float(positive.min()), float(positive.max())

    def sample(self, rng, size=None):
        return rng.choice(self.values, p=self.probabilities, size=size)


class Empirical(FiniteSupport):
    def __init__(self, observations):
        super().__init__(observations)


class Dirac(FiniteSupport):
    def __init__(self, value=0.0):
        super().__init__([finite_float(value, "value")])


class Rademacher(FiniteSupport):
    def __init__(self, mean=0.0):
        mean = finite_float(mean, "mean")
        if not -1 <= mean <= 1:
            raise ValueError("mean must lie in [-1, 1]")
        super().__init__([-1.0, 1.0], [(1-mean)/2, (1+mean)/2])


class Mixture:
    def __init__(self, components, weights=None):
        self.components = tuple(components)
        if not self.components:
            raise ValueError("mixture must contain a component")
        law = FiniteSupport(np.arange(len(self.components)), weights)
        self.weights = law.probabilities

    @property
    def mean(self):
        return float(sum(w*c.mean for w, c in zip(self.weights, self.components) if w > 0))

    @property
    def variance(self):
        m = self.mean
        if np.isinf(m):
            return np.inf
        return float(sum(w*(c.variance + (c.mean-m)**2) for w, c in zip(self.weights, self.components) if w > 0))

    @property
    def support(self):
        bounds = [c.support for w, c in zip(self.weights, self.components) if w > 0]
        return min(b[0] for b in bounds), max(b[1] for b in bounds)

    def sample(self, rng, size=None):
        if size is None:
            return float(self.components[int(rng.choice(len(self.components), p=self.weights))].sample(rng))
        indices = rng.choice(len(self.components), p=self.weights, size=size)
        values = np.empty_like(indices, dtype=float)
        for k, component in enumerate(self.components):
            mask = indices == k
            if mask.any():
                values[mask] = component.sample(rng, size=int(mask.sum()))
        return values


class GaussianMixture(Mixture):
    def __init__(self, means, stds, weights=None):
        means, stds = tuple(means), tuple(stds)
        if len(means) != len(stds):
            raise ValueError("means and stds must have the same length")
        super().__init__([Gaussian(m, s) for m, s in zip(means, stds)], weights)


class GaussianParetoTail(Mixture):
    """Density-continuous splice of a Gaussian body and Type I Pareto tail.

    The body is conditional on X <= breakpoint, and the tail starts there.
    The conditional body and replacement tail have a continuous density.
    """

    def __init__(self, loc=0.0, scale=1.0, breakpoint=2.0, shape=3.0):
        scale, breakpoint = _positive(scale, "scale"), _positive(breakpoint, "breakpoint")
        shape = _positive(shape, "shape")
        loc = finite_float(loc, "loc")
        z = (breakpoint-loc)/scale
        mass = stats.norm.cdf(z)
        tail_mass = stats.norm.pdf(z)/scale * breakpoint/shape
        super().__init__([TruncatedGaussian(loc, scale, -np.inf, breakpoint), Pareto(shape, breakpoint)],
                         np.array([mass, tail_mass])/(mass+tail_mass))


class GaussianExponentialTail(Mixture):
    def __init__(self, loc=0.0, scale=1.0, breakpoint=2.0, tail_scale=1.0):
        loc, breakpoint = finite_float(loc, "loc"), finite_float(breakpoint, "breakpoint")
        scale, tail_scale = _positive(scale, "scale"), _positive(tail_scale, "tail_scale")
        z = (breakpoint-loc)/scale
        mass, tail_mass = stats.norm.cdf(z), stats.norm.pdf(z)/scale*tail_scale
        tail = _ScipyReward(stats.expon(loc=breakpoint, scale=tail_scale))
        super().__init__([TruncatedGaussian(loc, scale, -np.inf, breakpoint), tail],
                         np.array([mass, tail_mass])/(mass+tail_mass))


def clipped_gaussian_mixture(means, stds, weights=None, *, lower=0.0, upper=1.0):
    """Mixture of clipped Gaussian reward laws."""
    means, stds = tuple(means), tuple(stds)
    if len(means) != len(stds):
        raise ValueError("means and stds must have the same length")
    return Mixture([ClippedGaussian(m, s, lower, upper) for m, s in zip(means, stds)], weights)


def conditioned_gaussian_mixture(means, stds, weights=None, *, lower=0.0, upper=1.0):
    """Condition a Gaussian mixture on an interval.

    Conditioning changes component weights as well as each component's law.
    """
    means, stds = np.asarray(means), np.asarray(stds)
    if means.ndim != 1 or means.shape != stds.shape:
        raise ValueError("means and stds must be equal-length vectors")
    components = [TruncatedGaussian(m, s, lower, upper) for m, s in zip(means, stds)]
    prior = FiniteSupport(np.arange(len(means)), weights).probabilities
    acceptance = stats.norm.cdf((upper-means)/stds) - stats.norm.cdf((lower-means)/stds)
    posterior = prior * acceptance
    if posterior.sum() <= 0:
        raise ValueError("conditioning interval has numerically zero probability")
    return Mixture(components, posterior/posterior.sum())
