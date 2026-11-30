"""Information-ratio optimization and posterior optimal-arm moments."""

import numpy as np
from scipy.integrate import trapezoid
from scipy.special import rel_entr
from scipy.stats import beta, norm
from .posteriors import GaussianPosterior, BetaBernoulliPosterior


def information_ratio_allocation(delta, information, *, randomized=True):
    """Minimize (p @ delta)^2 / (p @ information) over two-point mixtures.

    This is exact for a finite arm set: an optimal IDS allocation has support
    of at most two arms. Zero regret scores zero even at zero information;
    if every information gain is zero we choose a minimum-regret action.
    """
    d, g = np.asarray(delta, float), np.asarray(information, float)
    if (
        d.ndim != 1
        or not d.size
        or g.shape != d.shape
        or not np.all(np.isfinite(d))
        or not np.all(np.isfinite(g))
    ):
        raise ValueError("regret and information must be finite arm vectors")
    if np.any(d < -1e-10) or np.any(g < -1e-10):
        raise ValueError("regret and information must be nonnegative")
    d, g = np.maximum(d, 0), np.maximum(g, 0)
    if not np.any(g > 0) or np.any(d == 0):
        p = (d == d.min()).astype(float)
        return p / p.sum()

    def ratio(regret, gain):
        return regret * regret / gain if gain > 0 else np.inf

    best = min(ratio(x, y) for x, y in zip(d, g))
    p = np.zeros(len(d))
    p[int(np.argmin([ratio(x, y) for x, y in zip(d, g)]))] = 1
    if not randomized:
        return p
    for i in range(len(d)):
        for j in range(i):
            a, b = d[i] - d[j], g[i] - g[j]
            if a * b == 0:
                continue
            q = (b * d[j] - 2 * a * g[j]) / (a * b)
            if 0 < q < 1:
                score = ratio(d[j] + q * a, g[j] + q * b)
                if score < best:
                    best = score
                    p.fill(0)
                    p[i], p[j] = q, 1 - q
    return p


def sample_optimal_moments(draws):
    """Return p*(a), E[theta_k|a*], E[theta_k] from K by M samples."""
    draws = np.asarray(draws, float)
    if draws.ndim != 2 or not draws.size or not np.all(np.isfinite(draws)):
        raise ValueError("posterior draws must be a nonempty finite K by M array")
    winners = np.argmax(draws, axis=0)
    p = np.bincount(winners, minlength=draws.shape[0]) / draws.shape[1]
    mean = draws.mean(axis=1)
    conditional = np.tile(mean[:, None], (1, len(p)))
    for arm in np.flatnonzero(p):
        conditional[:, arm] = draws[:, winners == arm].mean(axis=1)
    return p, conditional, mean


def grid_optimal_moments(posterior, stats, grid_size=1001, grid_range=10.0):
    """Independent conjugate posteriors, using trapezoidal quadrature.

    G_k(x)=E[theta_k 1(theta_k<=x)] is analytic, avoiding nested numerical
    integrals. A finite Gaussian range introduces explicit quadrature error.
    """
    if isinstance(posterior, BetaBernoulliPosterior):
        a, b = posterior.parameters(stats)
        # Midpoints avoid singular Beta densities at the endpoints.
        x = (np.arange(grid_size) + 0.5) / grid_size
        density = beta.pdf(x[None, :], a[:, None], b[:, None])
        cdf = beta.cdf(x[None, :], a[:, None], b[:, None])
        mean = a / (a + b)
        partial = mean[:, None] * beta.cdf(x[None, :], (a + 1)[:, None], b[:, None])
    elif isinstance(posterior, GaussianPosterior):
        mean, var = posterior.parameters(stats)
        std = np.sqrt(var)
        x = np.linspace(
            np.min(mean - grid_range * std), np.max(mean + grid_range * std), grid_size
        )
        density = norm.pdf(x[None, :], mean[:, None], std[:, None])
        cdf = norm.cdf(x[None, :], mean[:, None], std[:, None])
        partial = mean[:, None] * cdf - var[:, None] * density
    else:
        raise TypeError("grid moments require Gaussian or Beta-Bernoulli posteriors")
    n = len(mean)
    p, numerator = np.zeros(n), np.zeros((n, n))
    for winner in range(n):
        others = [j for j in range(n) if j != winner]
        product = np.prod(cdf[others], axis=0) if others else np.ones(len(x))
        base = density[winner] * product
        p[winner] = trapezoid(base, x)
        numerator[winner, winner] = trapezoid(x * base, x)
        for arm in others:
            rest = [j for j in others if j != arm]
            product = np.prod(cdf[rest], axis=0) if rest else np.ones(len(x))
            numerator[arm, winner] = trapezoid(
                density[winner] * product * partial[arm], x
            )
    if p.sum() < 0.9:
        raise ValueError(
            "posterior quadrature lost too much mass; increase grid_size or use sampling"
        )
    conditional = np.divide(
        numerator,
        p[None, :],
        out=np.tile(mean[:, None], (1, n)),
        where=p[None, :] > 1e-15,
    )
    return p / p.sum(), conditional, mean


def information_scores(p, conditional, mean, *, variance=True):
    delta = np.maximum(p @ np.diag(conditional) - mean, 0)
    if variance:
        gain = ((conditional - mean[:, None]) ** 2) @ p
    else:
        c = np.clip(conditional, 0, 1)
        m = np.clip(mean, 1e-15, 1 - 1e-15)[:, None]
        gain = (rel_entr(c, m) + rel_entr(1 - c, 1 - m)) @ p
    return delta, np.maximum(gain, 0)
