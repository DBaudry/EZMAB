"""Per-observation divergences. Policies apply the observation count once."""

from dataclasses import dataclass
from typing import Protocol

import numpy as np
from scipy.optimize import brentq
from scipy.special import xlogy

from .._validation import finite_float
from .constraints import BoundedSupport, PowerMoment


class Divergence(Protocol):
    def __call__(self, observed_mean: float, target_mean: float) -> float: ...


@dataclass(frozen=True)
class GaussianKL:
    variance: float = 1.0
    upper: float = np.inf

    def __post_init__(self):
        if finite_float(self.variance, "variance") <= 0:
            raise ValueError("variance must be positive")

    def __call__(self, x: float, y: float) -> float:
        return (x - y) ** 2 / (2 * self.variance)


@dataclass(frozen=True)
class BernoulliKL:
    upper: float = 1.0

    def validate(self, reward):
        BoundedSupport().validate(reward)

    def __call__(self, x: float, y: float) -> float:
        if not 0 <= x <= 1 or not 0 <= y <= 1:
            raise ValueError("Bernoulli means must lie in [0, 1]")
        if x == y:
            return 0.0
        if y in (0, 1):
            return np.inf
        return float(xlogy(x, x / y) + xlogy(1 - x, (1 - x) / (1 - y)))


@dataclass(frozen=True)
class ExponentialKL:
    """KL of exponentials parameterized by their means, not their rates."""

    upper: float = np.inf

    def validate(self, reward):
        if reward <= 0:
            raise ValueError("exponential observations must be positive")

    def __call__(self, x: float, y: float) -> float:
        if x <= 0 or y <= 0:
            raise ValueError("exponential means must be positive")
        ratio = x / y
        return float(ratio - 1 - np.log(ratio))


@dataclass(frozen=True)
class PoissonKL:
    upper: float = np.inf

    def validate(self, reward):
        if reward < 0 or reward != int(reward):
            raise ValueError("Poisson observations must be nonnegative integers")

    def __call__(self, x: float, y: float) -> float:
        if x < 0 or y < 0:
            raise ValueError("Poisson means must be nonnegative")
        if y == 0:
            return 0.0 if x == 0 else np.inf
        return float(xlogy(x, x / y) + y - x)


class EmpiricalDivergence(Protocol):
    """K-inf of an empirical law to a mean constraint, normalized by n."""

    def __call__(self, observations: np.ndarray, target: float) -> float: ...


@dataclass(frozen=True)
class BoundedKinf:
    """Reverse KL infimum over laws on a known interval (default [0, 1])."""

    support: BoundedSupport = BoundedSupport()

    @property
    def upper(self):
        return self.support.upper

    def __call__(self, observations, target):
        return self.value_and_gradient(observations, target)[0]

    def value_and_gradient(self, observations, target, weights=None):
        """Return K-inf and its target derivative (the optimal dual variable).

        The derivative supports the lower tangent used by FMED and FIMED.
        At the support boundary a nontrivial comparison has infinite divergence.
        """
        x = np.asarray(observations, dtype=float)
        if x.ndim != 1 or not x.size or not np.all(np.isfinite(x)):
            raise ValueError("observations must be a nonempty finite vector")
        if np.any(x < self.support.lower) or np.any(x > self.support.upper):
            raise ValueError("observations lie outside the configured support")
        if weights is None:
            average = np.mean
        else:
            w = np.asarray(weights, dtype=float)
            if (
                w.shape != x.shape
                or not np.all(np.isfinite(w))
                or np.any(w < 0)
                or w.sum() <= 0
            ):
                raise ValueError(
                    "weights must match observations and have positive finite mass"
                )
            x, w = x[w > 0], w[w > 0]
            w = w / w.sum()
            average = lambda values: np.dot(w, values)
        if target <= average(x):
            return 0.0, 0.0
        if target >= self.upper:
            return np.inf, np.inf
        delta = target - x
        hi = 1 / (self.upper - target)

        def derivative(lam):
            with np.errstate(divide="ignore", invalid="ignore"):
                return float(average(delta / (1 + lam * delta)))

        # A target obtained via running sums may differ from np.mean(x) by
        # one rounding unit. Respect the sign of the actual dual derivative.
        if derivative(0) <= 0:
            return 0.0, 0.0
        edge = np.nextafter(hi, 0.0)
        lam = hi if derivative(edge) >= 0 else brentq(derivative, 0, edge, xtol=1e-12)
        return max(0.0, float(average(np.log1p(lam * delta)))), float(lam)


@dataclass(frozen=True)
class MomentKinf:
    """Power-moment K-inf via its globally feasible convex dual.

    Requires the optional ``optimization`` extra. This enforces positivity on
    the whole real line, rather than only at the observed sample points.
    """

    constraint: PowerMoment = PowerMoment()
    solver: str = "CLARABEL"

    @property
    def upper(self):
        return (
            np.inf
            if self.constraint.centered
            else float(self.constraint.inverse(self.constraint.bound))
        )

    def __call__(self, observations, target):
        try:
            import cvxpy as cp
        except ImportError:
            raise ImportError(
                "MomentKinf requires pip install 'ezmab[optimization]'"
            ) from None

        x = np.asarray(observations, dtype=float)
        if x.ndim != 1 or not x.size or not np.all(np.isfinite(x)):
            raise ValueError("observations must be a nonempty finite vector")
        if target <= x.mean():
            return 0.0
        c = self.constraint
        if c.centered:
            x, target = x - target, 0.0
        if np.mean(c.h(x - x.mean() if c.centered else x)) > c.bound:
            # The empirical distribution is outside the model class: explore it.
            return 0.0
        if not c.centered and target >= self.upper:
            return np.inf
        lam, eta = cp.Variable(nonneg=True), cp.Variable(nonneg=True)
        q = c.power / (c.power - 1)
        penalty = (
            (c.power - 1) * c.power ** (-q) * cp.perspective(cp.power(lam, q), eta)
        )
        positivity = 1 + lam * target - eta * c.bound - penalty
        terms = 1 + lam * (target - x) + eta * (c.h(x) - c.bound)
        problem = cp.Problem(
            cp.Maximize(cp.sum(cp.log(terms)) / x.size), [positivity >= 0]
        )
        value = problem.solve(solver=self.solver)
        if problem.status not in (cp.OPTIMAL, cp.OPTIMAL_INACCURATE) or value is None:
            raise RuntimeError(f"moment K-inf solver failed: {problem.status}")
        return max(0.0, float(value))


@dataclass(frozen=True)
class AffineDivergence:
    """Apply a mean divergence after an increasing affine reward transform.

    Defaults give Rademacher KL by mapping [-1,1] to Bernoulli means [0,1].
    """

    divergence: object = BernoulliKL()
    scale: float = 0.5
    offset: float = 0.5

    def __post_init__(self):
        if finite_float(self.scale, "scale") <= 0:
            raise ValueError("scale must be positive")
        finite_float(self.offset, "offset")

    @property
    def upper(self):
        return (getattr(self.divergence, "upper", np.inf) - self.offset) / self.scale

    def validate(self, reward):
        reward = finite_float(reward, "reward")
        if hasattr(self.divergence, "validate"):
            self.divergence.validate(self.scale * reward + self.offset)

    def __call__(self, x, y):
        return self.divergence(
            self.scale * x + self.offset, self.scale * y + self.offset
        )
