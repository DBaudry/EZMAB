"""Problem families with explicit evaluation references and pull clocks."""

from bisect import bisect_right

import numpy as np

from .._validation import arm_index, finite_float, integer
from ..evaluation.risk import distribution_cvar, risk_level
from .stationary import StationaryBandit


class ExtremeBandit:
    """Independent reward laws; finite means are not needed for maxima."""

    def __init__(self, arms):
        self.arms = tuple(arms)
        if not self.arms:
            raise ValueError("at least one arm is required")
        self.n_arms = len(self.arms)

    def pull(self, arm, rng):
        return finite_float(
            self.arms[arm_index(arm, self.n_arms)].sample(rng), "reward"
        )


class CVaRBandit(ExtremeBandit):
    def __init__(self, arms, alpha=0.1, *, reference_values=None):
        super().__init__(arms)
        self.alpha = risk_level(alpha)
        values = (
            [distribution_cvar(a, self.alpha) for a in self.arms]
            if reference_values is None
            else reference_values
        )
        values = np.asarray(values, dtype=float)
        if values.shape != (self.n_arms,) or not np.all(np.isfinite(values)):
            raise ValueError("one finite CVaR reference value per arm is required")
        self._cvars = values.copy()

    @property
    def cvars(self):
        return self._cvars.copy()


class PiecewiseStationaryBandit:
    """Segments (start_pull, arms); changes occur before zero-based start_pull.

    All arms change on the same global pull clock, even when not selected.
    """

    def __init__(self, segments):
        segments = tuple(segments)
        if not segments:
            raise ValueError("segments must be nonempty")
        self.starts = tuple(integer(s, "segment start") for s, _ in segments)
        if self.starts[0] != 0 or any(
            a >= b for a, b in zip(self.starts, self.starts[1:])
        ):
            raise ValueError("segment starts must increase strictly from zero")
        self.segments = tuple(StationaryBandit(arms) for _, arms in segments)
        self.n_arms = self.segments[0].n_arms
        if any(s.n_arms != self.n_arms for s in self.segments):
            raise ValueError("all segments must have the same number of arms")
        self.reset()

    def reset(self):
        self.time = 0

    def means_at(self, time):
        time = integer(time, "time")
        return self.segments[bisect_right(self.starts, time) - 1].means

    def pull(self, arm, rng):
        segment = self.segments[bisect_right(self.starts, self.time) - 1]
        reward = segment.pull(arm, rng)
        self.time += 1
        return reward


class LinearGaussianBandit(StationaryBandit):
    def __init__(self, features, theta, observation_variance=1.0):
        from ..distributions import Gaussian

        x, theta = np.asarray(features, dtype=float), np.asarray(theta, dtype=float)
        if (
            x.ndim != 2
            or theta.shape != (x.shape[1],)
            or not np.all(np.isfinite(x))
            or not np.all(np.isfinite(theta))
        ):
            raise ValueError("features must be K by d and theta a finite d-vector")
        variance = finite_float(observation_variance, "observation_variance")
        if variance <= 0:
            raise ValueError("observation_variance must be positive")
        self.features = x.copy()
        super().__init__([Gaussian(m, np.sqrt(variance)) for m in x @ theta])


class FiniteModelBandit(StationaryBandit):
    """One hidden finite model; observations are unique scalar outcome rewards."""

    def __init__(self, likelihoods, outcomes, model=0):
        from ..distributions import FiniteSupport

        q = np.asarray(likelihoods, dtype=float)
        outcomes = np.asarray(outcomes, dtype=float)
        if (
            q.ndim != 3
            or outcomes.shape != (q.shape[2],)
            or len(np.unique(outcomes)) != len(outcomes)
        ):
            raise ValueError("likelihoods must be models by arms by unique outcomes")
        if (
            not np.all(np.isfinite(q))
            or np.any(q < 0)
            or not np.allclose(q.sum(axis=2), 1)
        ):
            raise ValueError("each model/arm outcome law must be a probability vector")
        model = arm_index(model, q.shape[0])
        super().__init__([FiniteSupport(outcomes, p) for p in q[model]])


class RevenueBandit(StationaryBandit):
    def __init__(self, arms, minimum_revenues):
        super().__init__(arms)
        self.minimum_revenues = np.asarray(minimum_revenues, dtype=float).copy()
        if (
            self.minimum_revenues.shape != (self.n_arms,)
            or not np.all(np.isfinite(self.minimum_revenues))
            or np.any(self.minimum_revenues < 0)
        ):
            raise ValueError("minimum revenues must be a nonnegative finite arm vector")
        self.oracle_allocation = revenue_oracle(self.means, self.minimum_revenues)


def revenue_oracle(means, minimum_revenues):
    means, limits = np.asarray(means), np.asarray(minimum_revenues)
    if np.any(means < 0) or np.any(means > 1) or np.any((means == 0) & (limits > 0)):
        raise ValueError(
            "revenue references require means in [0,1] and feasible constraints"
        )
    p = np.divide(limits, means, out=np.zeros_like(means, dtype=float), where=means > 0)
    if p.sum() > 1 + 1e-12:
        raise ValueError("minimum revenues are infeasible")
    p[np.argmax(means)] += max(0, 1 - p.sum())
    return p / p.sum()
