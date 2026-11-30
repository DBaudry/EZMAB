"""Revenue estimates, minimum allocations, and log-barrier simplex solver."""

from dataclasses import dataclass
import numpy as np
from scipy.optimize import brentq
from .._validation import finite_float
from .confidence import KLConfidence
from .divergences import BernoulliKL


def maxlog(scores):
    """argmax_p sum(log p) + scores @ p on the probability simplex."""
    r = np.asarray(scores, float)
    if r.ndim != 1 or not r.size or not np.all(np.isfinite(r)):
        raise ValueError("scores must be a nonempty finite vector")
    shifted = r - r.max()
    root = brentq(lambda z: np.sum(1 / (z - shifted)) - 1, 1.0, len(r), xtol=1e-14)
    p = 1 / (root - shifted)
    return p / p.sum()


@dataclass(frozen=True)
class RevenueEstimator:
    kind: str = "kl_ucb"
    c: float = 0.01

    def __post_init__(self):
        if self.kind not in ("greedy", "ucb", "lcb", "kl_ucb", "kl_lcb"):
            raise ValueError("unknown revenue estimator")
        if finite_float(self.c, "c") < 0:
            raise ValueError("c must be nonnegative")

    def __call__(self, stats, minimums):
        mean, counts = stats.means, stats.counts
        budget = (1 + self.c) * np.log(max(2, stats.n_observations))
        if self.kind == "greedy":
            value = mean
        elif self.kind in ("ucb", "lcb"):
            bonus = np.sqrt(
                np.divide(
                    6 * budget,
                    counts,
                    out=np.full(len(counts), np.inf),
                    where=counts > 0,
                )
            )
            value = mean + bonus if self.kind == "ucb" else mean - bonus
        else:
            confidence = KLConfidence(BernoulliKL())
            value = np.array(
                [
                    confidence(m, n, 3 * budget) if n else 1.0
                    for m, n in zip(mean, counts)
                ]
            )
            if self.kind == "kl_lcb":
                value = np.array(
                    [
                        1 - confidence(1 - m, n, 3 * budget) if n else 0.0
                        for m, n in zip(mean, counts)
                    ]
                )
        return np.clip(value, minimums, 1.0)


@dataclass(frozen=True)
class MinimumRevenueAllocation:
    """Minimum-revenue estimates define a sub-probability allocation.

    FairRevenuePolicy assigns its remaining mass with an exploitation rule.
    normalize=False attempts KL optimism before normalizing an excess request.
    """

    estimator: object = RevenueEstimator("greedy")
    normalize: bool = True

    def __call__(self, stats, minimums):
        estimate = np.asarray(self.estimator(stats, minimums), float)
        q = np.divide(
            minimums, estimate, out=np.zeros_like(estimate), where=minimums > 0
        )
        if q.sum() > 1 and not self.normalize:
            optimistic = RevenueEstimator()(stats, minimums)
            q_optimistic = np.divide(
                minimums, optimistic, out=np.zeros_like(estimate), where=minimums > 0
            )
            if q_optimistic.sum() < 1:
                return q_optimistic
        return q / q.sum() if q.sum() >= 1 else q
