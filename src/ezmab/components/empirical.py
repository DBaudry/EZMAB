"""Empirical representations preserve probability mass under compression."""

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class RawEmpirical:
    def __call__(self, values):
        x = np.asarray(values, dtype=float)
        return x, np.ones(x.size)


@dataclass(frozen=True)
class FiniteEmpirical:
    def __call__(self, values):
        x, counts = np.unique(values, return_counts=True)
        return x, counts.astype(float)


@dataclass(frozen=True)
class QuantileEmpirical:
    lower: float = 0.05
    upper: float = 0.95

    def __post_init__(self):
        if not 0 <= self.lower <= self.upper <= 1:
            raise ValueError("quantiles must satisfy 0 <= lower <= upper <= 1")

    def __call__(self, values):
        x = np.sort(np.asarray(values, dtype=float))
        left, right = int(np.ceil(self.lower * len(x))), int(np.ceil(self.upper * len(x)))
        groups = [x[:left], *[x[i:i+1] for i in range(left, right)], x[right:]]
        groups = [g for g in groups if len(g)]
        return np.array([g.mean() for g in groups]), np.array([len(g) for g in groups], dtype=float)


def dirichlet_mean(values, concentration, rng):
    """A Bayesian bootstrap mean; concentrations represent empirical mass.

    Constant support is a point mass. Return its exact value so reduction
    round-off cannot create artificial winners when these draws are tied.
    Still sample the weights to preserve the policy's random stream.
    """
    weights = rng.dirichlet(np.asarray(concentration, dtype=float))
    values = np.asarray(values)
    if np.all(values == values[0]):
        return float(values[0])
    return float(weights @ values)
