"""Finite-action linear bandits with a shared Gaussian parameter."""

from .gaussian import (
    LinearThompsonSampling,
    LinearUCB,
    LinearBayesUCB,
    LinearGPUCB,
    LinearVIDS,
)

__all__ = [
    "LinearThompsonSampling",
    "LinearUCB",
    "LinearBayesUCB",
    "LinearGPUCB",
    "LinearVIDS",
]
