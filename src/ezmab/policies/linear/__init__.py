"""Finite-action linear bandits with a shared Gaussian parameter."""

from ezmab.policies.linear.sampling.thompson import LinearThompsonSampling
from ezmab.policies.linear.optimism.gaussian import (
    LinearUCB,
    LinearBayesUCB,
    LinearGPUCB,
)
from ezmab.policies.linear.information.ids import LinearVIDS

__all__ = [
    "LinearThompsonSampling",
    "LinearUCB",
    "LinearBayesUCB",
    "LinearGPUCB",
    "LinearVIDS",
]
