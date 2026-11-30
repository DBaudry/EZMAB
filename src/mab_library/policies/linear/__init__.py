"""Finite-action linear bandits with a shared Gaussian parameter."""

from mab_library.policies.linear.sampling.thompson import LinearThompsonSampling
from mab_library.policies.linear.optimism.gaussian import (
    LinearUCB,
    LinearBayesUCB,
    LinearGPUCB,
)
from mab_library.policies.linear.information.ids import LinearVIDS

__all__ = [
    "LinearThompsonSampling",
    "LinearUCB",
    "LinearBayesUCB",
    "LinearGPUCB",
    "LinearVIDS",
]
