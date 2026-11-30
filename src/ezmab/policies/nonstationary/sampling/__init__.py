"""Policies organized by setting and action rule."""

from ezmab.policies.nonstationary.sampling.thompson import (
    SlidingWindowThompsonSampling,
    DiscountedThompsonSampling,
)

__all__ = ["SlidingWindowThompsonSampling", "DiscountedThompsonSampling"]
