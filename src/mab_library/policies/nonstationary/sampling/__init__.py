"""Policies organized by setting and action rule."""

from mab_library.policies.nonstationary.sampling.thompson import (
    SlidingWindowThompsonSampling,
    DiscountedThompsonSampling,
)

__all__ = ["SlidingWindowThompsonSampling", "DiscountedThompsonSampling"]
