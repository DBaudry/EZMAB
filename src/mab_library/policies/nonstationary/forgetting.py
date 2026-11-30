"""Compatibility imports; policies are organized by setting and family."""

from mab_library.policies.nonstationary._base import _ForgettingPolicy
from mab_library.policies.nonstationary.sampling.thompson import (
    _ForgettingTS,
    SlidingWindowThompsonSampling,
    DiscountedThompsonSampling,
)
from mab_library.policies.nonstationary.optimism.ucb import (
    _ForgettingUCB,
    SlidingWindowUCB,
    DiscountedUCB,
    SlidingWindowKLUCB,
    DiscountedKLUCB,
)
from mab_library.policies.nonstationary.exploration.index import ForgettingIndexPolicy
