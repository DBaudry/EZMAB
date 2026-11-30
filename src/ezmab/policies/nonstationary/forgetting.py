"""Compatibility imports; policies are organized by setting and family."""

from ezmab.policies.nonstationary._base import _ForgettingPolicy
from ezmab.policies.nonstationary.sampling.thompson import (
    _ForgettingTS,
    SlidingWindowThompsonSampling,
    DiscountedThompsonSampling,
)
from ezmab.policies.nonstationary.optimism.ucb import (
    _ForgettingUCB,
    SlidingWindowUCB,
    DiscountedUCB,
    SlidingWindowKLUCB,
    DiscountedKLUCB,
)
from ezmab.policies.nonstationary.exploration.index import ForgettingIndexPolicy
