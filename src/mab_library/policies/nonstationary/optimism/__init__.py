"""Policies organized by setting and action rule."""

from mab_library.policies.nonstationary.optimism.ucb import (
    SlidingWindowUCB,
    DiscountedUCB,
    SlidingWindowKLUCB,
    DiscountedKLUCB,
)
from mab_library.policies.nonstationary.optimism.detection import CUSUMUCB, MonitoredUCB

__all__ = [
    "SlidingWindowUCB",
    "DiscountedUCB",
    "SlidingWindowKLUCB",
    "DiscountedKLUCB",
    "CUSUMUCB",
    "MonitoredUCB",
]
