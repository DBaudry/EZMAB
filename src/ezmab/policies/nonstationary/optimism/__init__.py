"""Policies organized by setting and action rule."""

from ezmab.policies.nonstationary.optimism.ucb import (
    SlidingWindowUCB,
    DiscountedUCB,
    SlidingWindowKLUCB,
    DiscountedKLUCB,
)
from ezmab.policies.nonstationary.optimism.detection import CUSUMUCB, MonitoredUCB

__all__ = [
    "SlidingWindowUCB",
    "DiscountedUCB",
    "SlidingWindowKLUCB",
    "DiscountedKLUCB",
    "CUSUMUCB",
    "MonitoredUCB",
]
