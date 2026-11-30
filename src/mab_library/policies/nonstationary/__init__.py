"""Policies for changing environments and bounded adversarial rewards."""

from .forgetting import (
    SlidingWindowThompsonSampling,
    DiscountedThompsonSampling,
    SlidingWindowUCB,
    DiscountedUCB,
    SlidingWindowKLUCB,
    DiscountedKLUCB,
)
from .adversarial import EXP3S, RestartedEXP3
from .detection import CUSUMUCB, MonitoredUCB
from .subsampling import SlidingWindowSDA, LimitedMemorySDA

__all__ = [
    "SlidingWindowThompsonSampling",
    "DiscountedThompsonSampling",
    "SlidingWindowUCB",
    "DiscountedUCB",
    "SlidingWindowKLUCB",
    "DiscountedKLUCB",
    "EXP3S",
    "RestartedEXP3",
    "CUSUMUCB",
    "MonitoredUCB",
    "SlidingWindowSDA",
    "LimitedMemorySDA",
]
from .forgetting import ForgettingIndexPolicy

__all__ += ["ForgettingIndexPolicy"]
