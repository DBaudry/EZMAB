"""Policies for changing environments and bounded adversarial rewards."""

from ezmab.policies.nonstationary.sampling.thompson import (
    SlidingWindowThompsonSampling,
    DiscountedThompsonSampling,
)
from ezmab.policies.nonstationary.optimism.ucb import (
    SlidingWindowUCB,
    DiscountedUCB,
    SlidingWindowKLUCB,
    DiscountedKLUCB,
)
from ezmab.policies.nonstationary.adversarial.exp3 import EXP3S, RestartedEXP3
from ezmab.policies.nonstationary.optimism.detection import CUSUMUCB, MonitoredUCB
from ezmab.policies.nonstationary.subsampling.sda import SlidingWindowSDA
from ezmab.policies.mab.subsampling.limited_memory import LimitedMemorySDA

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
from ezmab.policies.nonstationary.exploration.index import ForgettingIndexPolicy

__all__ += ["ForgettingIndexPolicy"]
