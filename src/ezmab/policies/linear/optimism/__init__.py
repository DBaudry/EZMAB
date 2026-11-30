"""Policies organized by setting and action rule."""

from ezmab.policies.linear.optimism.gaussian import (
    LinearUCB,
    LinearBayesUCB,
    LinearGPUCB,
)

__all__ = ["LinearUCB", "LinearBayesUCB", "LinearGPUCB"]
