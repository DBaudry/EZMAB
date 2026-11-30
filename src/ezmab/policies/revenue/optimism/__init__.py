"""Policies organized by setting and action rule."""

from ezmab.policies.revenue.optimism.allocation import (
    RevenueBanditPolicy,
    FairRevenuePolicy,
)

__all__ = ["RevenueBanditPolicy", "FairRevenuePolicy"]
