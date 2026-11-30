"""Policies organized by setting and action rule."""

from mab_library.policies.revenue.optimism.allocation import (
    RevenueBanditPolicy,
    FairRevenuePolicy,
)

__all__ = ["RevenueBanditPolicy", "FairRevenuePolicy"]
