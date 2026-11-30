"""Compatibility imports; policies are organized by setting and family."""

from ezmab.policies.revenue._base import _RevenuePolicy
from ezmab.policies.revenue.optimism.allocation import (
    RevenueBanditPolicy,
    FairRevenuePolicy,
)
from ezmab.policies.revenue.primal_dual.allocation import LagrangeBwK, BanditQ
from ezmab.policies.revenue.exploration.etc import RevenueETC, AnytimeRevenueETC
