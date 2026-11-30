"""Two-asset portfolio updates for the online empirical-divergence policies."""

from dataclasses import dataclass
import numpy as np

from .._validation import finite_float, integer


@dataclass(frozen=True)
class SoftBayes:
    """Anytime Soft-Bayes (Orseau, Lattimore and Legg, 2017).

    ``rate_multiplier`` is the r inside sqrt(r*log(2)/(4*n)). The optional
    ``normalize_rate`` uses eta/(1+eta), as in the fast-bandit paper's code.
    This component is stateless; the policy owns the allocation and counts.
    """

    rate_multiplier: float = 1.0
    normalize_rate: bool = False

    def __post_init__(self):
        if finite_float(self.rate_multiplier, "rate_multiplier") <= 0:
            raise ValueError("rate_multiplier must be positive")
        if not self.normalize_rate and self.rate_multiplier > 4 / np.log(2):
            raise ValueError("large rates require normalize_rate=True")

    def rate(self, n):
        eta = np.sqrt(self.rate_multiplier * np.log(2) / (4 * n))
        return eta / (1 + eta) if self.normalize_rate else eta

    def __call__(self, allocation, payoff, count):
        count = integer(count, "count", minimum=1)
        allocation = finite_float(allocation, "allocation")
        payoff = finite_float(payoff, "payoff")
        if not 0 <= allocation <= 1 or payoff < 0:
            raise ValueError("allocation must be in [0,1] and payoff nonnegative")
        wealth = 1 - allocation + allocation * payoff
        if wealth <= 0:
            raise ValueError("portfolio wealth must be positive")
        eta, following = self.rate(count), self.rate(count + 1)
        updated = allocation * (1 - eta + eta * payoff / wealth)
        return float(
            np.clip(updated * following / eta + 0.5 * (1 - following / eta), 0, 1)
        )
