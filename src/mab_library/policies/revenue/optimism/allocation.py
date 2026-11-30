"""One-pull revenue policies, including paper and archived implementations."""

import numpy as np
from mab_library.components.revenue import RevenueEstimator, MinimumRevenueAllocation
from mab_library.policies.base import _random_argmax
from mab_library.policies.revenue._base import _RevenuePolicy


class RevenueBanditPolicy(_RevenuePolicy):
    """Archived Bandit rule; the estimator can be greedy, UCB or KL-UCB."""

    def __init__(self, n_arms, minimum_revenues, *, estimator=None):
        super().__init__(n_arms, minimum_revenues)
        self.estimator = estimator or RevenueEstimator()

    def _allocation(self, rng):
        return np.eye(self.n_arms)[
            _random_argmax(self.estimator(self.stats, self.minimum_revenues), rng)
        ]


class FairRevenuePolicy(RevenueBanditPolicy):
    def __init__(
        self, n_arms, minimum_revenues, *, fair_allocation=None, estimator=None
    ):
        super().__init__(n_arms, minimum_revenues, estimator=estimator)
        self.fair_allocation = fair_allocation or MinimumRevenueAllocation()

    def _allocation(self, rng):
        unpulled = self._unpulled_arm()
        if unpulled is not None:
            return np.eye(self.n_arms)[unpulled]
        q = self.fair_allocation(self.stats, self.minimum_revenues)
        best = _random_argmax(self.estimator(self.stats, self.minimum_revenues), rng)
        q[best] += max(0, 1 - q.sum())
        return q / q.sum()
