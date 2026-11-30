"""One-pull revenue policies, including paper and archived implementations."""

import numpy as np
from mab_library._validation import arm_index
from mab_library.components.constraints import BoundedSupport
from mab_library.policies.base import Policy


class _RevenuePolicy(Policy):
    def __init__(self, n_arms, minimum_revenues):
        super().__init__(n_arms)
        limits = np.asarray(minimum_revenues, float)
        if (
            limits.shape != (n_arms,)
            or not np.all(np.isfinite(limits))
            or np.any(limits < 0)
            or limits.sum() > 1 + 1e-12
        ):
            raise ValueError(
                "minimum_revenues must be nonnegative and sum to at most one"
            )
        self.minimum_revenues = limits.copy()
        self._pending = None
        self.last_allocation = np.full(n_arms, 1 / n_arms)

    def select(self, rng):
        if self._pending is None:
            p = np.asarray(self._allocation(rng), float)
            if (
                p.shape != (self.n_arms,)
                or not np.all(np.isfinite(p))
                or np.any(p < -1e-12)
                or not np.isclose(p.sum(), 1)
            ):
                raise ValueError("allocation must be a probability vector")
            p = np.maximum(p, 0)
            self.last_allocation = p / p.sum()
            self._pending = int(rng.choice(self.n_arms, p=self.last_allocation))
        return self._pending

    def update(self, arm, reward):
        arm = arm_index(arm, self.n_arms)
        BoundedSupport().validate(reward)
        if arm != self._pending:
            raise ValueError("update must follow select for the selected arm")
        super().update(arm, reward)
        self._pending = None

    def reset(self):
        super().reset()
        self._pending = None
        self.last_allocation.fill(1 / self.n_arms)
