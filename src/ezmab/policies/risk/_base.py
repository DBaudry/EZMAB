"""CVaR policies for the lower reward tail (known [0,1] support by default)."""

import numpy as np
from ezmab._validation import finite_float
from ezmab.components import BoundedSupport
from ezmab.evaluation.risk import lower_cvar, risk_level
from ezmab.policies.base import Policy


class _CVaRPolicy(Policy):
    def __init__(self, n_arms, alpha=0.1, *, support=BoundedSupport()):
        super().__init__(n_arms, store_history=True)
        self.risk_level = risk_level(alpha)
        self.support = support

    def update(self, arm, reward):
        reward = finite_float(reward, "reward")
        self.support.validate(reward)
        super().update(arm, reward)

    def empirical_cvars(self):
        return np.array(
            [
                lower_cvar(self.stats.history.values(a), self.risk_level)
                for a in range(self.n_arms)
            ]
        )
