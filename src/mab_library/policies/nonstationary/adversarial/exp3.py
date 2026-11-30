"""Stable EXP3.S and restarted EXP3 on known bounded reward support."""

import numpy as np
from scipy.special import softmax
from mab_library._validation import arm_index, finite_float, integer
from mab_library.components.constraints import BoundedSupport
from mab_library.policies.base import Policy


class EXP3S(Policy):
    def __init__(self, n_arms, *, gamma=0.1, alpha=0.01, support=BoundedSupport()):
        super().__init__(n_arms)
        self.gamma, self.alpha = finite_float(gamma, "gamma"), finite_float(
            alpha, "alpha"
        )
        if not 0 < self.gamma <= 1 or self.alpha < 0:
            raise ValueError("gamma must lie in (0,1] and alpha must be nonnegative")
        self.support = support
        self.log_weights = np.zeros(n_arms)
        self._pending = None

    @property
    def probabilities(self):
        return (1 - self.gamma) * softmax(self.log_weights) + self.gamma / self.n_arms

    def select(self, rng):
        if self._pending is None:
            p = self.probabilities
            arm = int(rng.choice(self.n_arms, p=p))
            self._pending = (arm, p[arm])
        return self._pending[0]

    def update(self, arm, reward):
        arm = arm_index(arm, self.n_arms)
        self.support.validate(reward)
        if self._pending is None or arm != self._pending[0]:
            raise ValueError("update must follow select for the selected arm")
        scaled = (reward - self.support.lower) / (
            self.support.upper - self.support.lower
        )
        old = self.log_weights - self.log_weights.max()
        changed = old.copy()
        changed[arm] += self.gamma * scaled / (self._pending[1] * self.n_arms)
        if self.alpha:
            additive = 1 + np.log(self.alpha / self.n_arms) + np.log(np.exp(old).sum())
            changed = np.logaddexp(changed, additive)
        super().update(arm, reward)
        self.log_weights = changed - changed.max()
        self._pending = None

    def reset(self):
        super().reset()
        self.log_weights.fill(0)
        self._pending = None


class RestartedEXP3(EXP3S):
    def __init__(self, n_arms, period=200, *, gamma=0.1, support=BoundedSupport()):
        super().__init__(n_arms, gamma=gamma, alpha=0, support=support)
        self.period = integer(period, "period", minimum=1)

    def update(self, arm, reward):
        super().update(arm, reward)
        if self.stats.n_observations % self.period == 0:
            self.log_weights.fill(0)
