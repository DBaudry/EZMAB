"""SGB and SAMBA action rules from the local Desktop/SGB snapshot."""

import numpy as np

from mab_library._validation import arm_index, finite_float
from mab_library.components.transforms import AffineReward
from mab_library.policies.base import Policy, _random_argmax


class SGB(Policy):
    """Softmax gradient bandit; starts uniformly without forced initial pulls.

    theta += eta(t) * (transformed_reward-baseline) * (one_hot(action)-p).
    ``eta`` is a nonnegative constant or callable of the next pull number,
    starting at 1. Transformations affect learning only; logs retain rewards.
    """

    def __init__(self, n_arms, eta=0.1, *, baseline=0.0, reward_transform=None):
        super().__init__(n_arms)
        if not callable(eta) and finite_float(eta, "eta") < 0:
            raise ValueError("eta must be nonnegative")
        self.eta = eta
        self.baseline = finite_float(baseline, "baseline")
        self.reward_transform = reward_transform or AffineReward()
        self.theta = np.zeros(self.n_arms)
        self._pending = None

    @property
    def probabilities(self):
        weights = np.exp(self.theta - self.theta.max())
        return weights / weights.sum()

    def select(self, rng):
        if self._pending is None:
            p = self.probabilities
            self._pending = (int(rng.choice(self.n_arms, p=p)), p)
        return self._pending[0]

    def update(self, arm, reward):
        arm = arm_index(arm, self.n_arms)
        reward = finite_float(reward, "reward")
        if self._pending is None or self._pending[0] != arm:
            raise ValueError("update must follow select for the selected arm")
        rate = finite_float(
            self.eta(self.stats.n_observations + 1) if callable(self.eta) else self.eta,
            "eta",
        )
        if rate < 0:
            raise ValueError("eta must be nonnegative")
        r = (
            finite_float(self.reward_transform(reward), "transformed reward")
            - self.baseline
        )
        gradient = -self._pending[1].copy()
        gradient[arm] += 1
        theta = self.theta + rate * r * gradient
        if not np.all(np.isfinite(theta)):
            raise ValueError("gradient step is not finite; reduce eta or reward scale")
        super().update(arm, reward)
        self.theta[:] = theta
        self._pending = None

    def reset(self):
        super().reset()
        self.theta.fill(0)
        self._pending = None


class ScheduledSGB(SGB):
    """The legacy SGB_decay interface with an explicit eta(t) schedule."""

    def __init__(self, n_arms, eta, **kwargs):
        if not callable(eta):
            raise TypeError("ScheduledSGB requires a callable eta(t)")
        super().__init__(n_arms, eta, **kwargs)


class SAMBA(Policy):
    """Direct probability gradient update; transformed rewards must be in [0,1].

    For Rademacher rewards pass AffineReward(scale=0.5, offset=0.5).
    """

    def __init__(self, n_arms, alpha=0.1, *, reward_transform=None):
        super().__init__(n_arms)
        self.alpha = finite_float(alpha, "alpha")
        if not 0 < self.alpha < 1:
            raise ValueError("alpha must lie strictly between zero and one")
        self.reward_transform = reward_transform or AffineReward()
        self._probabilities = np.full(self.n_arms, 1 / self.n_arms)
        self._pending = None

    @property
    def probabilities(self):
        return self._probabilities.copy()

    def select(self, rng):
        if self._pending is None:
            arm = int(rng.choice(self.n_arms, p=self._probabilities))
            self._pending = (arm, _random_argmax(self._probabilities, rng))
        return self._pending[0]

    def update(self, arm, reward):
        arm = arm_index(arm, self.n_arms)
        reward = finite_float(reward, "reward")
        r = finite_float(self.reward_transform(reward), "transformed reward")
        if not 0 <= r <= 1:
            raise ValueError("SAMBA requires transformed rewards in [0,1]")
        if self._pending is None or self._pending[0] != arm:
            raise ValueError("update must follow select for the selected arm")
        leader = self._pending[1]
        p = self._probabilities.copy()
        if arm == leader:
            p -= self.alpha * p**2 * r / p[leader]
        else:
            p[arm] += self.alpha * p[arm] * r
        p[leader] = 1 - np.sum(np.delete(p, leader))
        if np.any(p < 0) or not np.all(np.isfinite(p)):
            raise ArithmeticError("SAMBA probabilities left the simplex")
        super().update(arm, reward)
        self._probabilities[:] = p
        self._pending = None

    def reset(self):
        super().reset()
        self._probabilities.fill(1 / self.n_arms)
        self._pending = None


__all__ = ["SGB", "ScheduledSGB", "SAMBA"]
