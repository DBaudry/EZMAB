"""Optional per-arm reward histories for subsampling policies."""

import numpy as np

from .._validation import arm_index, finite_float, integer


class RewardHistory:
    """Append observations and inspect contiguous blocks of an arm's history."""

    def __init__(self, n_arms: int) -> None:
        self.n_arms = integer(n_arms, "n_arms", minimum=1)
        self._rewards: list[list[float]] = [[] for _ in range(self.n_arms)]

    def append(self, arm: int, reward: float) -> None:
        arm = arm_index(arm, self.n_arms)
        self._rewards[arm].append(finite_float(reward, "reward"))

    def values(self, arm: int) -> tuple[float, ...]:
        """Return a snapshot that cannot modify stored observations."""
        return tuple(self._rewards[arm_index(arm, self.n_arms)])

    def block_mean(self, arm: int, start: int, size: int) -> float:
        """Mean of exactly ``size`` observations starting at ``start``."""
        arm = arm_index(arm, self.n_arms)
        start = integer(start, "start")
        size = integer(size, "size", minimum=1)
        if start + size > len(self._rewards[arm]):
            raise ValueError("the requested block extends beyond the observed history")
        return float(np.mean(self._rewards[arm][start : start + size]))

    def reset(self) -> None:
        for rewards in self._rewards:
            rewards.clear()
