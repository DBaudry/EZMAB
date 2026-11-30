"""Recorded trajectories from a single bandit run."""

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray


@dataclass(frozen=True)
class SimulationResult:
    """One entry per actual pull, with cumulative pseudo-regret."""

    actions: NDArray[np.int64]
    rewards: NDArray[np.float64]
    pseudo_regret: NDArray[np.float64]
    seed: int | None

    @property
    def horizon(self) -> int:
        return len(self.actions)

    @property
    def cumulative_reward(self) -> NDArray[np.float64]:
        return np.cumsum(self.rewards)

    @property
    def total_reward(self) -> float:
        return float(self.rewards.sum())

    @property
    def final_pseudo_regret(self) -> float:
        return float(self.pseudo_regret[-1]) if self.horizon else 0.0
