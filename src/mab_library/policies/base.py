"""Interface for single-arm, sequential policies."""

from abc import ABC, abstractmethod

import numpy as np
from numpy.typing import NDArray

from mab_library.state import RunningStatistics


def _random_argmax(values: NDArray[np.float64], rng: np.random.Generator) -> int:
    values = np.asarray(values)
    return int(rng.choice(np.flatnonzero(values == values.max())))


class Policy(ABC):
    """Choose one arm, then incorporate its observed reward.

    Structured policies own their model state. Allocation policies sample one
    arm from an explicit probability vector; batched policies queue individual
    pulls so initialization and partial batches respect the same pull budget.
    """

    def __init__(self, n_arms: int, *, store_history: bool = False) -> None:
        self.stats = RunningStatistics(n_arms, store_history=store_history)
        self.n_arms = self.stats.n_arms

    @abstractmethod
    def select(self, rng: np.random.Generator) -> int:
        """Choose an arm using observed information and the supplied RNG."""

    def update(self, arm: int, reward: float) -> None:
        self.stats.update(arm, reward)

    def reset(self) -> None:
        """Clear learned state while preserving policy hyperparameters."""
        self.stats.reset()

    def _unpulled_arm(self) -> int | None:
        unpulled = np.flatnonzero(self.stats.counts == 0)
        return int(unpulled[0]) if unpulled.size else None
