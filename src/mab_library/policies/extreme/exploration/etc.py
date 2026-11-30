"""Max-reward exploration with exact accounting of every scalar sample."""

import numpy as np
from mab_library._validation import integer
from mab_library.policies.base import Policy, _random_argmax
from mab_library.policies.extreme._statistics import block_max_quantile


class UniformExploration(Policy):
    """Deterministic round-robin allocation (legacy Uniform_Exploration)."""

    def select(self, rng):
        return self.stats.n_observations % self.n_arms


class ExtremeExploreThenCommit(Policy):
    def __init__(self, n_arms, exploration_pulls=10, *, statistic=None):
        super().__init__(n_arms, store_history=True)
        self.exploration_pulls = integer(
            exploration_pulls, "exploration_pulls", minimum=1
        )
        self.statistic = statistic or np.max
        self.committed_arm = None

    def select(self, rng):
        if self.stats.n_observations < self.n_arms * self.exploration_pulls:
            return self.stats.n_observations % self.n_arms
        if self.committed_arm is None:
            scores = np.array(
                [
                    self.statistic(self.stats.history.values(a))
                    for a in range(self.n_arms)
                ]
            )
            self.committed_arm = _random_argmax(scores, rng)
        return self.committed_arm

    def reset(self):
        super().reset()
        self.committed_arm = None


class SimpleExtremeETC(ExtremeExploreThenCommit):
    pass


class QoMaxETC(ExtremeExploreThenCommit):
    def __init__(self, n_arms, *, batches=5, batch_size=5, quantile=0.5):
        self.batches = integer(batches, "batches", minimum=1)
        self.batch_size = integer(batch_size, "batch_size", minimum=1)
        if not 0 <= quantile <= 1:
            raise ValueError("quantile must lie in [0,1]")
        self.quantile = quantile
        super().__init__(
            n_arms,
            self.batches * self.batch_size,
            statistic=lambda x: block_max_quantile(x, self.batch_size, self.quantile),
        )


class MoMaxETC(QoMaxETC):
    def __init__(self, n_arms, *, batches=5, batch_size=5):
        super().__init__(n_arms, batches=batches, batch_size=batch_size, quantile=0.5)
