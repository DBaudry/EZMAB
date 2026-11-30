"""RB-SDA with an upper-support bonus for bounded mean rewards."""

from ezmab.components.constraints import BoundedSupport
from ezmab.policies.mab.subsampling.dueling import _RoundComparison
from ezmab.policies.mab.subsampling.sda import sqrt_log_exploration


class UpperBonusRBSDA(_RoundComparison):
    def __init__(
        self,
        n_arms,
        *,
        support=BoundedSupport(),
        forced_exploration=sqrt_log_exploration,
    ):
        super().__init__(n_arms, forced_exploration=forced_exploration)
        self.support = support

    def _wins(self, arm, leader, rng):
        size = int(self.stats.counts[arm])
        start = int(rng.integers(int(self.stats.counts[leader]) - size))
        block = self.stats.history.block_mean(leader, start, size)
        bonus = rng.beta(1, size)
        rng.beta(1, self.stats.counts[leader])  # consume the leader bonus draw to preserve decision-stream order
        challenger = (1 - bonus) * self.stats.means[arm] + bonus * self.support.upper
        return challenger >= block

    def update(self, arm, reward):
        self.support.validate(reward)
        super().update(arm, reward)
