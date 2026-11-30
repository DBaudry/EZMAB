"""CVaR policies for the lower reward tail (known [0,1] support by default)."""

from mab_library._validation import finite_float
from mab_library.components import BoundedSupport
from mab_library.evaluation.risk import lower_cvar, risk_level
from mab_library.policies.mab.subsampling.sda import _SDA, sqrt_log_exploration


class CVaRRBSDA(_SDA):
    def __init__(
        self,
        n_arms,
        alpha=0.1,
        *,
        support=BoundedSupport(),
        upper_bonus=True,
        forced_exploration=sqrt_log_exploration,
        include_last_block=False,
    ):
        super().__init__(n_arms, forced_exploration=forced_exploration)
        self.risk_level = risk_level(alpha)
        self.support = support
        self.upper_bonus = bool(upper_bonus)
        self.include_last_block = bool(include_last_block)

    def _leader_block_mean(self, leader, size, rng):
        start = int(
            rng.integers(
                int(self.stats.counts[leader]) - size + int(self.include_last_block)
            )
        )
        return lower_cvar(
            self.stats.history.values(leader)[start : start + size], self.risk_level
        )

    def _plan_round(self, rng):
        leader = self._choose_leader(rng)
        threshold = (
            0
            if self.forced_exploration is None
            else finite_float(
                self.forced_exploration(self.round_number + 1), "forced exploration"
            )
        )
        if threshold < 0:
            raise ValueError("forced exploration must be nonnegative")
        winners = []
        for a, n in enumerate(self.stats.counts):
            if a == leader or n >= self.stats.counts[leader]:
                continue
            wins = n < threshold
            if not wins:
                reference = self._leader_block_mean(leader, int(n), rng)
                score = lower_cvar(self.stats.history.values(a), self.risk_level)
                if self.upper_bonus:
                    p = rng.beta(1, n)
                    score = (1 - p) * score + p * self.support.upper
                wins = score >= reference
            if wins:
                winners.append(a)
        if winners:
            rng.shuffle(winners)
            self._pending.extend(winners)
        else:
            self._pending.append(leader)
        self.leader = leader
        self.round_number += 1

    def update(self, arm, reward):
        reward = finite_float(reward, "reward")
        self.support.validate(reward)
        super().update(arm, reward)
