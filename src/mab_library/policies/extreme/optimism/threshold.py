"""Max-reward exploration with exact accounting of every scalar sample."""

import numpy as np
from mab_library._validation import finite_float, integer
from mab_library.policies.base import Policy, _random_argmax


class ThresholdAscent(Policy):
    def __init__(self, n_arms, *, horizon=2000, top_count=10, delta=0.1):
        super().__init__(n_arms, store_history=True)
        self.horizon = integer(horizon, "horizon", minimum=1)
        self.top_count = integer(top_count, "top_count", minimum=1)
        self.delta = finite_float(delta, "delta")
        if not 0 < self.delta < 1:
            raise ValueError("delta must lie in (0,1)")

    def select(self, rng):
        arm = self._unpulled_arm()
        if arm is not None:
            return arm
        histories = [
            np.asarray(self.stats.history.values(a)) for a in range(self.n_arms)
        ]
        all_rewards = np.concatenate(histories)
        threshold = (
            np.partition(all_rewards, -self.top_count)[-self.top_count]
            if len(all_rewards) > self.top_count
            else -np.inf
        )
        successes = np.array([np.sum(x >= threshold) for x in histories])
        n = self.stats.counts
        alpha = np.log(2 * self.n_arms * self.horizon / self.delta)
        scores = successes / n + (alpha + np.sqrt(2 * successes * alpha + alpha**2)) / n
        return _random_argmax(scores, rng)
