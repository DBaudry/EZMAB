"""Max-reward exploration with exact accounting of every scalar sample."""

import numpy as np
from mab_library._validation import finite_float
from mab_library.policies.base import Policy, _random_argmax


class MaxMedian(Policy):
    def __init__(self, n_arms, *, exploration=None):
        super().__init__(n_arms, store_history=True)
        self.exploration = exploration or (lambda t: min(1, 1 / max(1, t)))

    def select(self, rng):
        arm = self._unpulled_arm()
        if arm is not None:
            return arm
        probability = finite_float(
            self.exploration(self.stats.n_observations), "exploration"
        )
        if not 0 <= probability <= 1:
            raise ValueError("exploration probability must lie in [0,1]")
        if rng.random() < probability:
            return int(rng.integers(self.n_arms))
        smallest = self.stats.counts.min()
        scores = [
            np.sort(self.stats.history.values(a))[-int(np.ceil(n / smallest))]
            for a, n in enumerate(self.stats.counts)
        ]
        return _random_argmax(np.asarray(scores), rng)
