"""Finite-memory SDA and SW-LB-SDA, including the paper's leader/diversity rules."""

from collections import deque
import numpy as np
from mab_library._validation import arm_index, finite_float, integer
from mab_library.policies.base import Policy
from mab_library.policies.mab.subsampling._schedules import (
    cube_log_exploration,
    logarithmic_memory,
)


class LimitedMemorySDA(Policy):
    """Stationary LB-SDA with O(K * memory(round)) retained rewards."""

    def __init__(
        self,
        n_arms,
        *,
        memory=logarithmic_memory,
        forced_exploration=cube_log_exploration,
    ):
        super().__init__(n_arms)
        self.memory, self.forced_exploration = memory, forced_exploration
        self.buffers = [deque() for _ in range(n_arms)]
        self._pending = deque()
        self.leader = None
        self.round_number = 1

    def select(self, rng):
        if self._pending:
            return self._pending[0]
        unpulled = self._unpulled_arm()
        if unpulled is not None:
            return unpulled
        counts, sums = self.stats.counts, self.stats.reward_sums
        candidates = np.flatnonzero(counts == counts.max())
        candidates = candidates[sums[candidates] == sums[candidates].max()]
        self.leader = (
            self.leader if self.leader in candidates else int(rng.choice(candidates))
        )
        threshold = finite_float(
            self.forced_exploration(self.round_number), "forced exploration"
        )
        if threshold < 0:
            raise ValueError("forced exploration must be nonnegative")
        chosen = []
        leader_values = tuple(self.buffers[self.leader])
        for arm in range(self.n_arms):
            if arm == self.leader or counts[arm] >= counts[self.leader]:
                continue
            size = len(self.buffers[arm])
            if counts[arm] < threshold or np.mean(
                tuple(self.buffers[arm])[-size:]
            ) >= np.mean(leader_values[-size:]):
                chosen.append(arm)
        if not chosen:
            chosen = [self.leader]
        rng.shuffle(chosen)
        self._pending.extend(chosen)
        self.round_number += 1
        return self._pending[0]

    def update(self, arm, reward):
        arm = arm_index(arm, self.n_arms)
        if self._pending and self._pending[0] != arm:
            raise ValueError("update must match the pending SDA action")
        capacity = integer(self.memory(self.round_number), "memory", minimum=1)
        super().update(arm, reward)
        self.buffers[arm].append(reward)
        for buffer in self.buffers:
            while len(buffer) > capacity:
                buffer.popleft()
        if self._pending:
            self._pending.popleft()

    def reset(self):
        super().reset()
        for buffer in self.buffers:
            buffer.clear()
        self._pending.clear()
        self.leader = None
        self.round_number = 1
