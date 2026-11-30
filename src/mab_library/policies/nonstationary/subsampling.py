"""Finite-memory SDA and SW-LB-SDA, including the paper's leader/diversity rules."""

from collections import deque
import numpy as np
from ..._validation import arm_index, finite_float, integer
from ..base import Policy
from .memory import ForgettingStatistics


def cube_log_exploration(r):
    return float(np.log(max(1, r)) ** 0.333)


def logarithmic_memory(r):
    return max(10, int(np.log(max(1, r)) ** 2))


def diversity_delay(window, n_arms):
    return int((n_arms - 1) * np.log(window) ** 2)


class SlidingWindowSDA(Policy):
    """Window counts and reward blocks both refer to the last global window.

    ``diversity=False`` gives LB_SDA_baseline. ``random_blocks=True`` gives
    SW-RB-SDA (without diversity). Pending duels execute as one planned round.
    """

    def __init__(
        self,
        n_arms,
        window=200,
        *,
        diversity=True,
        random_blocks=False,
        forced_exploration=cube_log_exploration,
        diversity_function=diversity_delay,
    ):
        super().__init__(n_arms)
        self.learning = ForgettingStatistics(n_arms, window=window)
        self.window = self.learning.window
        self.diversity = bool(diversity)
        self.random_blocks = bool(random_blocks)
        self.forced_exploration = forced_exploration
        self.diversity_function = diversity_function
        self._pending = deque()
        self.leader = None
        self.round_number = 0
        self.last_drawn = np.zeros(n_arms, dtype=int)
        self.last_change = 0
        self.winners = np.ones(n_arms, dtype=bool)

    def _values(self):
        values = [[] for _ in range(self.n_arms)]
        for arm, reward in self.learning.observations:
            values[arm].append(reward)
        return values

    def _leader(self, rng):
        counts, sums = self.learning.counts, self.learning.reward_sums
        eligible = np.ones(self.n_arms, dtype=bool)
        if self.diversity and not self.random_blocks and self.leader is not None:
            if counts[self.leader] >= min(self.round_number, self.window) / (
                2 * self.n_arms
            ):
                eligible = self.winners & (
                    counts >= min(self.round_number, self.window) / self.n_arms
                )
                eligible[self.leader] = True
        candidates = np.flatnonzero(eligible)
        candidates = candidates[counts[candidates] == counts[candidates].max()]
        candidates = candidates[sums[candidates] == sums[candidates].max()]
        return self.leader if self.leader in candidates else int(rng.choice(candidates))

    def _plan(self, rng):
        self.round_number += 1
        leader = self._leader(rng)
        if leader != self.leader:
            self.last_change = self.round_number
        self.leader = leader
        counts = self.learning.counts
        values = self._values()
        threshold = finite_float(
            self.forced_exploration(self.window), "forced exploration"
        )
        if threshold < 0:
            raise ValueError("forced exploration must be nonnegative")
        winners = counts < threshold
        winners |= counts == 0
        if not self.diversity or self.random_blocks:
            winners &= counts < counts[leader]
        for arm in range(self.n_arms):
            if arm == leader or winners[arm] or counts[arm] == 0:
                continue
            if counts[arm] >= counts[leader] and (
                not self.diversity or self.random_blocks
            ):
                continue
            size = int(min(counts[arm], counts[leader]))
            if size == 0:
                continue
            if self.random_blocks:
                start = int(rng.integers(max(1, len(values[leader]) - size)))
                block = values[leader][start : start + size]
            else:
                block = values[leader][-size:]
            winners[arm] = self.learning.means[arm] >= np.mean(block)
        if self.diversity and not self.random_blocks:
            delay = integer(
                self.diversity_function(self.window, self.n_arms), "diversity delay"
            )
            if (
                self.round_number - self.last_change >= delay
                and self.round_number - self.last_drawn[leader] >= delay
            ):
                winners |= (
                    (self.round_number - self.last_drawn >= delay)
                    & (counts <= np.log(self.window) ** 2)
                    & (np.arange(self.n_arms) != leader)
                )
        self.winners = winners
        chosen = np.flatnonzero(winners)
        if not chosen.size:
            chosen = np.array([leader])
        rng.shuffle(chosen)
        self._pending.extend(map(int, chosen))

    def select(self, rng):
        if not self._pending:
            unpulled = self._unpulled_arm()
            if unpulled is not None:
                return unpulled
            self._plan(rng)
        return self._pending[0]

    def update(self, arm, reward):
        arm = arm_index(arm, self.n_arms)
        if self._pending and arm != self._pending[0]:
            raise ValueError("update must match the pending SDA action")
        super().update(arm, reward)
        self.learning.update(arm, reward)
        self.last_drawn[arm] = self.round_number
        if self._pending:
            self._pending.popleft()

    def reset(self):
        super().reset()
        self.learning.reset()
        self._pending.clear()
        self.leader = None
        self.round_number = self.last_change = 0
        self.last_drawn.fill(0)
        self.winners.fill(True)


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
