"""Max-reward exploration with exact accounting of every scalar sample."""

from collections import deque
import numpy as np
from mab_library._validation import arm_index, finite_float
from mab_library.policies.base import Policy, _random_argmax
from mab_library.policies.mab.subsampling.sda import _SDA
from mab_library.state.maxima import SuffixMaxima


class SMAX(_SDA):
    """Last-block maximum duels; refreshes maxima on every observed pull."""

    def _leader_block_mean(self, leader, size, rng):
        return max(self.stats.history.values(leader)[-size:])

    def _plan_round(self, rng):
        leader = self._choose_leader(rng)
        threshold = (
            np.log1p(self.round_number + 1)
            if self.forced_exploration is None
            else finite_float(
                self.forced_exploration(self.round_number + 1), "forced exploration"
            )
        )
        if threshold < 0:
            raise ValueError("forced exploration must be nonnegative")
        winners = []
        for a, n in enumerate(self.stats.counts):
            if (
                a != leader
                and n < self.stats.counts[leader]
                and (
                    n < threshold
                    or max(self.stats.history.values(a))
                    >= self._leader_block_mean(leader, int(n), rng)
                )
            ):
                winners.append(a)
        if winners:
            rng.shuffle(winners)
            self._pending.extend(winners)
        else:
            self._pending.append(leader)
        self.leader = leader
        self.round_number += 1


class QoMaxSDA(Policy):
    """Quantile of batch maxima duels, executed one real pull at a time.

    n[a] counts observations in each conceptual batch; statistics count actual
    samples. Plans are queued, so stopping within a new batch never overshoots.
    """

    def __init__(
        self, n_arms, *, quantile=0.5, forced_exploration=None, batch_count=None
    ):
        super().__init__(n_arms)
        if not 0 <= quantile <= 1:
            raise ValueError("quantile must lie in [0,1]")
        self.quantile = quantile
        self.forced_exploration = forced_exploration or (
            lambda r: max(10, np.sqrt(np.log1p(r)))
        )
        self.batch_count = batch_count or (lambda n: np.sqrt(1 + n))
        self._initialize()

    def _initialize(self):
        self.n = np.zeros(self.n_arms, dtype=int)
        self.batches = [[] for _ in range(self.n_arms)]
        self._pending = deque()
        self.round_number = 0
        self.leader = None

    def _score(self, arm, *, length=None, count=None):
        batches = self.batches[arm] if count is None else self.batches[arm][:count]
        if not batches:
            return np.inf
        return float(
            np.quantile([batch.maximum(length) for batch in batches], self.quantile)
        )

    def _plan_round(self, rng):
        candidates = np.flatnonzero(self.n == self.n.max())
        scores = np.array([self._score(int(a)) for a in candidates])
        leader = int(candidates[_random_argmax(scores, rng)])
        threshold = finite_float(
            self.forced_exploration(self.round_number + 1), "forced exploration"
        )
        if threshold < 0:
            raise ValueError("forced exploration must be nonnegative")
        chosen = []
        for a in range(self.n_arms):
            if a == leader:
                continue
            if self.n[a] <= threshold or self._score(a) >= self._score(
                leader, length=int(self.n[a]), count=len(self.batches[a])
            ):
                chosen.append(a)
        if self.n[leader] <= threshold:
            chosen.append(leader)
        if not chosen:
            chosen = [leader]
        rng.shuffle(chosen)
        leader_only = chosen == [leader]
        for a in chosen:
            self.n[a] += 1
            for b in range(len(self.batches[a])):
                self._pending.append((a, b))
            target = finite_float(self.batch_count(int(self.n[a])), "batch count")
            if target < 1:
                raise ValueError("batch count must be at least one")
            if not leader_only or not self.batches[a]:
                while len(self.batches[a]) < int(np.ceil(target)):
                    b = len(self.batches[a])
                    self.batches[a].append(SuffixMaxima())
                    self._pending.extend((a, b) for _ in range(int(self.n[a])))
        while len(self.batches[leader]) < max(map(len, self.batches)):
            b = len(self.batches[leader])
            self.batches[leader].append(SuffixMaxima())
            self._pending.extend(
                (leader, b) for _ in range(max(1, int(self.n[leader])))
            )
        self.leader = leader
        self.round_number += 1

    def select(self, rng):
        if not self._pending:
            self._plan_round(rng)
        return self._pending[0][0]

    def update(self, arm, reward):
        arm = arm_index(arm, self.n_arms)
        if not self._pending or arm != self._pending[0][0]:
            raise ValueError("update must match the pending batch pull")
        reward = finite_float(reward, "reward")
        super().update(arm, reward)
        _, batch = self._pending.popleft()
        self.batches[arm][batch].append(reward)

    def reset(self):
        super().reset()
        self._initialize()


class MoMaxSDA(QoMaxSDA):
    def __init__(self, n_arms, **kwargs):
        super().__init__(n_arms, quantile=0.5, **kwargs)
