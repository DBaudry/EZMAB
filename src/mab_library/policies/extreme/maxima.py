"""Max-reward exploration with exact accounting of every scalar sample."""

from collections import deque

import numpy as np
from scipy.special import gammaln

from ..._validation import arm_index, finite_float, integer
from ..base import Policy, _random_argmax
from ..subsampling.sda import _SDA
from ...state.maxima import SuffixMaxima


class UniformExploration(Policy):
    """Deterministic round-robin allocation (legacy Uniform_Exploration)."""

    def select(self, rng):
        return self.stats.n_observations % self.n_arms


def block_max_quantile(observations, batch_size, quantile=0.5):
    x = np.asarray(observations, dtype=float)
    batch_size = integer(batch_size, "batch_size", minimum=1)
    if not 0 <= quantile <= 1:
        raise ValueError("quantile must lie in [0,1]")
    n = len(x) // batch_size
    if not n:
        raise ValueError("at least one complete block is required")
    return float(
        np.quantile(x[: n * batch_size].reshape(n, batch_size).max(axis=1), quantile)
    )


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


def pareto_ucb_scores(
    histories, horizon, b=100, D=1e-4, E=1e-4, delta=0.1, tail_fraction=None
):
    """Historical second-order Pareto index; logs prevent overflow.

    Samples below 1 are clipped for tail estimation, as in the source.
    The source's zero-tail-size bug is corrected with at least one order statistic.
    """
    r = horizon ** (-1 / (2 * b + 1)) if tail_fraction is None else tail_fraction
    scores = []
    for history in histories:
        x = np.maximum(np.sort(history), 1)
        n = len(x)
        if not n:
            scores.append(np.inf)
            continue
        s = max(1, min(n, int(r * n)))
        h = float(np.log(x[-s:] / x[-s]).mean())
        c = n ** (1 / (2 * b + 1)) * np.mean(x >= n ** (h / (2 * b + 1)))
        b1 = D * np.sqrt(np.log(1 / delta)) * n ** (-b / (2 * b + 1))
        b2 = E * np.sqrt(np.log(n / delta)) * np.log(n) * n ** (-b / (2 * b + 1))
        scores.append(
            np.inf
            if h + b1 >= 1
            else (h + b1) * np.log((c + b2) * horizon) + gammaln(1 - h - b1)
        )
    return np.asarray(scores)


class ExtremeHunter(Policy):
    def __init__(
        self,
        n_arms,
        *,
        horizon=2000,
        b=100,
        D=1e-4,
        E=1e-4,
        delta=0.1,
        exploration_pulls=None,
        tail_fraction=None,
        steps=1,
        commit=False,
    ):
        super().__init__(n_arms, store_history=True)
        self.horizon = integer(horizon, "horizon", minimum=1)
        self.b = finite_float(b, "b")
        self.D = finite_float(D, "D")
        self.E = finite_float(E, "E")
        if self.b <= 0 or self.D < 0 or self.E < 0:
            raise ValueError("b must be positive and D,E nonnegative")
        self.delta = finite_float(delta, "delta")
        if not 0 < self.delta < 1:
            raise ValueError("delta must lie in (0,1)")
        if tail_fraction is not None and not 0 < tail_fraction <= 1:
            raise ValueError("tail_fraction must lie in (0,1]")
        self.tail_fraction = tail_fraction
        self.exploration_pulls = (
            integer(exploration_pulls, "exploration_pulls", minimum=1)
            if exploration_pulls is not None
            else max(1, int(np.ceil(np.log(max(2, horizon)) ** ((2 * b + 1) / b))))
        )
        self.steps = integer(steps, "steps", minimum=1)
        self.commit = bool(commit)
        self._selected = None
        self._remaining = 0

    def select(self, rng):
        if self.stats.n_observations < self.n_arms * self.exploration_pulls:
            return self.stats.n_observations % self.n_arms
        if self._remaining == 0:
            histories = [self.stats.history.values(a) for a in range(self.n_arms)]
            self._selected = _random_argmax(
                pareto_ucb_scores(
                    histories,
                    self.horizon,
                    self.b,
                    self.D,
                    self.E,
                    self.delta,
                    self.tail_fraction,
                ),
                rng,
            )
            self._remaining = self.horizon if self.commit else self.steps
        return self._selected

    def update(self, arm, reward):
        if self._remaining and arm != self._selected:
            raise ValueError("update must match the pending arm")
        super().update(arm, reward)
        if self._remaining:
            self._remaining -= 1

    def reset(self):
        super().reset()
        self._selected = None
        self._remaining = 0


class ExtremeETC(ExtremeHunter):
    def __init__(self, n_arms, **kwargs):
        super().__init__(n_arms, commit=True, **kwargs)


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
