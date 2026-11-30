"""Subsample tournaments and alternative SDA comparison samplers."""

import numpy as np
from scipy.stats import qmc

from mab_library._validation import finite_float, integer
from mab_library.policies.base import Policy, _random_argmax
from mab_library.policies.mab.subsampling.sda import _SDA, sqrt_log_exploration


class BESA(Policy):
    """Random tournament; duel subsamples the more observed arm without replacement."""

    def __init__(self, n_arms, initial_pulls=1):
        super().__init__(n_arms, store_history=True)
        self.initial_pulls = integer(initial_pulls, "initial_pulls", minimum=1)

    def duel(self, i, j, rng):
        histories = [np.asarray(self.stats.history.values(k)) for k in (i, j)]
        counts = np.array([len(x) for x in histories])
        larger = _random_argmax(counts, rng)
        histories[larger] = rng.choice(
            histories[larger], size=int(counts.min()), replace=False
        )
        return (i, j)[_random_argmax(np.array([x.mean() for x in histories]), rng)]

    def select(self, rng):
        if self.stats.n_observations < self.n_arms * self.initial_pulls:
            return self.stats.n_observations % self.n_arms
        candidates = list(range(self.n_arms))
        while len(candidates) > 1:
            rng.shuffle(candidates)
            winners = [candidates[-1]] if len(candidates) % 2 else []
            winners.extend(
                self.duel(candidates[i], candidates[i + 1], rng)
                for i in range(0, len(candidates) - 1, 2)
            )
            candidates = winners
        return candidates[0]


class _RoundComparison(_SDA):
    compare_equal_counts = False

    def _leader_block_mean(self, leader, size, rng):
        raise NotImplementedError

    def _prepare(self, leader):
        pass

    def _wins(self, arm, leader, rng):
        return self.stats.means[arm] >= self._leader_block_mean(
            leader, int(self.stats.counts[arm]), rng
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
        self._prepare(leader)
        winners = []
        for arm in range(self.n_arms):
            if arm == leader or (
                not self.compare_equal_counts
                and self.stats.counts[arm] >= self.stats.counts[leader]
            ):
                continue
            forced = (
                self.stats.counts[arm] < self.stats.counts[leader]
                and self.stats.counts[arm] < threshold
            )
            if forced or self._wins(arm, leader, rng):
                winners.append(arm)
        if winners:
            rng.shuffle(winners)
            self._pending.extend(winners)
        else:
            self._pending.append(leader)
        self.leader = leader
        self.round_number += 1


class SSMC(_RoundComparison):
    """Subsample-mean comparison; on leader changes scan all contiguous blocks.

    While the leader persists, compare only the latest block, as in the archived
    optimized implementation. Unlike SDA, SSMC also compares equal-count arms.
    """

    compare_equal_counts = True

    def __init__(
        self,
        n_arms,
        *,
        forced_exploration=sqrt_log_exploration,
        bernoulli_shortcut=False,
    ):
        super().__init__(n_arms, forced_exploration=forced_exploration)
        self.bernoulli_shortcut = bool(bernoulli_shortcut)

    def _prepare(self, leader):
        self._same_leader = leader == self.leader
        self._comparison_leader = leader

    def _wins(self, arm, leader, rng):
        if (
            self.bernoulli_shortcut
            and self._same_leader
            and self.stats.history.values(leader)[-1] == 1
        ):
            return False
        return super()._wins(arm, leader, rng)

    def update(self, arm, reward):
        if self.bernoulli_shortcut and reward not in (0, 1):
            raise ValueError("Bernoulli SSMC shortcut requires binary rewards")
        super().update(arm, reward)

    def _leader_block_mean(self, leader, size, rng):
        x = np.asarray(self.stats.history.values(leader))
        if self._same_leader:
            return float(x[-size:].mean())
        sums = np.concatenate(([0.0], np.cumsum(x)))
        return float(np.min((sums[size:] - sums[:-size]) / size))


class SSMCStar(SSMC):
    """SSMC* uses disjoint blocks when the leader changes."""

    def _leader_block_mean(self, leader, size, rng):
        if self._same_leader:
            return super()._leader_block_mean(leader, size, rng)
        x = np.asarray(self.stats.history.values(leader))
        return float(x[: len(x) // size * size].reshape(-1, size).mean(axis=1).min())


class WRSDA(_RoundComparison):
    """SDA using BESA duels (sampling without replacement, including tied counts)."""

    compare_equal_counts = True

    def _wins(self, arm, leader, rng):
        return BESA.duel(self, leader, arm, rng) == arm


class IBSDA(_RoundComparison):
    """Independent-block experimental sampler; recycle indices after exhaustion."""

    def __init__(self, n_arms, **kwargs):
        super().__init__(n_arms, **kwargs)
        self._available = {}

    def _prepare(self, leader):
        if leader != self.leader:
            self._available.clear()

    def _wins(self, arm, leader, rng):
        n = int(self.stats.counts[leader])
        size = int(self.stats.counts[arm])
        mask = self._available.get(arm, np.ones(n, dtype=bool))
        if len(mask) < n:
            mask = np.append(mask, np.ones(n - len(mask), dtype=bool))
        if mask.sum() < size:
            mask[:] = True
        indices = rng.choice(np.flatnonzero(mask), size=size, replace=False)
        mask[indices] = False
        self._available[arm] = mask
        x = np.asarray(self.stats.history.values(leader))
        return self.stats.means[arm] >= x[indices].mean()

    def reset(self):
        super().reset()
        self._available.clear()


class LDSSDA(_RoundComparison):
    """Circular blocks with a deterministic one-dimensional Sobol start."""

    def __init__(self, n_arms, **kwargs):
        super().__init__(n_arms, **kwargs)
        self._sobol = qmc.Sobol(d=1, scramble=False)
        self._sobol.fast_forward(1)  # historical sequence starts at index 1

    def _prepare(self, leader):
        # random(1) warns for non-power-of-two totals; the sequence is intentional.
        self._fraction = self._sobol.random(1)[0, 0]

    def _leader_block_mean(self, leader, size, rng):
        x = np.asarray(self.stats.history.values(leader))
        start = int(self._fraction * len(x))
        return float(x[(start + np.arange(size)) % len(x)].mean())

    def reset(self):
        super().reset()
        self._sobol.reset()
        self._sobol.fast_forward(1)


__all__ = ["BESA", "SSMC", "SSMCStar", "WRSDA", "IBSDA", "LDSSDA"]
