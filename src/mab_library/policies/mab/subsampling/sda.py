"""Random-block and last-block SDA from the NeurIPS 2020 code snapshot."""

from abc import abstractmethod
from collections import deque
from collections.abc import Callable

import numpy as np

from mab_library._validation import arm_index, finite_float, integer
from mab_library.policies.base import Policy


def sqrt_log_exploration(round_number: int) -> float:
    """A conventional forced-exploration threshold, evaluated per SDA round."""
    round_number = integer(round_number, "round_number", minimum=1)
    return float(np.sqrt(np.log(round_number)))


class _SDA(Policy):
    """Plan all challengers before executing the first pull of each round."""

    def __init__(
        self,
        n_arms: int,
        *,
        forced_exploration: Callable[[int], float] | None = None,
    ) -> None:
        super().__init__(n_arms, store_history=True)
        if forced_exploration is not None and not callable(forced_exploration):
            raise TypeError("forced_exploration must be callable or None")
        self.forced_exploration = forced_exploration
        self.leader: int | None = None
        self.round_number = 0
        self._pending: deque[int] = deque()

    @property
    def pending_arms(self) -> tuple[int, ...]:
        """Remaining pulls in the current round, including the next action."""
        return tuple(self._pending)

    def reset(self) -> None:
        super().reset()
        self.leader = None
        self.round_number = 0
        self._pending.clear()

    def _choose_leader(self, rng: np.random.Generator) -> int:
        counts, sums = self.stats.counts, self.stats.reward_sums
        candidates = np.flatnonzero(counts == counts.max())
        if candidates.size == 1:
            return int(candidates[0])
        candidates = candidates[sums[candidates] == sums[candidates].max()]
        if self.leader is not None and self.leader in candidates:
            return self.leader
        return int(rng.choice(candidates))

    def _plan_round(self, rng: np.random.Generator) -> None:
        next_round = self.round_number + 1
        threshold = 0.0
        if self.forced_exploration is not None:
            threshold = finite_float(
                self.forced_exploration(next_round), "forced exploration"
            )
            if threshold < 0:
                raise ValueError("forced-exploration thresholds must be nonnegative")

        leader = self._choose_leader(rng)
        counts = self.stats.counts
        challengers = []
        for arm in range(self.n_arms):
            if arm == leader or counts[arm] >= counts[leader]:
                continue
            if counts[arm] < threshold:
                challengers.append(arm)
            elif self.stats.reward_sums[arm] / counts[arm] >= self._leader_block_mean(
                leader, int(counts[arm]), rng
            ):
                challengers.append(arm)

        if challengers:
            to_draw = np.array(challengers, dtype=int)
            rng.shuffle(to_draw)
            self._pending.extend(int(arm) for arm in to_draw)
        else:
            self._pending.append(leader)
        self.leader = leader
        self.round_number = next_round

    def select(self, rng: np.random.Generator) -> int:
        if self._pending:
            return self._pending[0]
        unpulled = self._unpulled_arm()
        if unpulled is not None:
            return unpulled
        self._plan_round(rng)
        return self._pending[0]

    def update(self, arm: int, reward: float) -> None:
        arm = arm_index(arm, self.n_arms)
        if self._pending and arm != self._pending[0]:
            raise ValueError(
                "update must correspond to the next arm in the current SDA round"
            )
        super().update(arm, reward)
        if self._pending:
            self._pending.popleft()

    @abstractmethod
    def _leader_block_mean(
        self, leader: int, size: int, rng: np.random.Generator
    ) -> float:
        """Return the leader's comparison statistic for one challenger."""


class RBSDA(_SDA):
    """Random-block SDA with the historical sampler as its default.

    A challenger with fewer pulls than the leader compares its empirical mean
    with an equally sized contiguous leader block. ``include_last_block=False``
    preserves the source's exclusive upper bound on block starts. Set it to
    True to sample uniformly from every possible contiguous block instead.
    Forced exploration is disabled by default, matching the source snapshot.
    """

    def __init__(
        self,
        n_arms: int,
        *,
        forced_exploration: Callable[[int], float] | None = None,
        include_last_block: bool = False,
    ) -> None:
        super().__init__(n_arms, forced_exploration=forced_exploration)
        if not isinstance(include_last_block, bool):
            raise TypeError("include_last_block must be a boolean")
        self.include_last_block = include_last_block

    def _leader_block_mean(
        self, leader: int, size: int, rng: np.random.Generator
    ) -> float:
        stop = int(self.stats.counts[leader]) - size + int(self.include_last_block)
        start = int(rng.integers(stop))
        assert self.stats.history is not None
        return self.stats.history.block_mean(leader, start, size)


class LBSDA(_SDA):
    """Last-block SDA, comparing against the leader's most recent observations.

    This is the stationary NeurIPS 2020 implementation, with forced exploration
    disabled by default. It is distinct from SW-LB-SDA in the LB-SDA repository.
    """

    def _leader_block_mean(
        self, leader: int, size: int, rng: np.random.Generator
    ) -> float:
        start = int(self.stats.counts[leader]) - size
        assert self.stats.history is not None
        return self.stats.history.block_mean(leader, start, size)
