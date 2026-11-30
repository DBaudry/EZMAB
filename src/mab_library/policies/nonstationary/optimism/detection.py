"""Change detection resets learning state while preserving actual pull statistics."""

from collections import deque
import numpy as np
from mab_library._validation import finite_float, integer
from mab_library.components.confidence import GaussianConfidence
from mab_library.components.constraints import BoundedSupport
from mab_library.policies.base import Policy, _random_argmax


class CUSUMUCB(Policy):
    def __init__(
        self,
        n_arms,
        *,
        warmup=20,
        threshold=5.0,
        drift=0.05,
        exploration=0.05,
        confidence=None,
        support=BoundedSupport(),
    ):
        super().__init__(n_arms)
        self.warmup = integer(warmup, "warmup", minimum=1)
        self.threshold, self.drift = finite_float(threshold, "threshold"), finite_float(
            drift, "drift"
        )
        self.exploration = finite_float(exploration, "exploration")
        if self.threshold <= 0 or self.drift < 0 or not 0 <= self.exploration <= 1:
            raise ValueError("invalid CUSUM threshold, drift or exploration")
        self.confidence, self.support = confidence or GaussianConfidence(), support
        self.counts, self.sums = np.zeros(n_arms, dtype=int), np.zeros(n_arms)
        self.baseline, self.positive, self.negative = (
            np.zeros(n_arms) for _ in range(3)
        )
        self.detections = []

    def select(self, rng):
        warm = np.flatnonzero(self.counts < self.warmup)
        if warm.size:
            return int(warm[0])
        if rng.random() < self.exploration:
            return int(rng.integers(self.n_arms))
        budget = np.log(max(2, self.counts.sum()))
        return _random_argmax(
            [self.confidence(s / n, n, budget) for s, n in zip(self.sums, self.counts)],
            rng,
        )

    def update(self, arm, reward):
        self.support.validate(reward)
        super().update(arm, reward)
        self.counts[arm] += 1
        self.sums[arm] += reward
        if self.counts[arm] <= self.warmup:
            self.baseline[arm] = self.sums[arm] / self.counts[arm]
            return
        self.positive[arm] = max(
            0, self.positive[arm] + reward - self.baseline[arm] - self.drift
        )
        self.negative[arm] = max(
            0, self.negative[arm] + self.baseline[arm] - reward - self.drift
        )
        if max(self.positive[arm], self.negative[arm]) >= self.threshold:
            self.detections.append((self.stats.n_observations, arm))
            self.counts[arm] = self.sums[arm] = self.positive[arm] = self.negative[
                arm
            ] = self.baseline[arm] = 0

    def reset(self):
        super().reset()
        for x in (self.counts, self.sums, self.baseline, self.positive, self.negative):
            x.fill(0)
        self.detections.clear()


class MonitoredUCB(CUSUMUCB):
    def __init__(
        self,
        n_arms,
        *,
        window=40,
        threshold=5.0,
        exploration=0.1,
        confidence=None,
        support=BoundedSupport(),
    ):
        super().__init__(
            n_arms,
            warmup=1,
            threshold=threshold,
            exploration=exploration,
            confidence=confidence,
            support=support,
        )
        self.window = integer(window, "window", minimum=2)
        if self.window % 2 or not 0 < self.exploration <= 1:
            raise ValueError("window must be even and exploration must lie in (0,1]")
        self.buffers = [deque(maxlen=self.window) for _ in range(n_arms)]
        self.since_restart = 0

    def select(self, rng):
        period = max(self.n_arms, int(self.n_arms / self.exploration))
        phase = self.since_restart % period
        if phase < self.n_arms:
            return phase
        unpulled = np.flatnonzero(self.counts == 0)
        if unpulled.size:
            return int(unpulled[0])
        return _random_argmax(
            [
                self.confidence(s / n, n, np.log(max(2, self.since_restart)))
                for s, n in zip(self.sums, self.counts)
            ],
            rng,
        )

    def update(self, arm, reward):
        self.support.validate(reward)
        Policy.update(self, arm, reward)
        self.counts[arm] += 1
        self.sums[arm] += reward
        self.since_restart += 1
        self.buffers[arm].append(reward)
        x = tuple(self.buffers[arm])
        if (
            len(x) == self.window
            and abs(sum(x[: self.window // 2]) - sum(x[self.window // 2 :]))
            > self.threshold
        ):
            self.detections.append((self.stats.n_observations, arm))
            self.counts.fill(0)
            self.sums.fill(0)
            for buffer in self.buffers:
                buffer.clear()
            self.since_restart = 0

    def reset(self):
        super().reset()
        self.since_restart = 0
        for buffer in self.buffers:
            buffer.clear()
