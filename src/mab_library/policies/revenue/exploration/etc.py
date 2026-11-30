"""One-pull revenue policies, including paper and archived implementations."""

import numpy as np
from mab_library._validation import integer
from mab_library.components.revenue import RevenueEstimator
from mab_library.state import RunningStatistics
from mab_library.policies.base import _random_argmax
from mab_library.policies.revenue._base import _RevenuePolicy


class RevenueETC(_RevenuePolicy):
    """Four-phase revenue ETC, retaining separate phase-one/two estimates."""

    def __init__(self, n_arms, minimum_revenues, horizon=2000):
        super().__init__(n_arms, minimum_revenues)
        self.horizon = integer(horizon, "horizon", minimum=1)
        self.phase_counts = np.zeros((3, n_arms), dtype=int)
        self.phase_two = RunningStatistics(n_arms)
        self.phase_one_estimate = self.minimum_revenues.copy()
        self.phase = 0

    def _allocation(self, rng):
        limits, horizon = self.minimum_revenues, self.horizon
        first_target = limits * horizon / 4
        estimates = np.maximum(self.phase_one_estimate, limits)
        second_target = (
            np.minimum(
                np.divide(
                    limits, 6 * estimates, out=np.zeros(self.n_arms), where=limits > 0
                ),
                limits / 2,
            )
            * horizon
        )
        for phase, target in enumerate((first_target, second_target)):
            arms = np.flatnonzero(self.phase_counts[phase] < target)
            if arms.size:
                self.phase = phase
                return np.eye(self.n_arms)[arms[0]]
        self.phase = 2
        estimate2 = np.maximum(self.phase_two.means, limits)
        positive = limits > 0
        required = np.divide(
            limits, estimate2, out=np.zeros(self.n_arms), where=positive
        )
        if required.sum() > 1:
            estimate2 = RevenueEstimator()(self.phase_two, limits)
            required = np.divide(
                limits, estimate2, out=np.zeros(self.n_arms), where=positive
            )
            if required.sum() > 1:
                return np.eye(self.n_arms)[_random_argmax(estimate2, rng)]
        third_target = np.maximum(required * horizon - first_target - second_target, 0)
        arms = np.flatnonzero(self.phase_counts[2] < third_target)
        if arms.size:
            return np.eye(self.n_arms)[arms[0]]
        self.phase = 3
        unseen = self._unpulled_arm()
        arm = (
            unseen
            if unseen is not None
            else _random_argmax(RevenueEstimator()(self.stats, limits), rng)
        )
        return np.eye(self.n_arms)[arm]

    def update(self, arm, reward):
        super().update(arm, reward)
        if self.phase < 3:
            self.phase_counts[self.phase, arm] += 1
        if self.phase == 0:
            self.phase_one_estimate = np.clip(
                self.stats.means, self.minimum_revenues, 1
            )
        if self.phase == 1:
            self.phase_two.update(arm, reward)

    def reset(self):
        super().reset()
        self.phase_counts.fill(0)
        self.phase_two.reset()
        self.phase_one_estimate = self.minimum_revenues.copy()
        self.phase = 0


class AnytimeRevenueETC(_RevenuePolicy):
    def __init__(self, n_arms, minimum_revenues):
        super().__init__(n_arms, minimum_revenues)
        self.learning = RunningStatistics(n_arms)
        self.phase = 0

    def _allocation(self, rng):
        limits = self.minimum_revenues
        estimate = np.maximum(self.learning.means, limits)
        required = np.divide(
            limits, estimate, out=np.zeros(self.n_arms), where=limits > 0
        )
        extra = np.maximum(required - limits, 0)
        phase_prob = np.array(
            [limits.sum(), min(extra.sum(), max(0, 1 - limits.sum())), 0.0]
        )
        phase_prob[2] = max(0, 1 - phase_prob[:2].sum())
        self.phase = int(rng.choice(3, p=phase_prob / phase_prob.sum()))
        if self.phase == 0:
            return limits / limits.sum()
        if self.phase == 1:
            return extra / extra.sum()
        arm = _random_argmax(RevenueEstimator()(self.stats, limits), rng)
        return np.eye(self.n_arms)[arm]

    def update(self, arm, reward):
        super().update(arm, reward)
        if self.phase == 1:
            self.learning.update(arm, reward)

    def reset(self):
        super().reset()
        self.learning.reset()
        self.phase = 0
