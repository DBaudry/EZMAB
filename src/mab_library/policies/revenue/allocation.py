"""One-pull revenue policies, including paper and archived implementations."""

import numpy as np
from scipy.special import softmax
from ..._validation import arm_index, finite_float, integer
from ...components.constraints import BoundedSupport
from ...components.revenue import maxlog, RevenueEstimator, MinimumRevenueAllocation
from ...state import RunningStatistics
from ..base import Policy, _random_argmax


class _RevenuePolicy(Policy):
    def __init__(self, n_arms, minimum_revenues):
        super().__init__(n_arms)
        limits = np.asarray(minimum_revenues, float)
        if (
            limits.shape != (n_arms,)
            or not np.all(np.isfinite(limits))
            or np.any(limits < 0)
            or limits.sum() > 1 + 1e-12
        ):
            raise ValueError(
                "minimum_revenues must be nonnegative and sum to at most one"
            )
        self.minimum_revenues = limits.copy()
        self._pending = None
        self.last_allocation = np.full(n_arms, 1 / n_arms)

    def select(self, rng):
        if self._pending is None:
            p = np.asarray(self._allocation(rng), float)
            if (
                p.shape != (self.n_arms,)
                or not np.all(np.isfinite(p))
                or np.any(p < -1e-12)
                or not np.isclose(p.sum(), 1)
            ):
                raise ValueError("allocation must be a probability vector")
            p = np.maximum(p, 0)
            self.last_allocation = p / p.sum()
            self._pending = int(rng.choice(self.n_arms, p=self.last_allocation))
        return self._pending

    def update(self, arm, reward):
        arm = arm_index(arm, self.n_arms)
        BoundedSupport().validate(reward)
        if arm != self._pending:
            raise ValueError("update must follow select for the selected arm")
        super().update(arm, reward)
        self._pending = None

    def reset(self):
        super().reset()
        self._pending = None
        self.last_allocation.fill(1 / self.n_arms)


class RevenueBanditPolicy(_RevenuePolicy):
    """Archived Bandit rule; the estimator can be greedy, UCB or KL-UCB."""

    def __init__(self, n_arms, minimum_revenues, *, estimator=None):
        super().__init__(n_arms, minimum_revenues)
        self.estimator = estimator or RevenueEstimator()

    def _allocation(self, rng):
        return np.eye(self.n_arms)[
            _random_argmax(self.estimator(self.stats, self.minimum_revenues), rng)
        ]


class FairRevenuePolicy(RevenueBanditPolicy):
    def __init__(
        self, n_arms, minimum_revenues, *, fair_allocation=None, estimator=None
    ):
        super().__init__(n_arms, minimum_revenues, estimator=estimator)
        self.fair_allocation = fair_allocation or MinimumRevenueAllocation()

    def _allocation(self, rng):
        unpulled = self._unpulled_arm()
        if unpulled is not None:
            return np.eye(self.n_arms)[unpulled]
        q = self.fair_allocation(self.stats, self.minimum_revenues)
        best = _random_argmax(self.estimator(self.stats, self.minimum_revenues), rng)
        q[best] += max(0, 1 - q.sum())
        return q / q.sum()


class LagrangeBwK(_RevenuePolicy):
    """Noncontextual covering instance of Slivkins et al.'s LagrangeCBwLC.

    The primal learner is EXP3.P and the dual learner is full-feedback Hedge.
    Positive revenue targets are covering resources; one extra resource tracks
    time. Rewards have support [0,1]. ``eta`` is the Lagrangian multiplier radius,
    not either learner's step size. Its default uses the budget-dependent scaling
    of COLT 2023, Theorem 9, with a unit-constant regret proxy (see the audit).

    ``variant="archived"`` reproduces the historical fairbandits adaptation,
    including its known discrepancies. It is for reproducing old experiments.
    """

    def __init__(
        self,
        n_arms,
        minimum_revenues,
        horizon=2000,
        *,
        eta=None,
        delta=None,
        variant="paper",
    ):
        super().__init__(n_arms, minimum_revenues)
        self.horizon = integer(horizon, "horizon", minimum=1)
        if variant not in ("paper", "archived"):
            raise ValueError("variant must be 'paper' or 'archived'")
        if variant == "archived" and (eta is not None or delta is not None):
            raise ValueError("archived variant fixes eta and delta")
        self.variant = variant
        self.gamma = min(
            0.6, 2 * np.sqrt(0.6 * n_arms * np.log(max(2, n_arms)) / self.horizon)
        )
        self.weights = np.zeros(n_arms)
        self.positive = self.minimum_revenues > 0
        d = int(self.positive.sum()) + (variant == "paper")
        self.constraint_weights = np.zeros(d)
        self.delta = (
            1 / max(2, self.horizon) if delta is None else finite_float(delta, "delta")
        )
        if not 0 < self.delta < 1:
            raise ValueError("delta must lie strictly between zero and one")
        self.alpha = 2 * np.sqrt(np.log(n_arms * self.horizon / self.delta))
        self.minimum_budget_rate = (
            float(self.minimum_revenues[self.positive].min())
            if self.positive.any()
            else 1.0
        )
        if variant == "archived":
            self.alpha = 2 * np.sqrt(np.log(max(2, n_arms * self.horizon**2)))
            self.eta = np.sqrt(
                self.horizon
                / np.sqrt(n_arms * self.horizon * np.log(max(2, n_arms * self.horizon)))
            )
        else:
            regret_proxy = np.sqrt(
                n_arms * self.horizon * np.log(max(2, d * self.horizon / self.delta))
            )
            self.eta = (
                max(
                    1.0, np.sqrt(self.minimum_budget_rate * self.horizon / regret_proxy)
                )
                if eta is None
                else finite_float(eta, "eta")
            )
            if self.eta < 1:
                raise ValueError("eta must be at least one")
        self.dual_step = np.sqrt(8 * np.log(max(1, d)) / self.horizon)

    def _allocation(self, rng):
        return (1 - self.gamma) * softmax(self.weights) + self.gamma / self.n_arms

    def update(self, arm, reward):
        super().update(arm, reward)
        if self.variant == "archived":
            lagrangian = self._archived_payoff(arm, reward)
        elif self.positive.any():
            # Eq. (3.1): g_i = c_i / lambda_i - 1 for covering
            # resources, and g_time = 0. The dual distribution is chosen
            # BEFORE this round's outcome (Algorithm 1).
            rho = softmax(self.constraint_weights)
            b = self.minimum_budget_rate
            scaled_g_plus_one = np.zeros(len(rho))
            scaled_g_plus_one[-1] = b  # g_time = 0
            if self.positive[arm]:
                position = np.count_nonzero(self.positive[:arm])
                scaled_g_plus_one[position] = (b / self.minimum_revenues[arm]) * reward
            # L lies in [-eta, 1 + eta*(1/b-1)]. This fixed affine
            # normalization feeds valid [0,1] gains/costs to both learners.
            # Multiply by b first to avoid division by a tiny budget.
            payoffs = (b * reward + self.eta * scaled_g_plus_one) / (b + self.eta)
            lagrangian = float(rho @ payoffs)
            self.constraint_weights -= self.dual_step * payoffs
            self.constraint_weights -= self.constraint_weights.max()
        else:
            lagrangian = reward
        self.weights += (
            self.gamma
            / (3 * self.n_arms)
            * self.alpha
            / (self.last_allocation * np.sqrt(self.n_arms * self.horizon))
        )
        self.weights[arm] += (
            self.gamma / (3 * self.n_arms) * lagrangian / self.last_allocation[arm]
        )
        self.weights -= self.weights.max()

    def _archived_payoff(self, arm, reward):
        g = -np.ones(self.n_arms)
        if self.minimum_revenues[arm] > 0:
            g[arm] += reward / self.minimum_revenues[arm]
        if self.positive.any():
            g *= self.minimum_revenues[self.positive].min()
            self.constraint_weights -= (
                np.sqrt(np.log(max(2, self.n_arms)) / self.horizon) * g[self.positive]
            )
            rho = softmax(self.constraint_weights)
            lagrangian = (reward + self.eta * (rho @ g[self.positive])) / (
                self.eta * np.sum(1 / self.minimum_revenues[self.positive] - 1) + 1
            )
        else:
            lagrangian = reward
        return lagrangian

    def reset(self):
        super().reset()
        self.weights.fill(0)
        self.constraint_weights.fill(0)


class BanditQ(_RevenuePolicy):
    """Bandit-feedback BanditQ, with V=sqrt(horizon) and [0,1] rewards.

    Queue order and adaptive FTRL match the author's UAI 2024 MATLAB code.
    This is a long-term constraint method, not a per-round revenue guarantee.
    """

    def __init__(self, n_arms, minimum_revenues, horizon=2000):
        super().__init__(n_arms, minimum_revenues)
        self.horizon = integer(horizon, "horizon", minimum=1)
        self.queue = np.zeros(n_arms)
        self.probabilities = np.full(n_arms, 1 / n_arms)
        self.cumulative_scores = np.zeros(n_arms)
        self.scale, self.eta = 1.0, float(n_arms)

    def _allocation(self, rng):
        gamma = min(0.5, np.sqrt(self.n_arms / max(1, self.stats.n_observations)))
        return (1 - gamma) * self.probabilities + gamma / self.n_arms

    def update(self, arm, reward):
        super().update(arm, reward)
        self.queue += self.minimum_revenues
        self.queue[arm] -= reward
        np.maximum(self.queue, 0, out=self.queue)
        scores = np.zeros(self.n_arms)
        scores[arm] = (
            (self.queue[arm] + np.sqrt(self.horizon))
            * reward
            / self.last_allocation[arm]
        )
        self.cumulative_scores += scores
        p = self.probabilities
        q = maxlog(self.eta * scores - 1 / p)
        bregman = -np.log(q).sum() + np.log(p).sum() + np.sum((q - p) / p)
        increment = scores @ (q - p) - bregman / self.eta
        self.scale += max(0, increment)  # dual optimality makes this >=0; clip roundoff
        self.eta = self.n_arms / self.scale
        self.probabilities = maxlog(self.cumulative_scores * self.eta)

    def reset(self):
        super().reset()
        self.queue.fill(0)
        self.probabilities.fill(1 / self.n_arms)
        self.cumulative_scores.fill(0)
        self.scale, self.eta = 1.0, float(self.n_arms)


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
