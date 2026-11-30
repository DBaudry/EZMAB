"""One-pull revenue policies, including paper and archived implementations."""

import numpy as np
from scipy.special import softmax
from mab_library._validation import finite_float, integer
from mab_library.components.revenue import maxlog
from mab_library.policies.revenue._base import _RevenuePolicy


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
