"""Fast and online MED from Baudry, Pesquerel, Degenne and Maillard (2023).

The fast policies use lower tangents of empirical K-inf. The online policies
use pairwise portfolio states and queued rounds, with no reward history.
"""

from collections import deque
import numpy as np

from ezmab._validation import arm_index, finite_float
from ezmab.components.constraints import BoundedSupport
from ezmab.components.divergences import BoundedKinf
from ezmab.components.portfolio import SoftBayes
from ezmab.policies.base import Policy, _random_argmax
from .imed import EmpiricalIMED, EmpiricalMED


class _FastDivergence:
    def __init__(self, n_arms, *, divergence=None, **kwargs):
        oracle = divergence or BoundedKinf()
        oracles = oracle if isinstance(oracle, (list, tuple)) else (oracle,)
        if not all(callable(getattr(o, "value_and_gradient", None)) for o in oracles):
            raise TypeError(
                "fast divergence must provide value_and_gradient(observations, target)"
            )
        super().__init__(n_arms, divergence=oracle, **kwargs)
        self._clear_tangents()

    def _clear_tangents(self):
        self._values = np.zeros(self.n_arms)
        self._gradients = np.zeros(self.n_arms)
        self._targets = np.zeros(self.n_arms)
        self._counts = np.full(self.n_arms, -1)

    def reset(self):
        super().reset()
        self._clear_tangents()

    def divergences(self):
        target = self.stats.means.max()
        for arm in range(self.n_arms):
            # An infinite tangent at the upper endpoint cannot be transported
            # to a different target; solve it again after leaving that endpoint.
            stale_boundary = (
                not np.isfinite(self._values[arm]) and target != self._targets[arm]
            )
            if self._counts[arm] != self.stats.counts[arm] or stale_boundary:
                if self.stats.means[arm] >= target:
                    value, slope = 0.0, 0.0
                else:
                    observations = np.asarray(self.stats.history.values(arm))
                    value, slope = self._oracles[arm].value_and_gradient(
                        observations, target
                    )
                self._values[arm], self._gradients[arm] = value, slope
                self._targets[arm], self._counts[arm] = target, self.stats.counts[arm]
        values = self._values.copy()
        finite = np.isfinite(values)
        values[finite] += self._gradients[finite] * (target - self._targets[finite])
        values[self.stats.means >= target] = 0
        return np.maximum(values, 0)


class FIMED(_FastDivergence, EmpiricalIMED):
    """Indexed MED with on-access exact K-inf and lower-tangent updates.

    Default known support is [0,1]. Stores full histories. Unlike a tolerance
    cache, each untouched arm is transported to the current best mean using the
    derivative of the last exact solve (paper Equation 6).
    """


class FMED(_FastDivergence, EmpiricalMED):
    """Randomized MED with the same lower-tangent oracle as FIMED."""


class OIMED(Policy):
    """Online indexed MED with O(K²) state and no reward history.

    ``variant='paper'`` follows Algorithms 1 and 10; the known mean upper bound
    defaults to support.upper - .001. The caller must ensure true means lie
    below it for the stated theoretical setting. ``variant='reference'`` uses
    the numerical supplement's .001 support inflation, normalized Soft-Bayes
    rate, updated-allocation log payoff and clipping of cumulative scores.
    ``duels=False`` is the explicitly non-guaranteed no-duels ablation.
    """

    def __init__(
        self,
        n_arms,
        *,
        support=BoundedSupport(),
        mean_upper=None,
        portfolio=None,
        greedy_scale=10.0,
        variant="paper",
        duels=True,
        regularization=0.001
    ):
        super().__init__(n_arms)
        if variant not in ("paper", "reference"):
            raise ValueError("variant must be 'paper' or 'reference'")
        self.support, self.variant, self.duels = support, variant, bool(duels)
        self.greedy_scale = finite_float(greedy_scale, "greedy_scale")
        self.regularization = finite_float(regularization, "regularization")
        if self.greedy_scale <= 0 or self.regularization <= 0:
            raise ValueError("greedy_scale and regularization must be positive")
        default = (
            support.upper if variant == "reference" else support.upper - regularization
        )
        self.mean_upper = finite_float(
            default if mean_upper is None else mean_upper, "mean_upper"
        )
        self.portfolio_upper = support.upper + (
            regularization if variant == "reference" else 0
        )
        if self.mean_upper >= self.portfolio_upper:
            raise ValueError(
                "mean_upper must be below the portfolio support upper bound"
            )
        self.portfolio = portfolio or SoftBayes(normalize_rate=variant == "reference")
        self._clear_online()

    def _clear_online(self):
        shape = (self.n_arms, self.n_arms)
        self.pair_counts = np.zeros(shape, dtype=np.int64)
        self.log_wealth = np.zeros(shape)
        self.portfolios = np.full(shape, 0.5)
        self._queue = deque()
        self._planned = None
        self._ablation_indices = np.full(self.n_arms, -np.inf)

    def reset(self):
        super().reset()
        self._clear_online()

    def _wins(self, leader, challenger, rng):
        n = self.pair_counts[challenger, leader]
        return n == 0 or self.log_wealth[challenger, leader] + np.log(n) <= np.log(
            self.stats.counts[leader]
        )

    def _plan(self, rng):
        means, counts = self.stats.means, self.stats.counts
        candidates = np.flatnonzero(counts == counts.max())
        leader = int(
            rng.choice(candidates[means[candidates] == means[candidates].max()])
        )
        if not self.duels:
            arm = _random_argmax(-self._ablation_indices, rng)
            self._queue.append((arm, arm, means.max(), True))
            return
        for challenger in range(self.n_arms):
            if challenger == leader:
                continue
            greedy = (
                self.pair_counts[challenger, leader]
                >= self.greedy_scale * np.sqrt(counts[leader])
                or means[leader] > self.mean_upper
                or (
                    self.variant == "reference"
                    and (
                        means[leader] >= self.mean_upper
                        or means[challenger] >= self.mean_upper
                    )
                )
            )
            if greedy:
                if means[challenger] > means[leader] or (
                    self.variant == "reference" and means[challenger] == means[leader]
                ):
                    self._queue.append((challenger, leader, means[leader], False))
            elif self._wins(leader, challenger, rng):
                self._queue.append((challenger, leader, means[leader], True))
        if not self._queue:
            self._queue.append((leader, leader, means[leader], False))

    def select(self, rng):
        if self._planned is None:
            arm = self._unpulled_arm()
            if arm is not None:
                self._planned = (arm, arm, 0.0, False)
            else:
                if not self._queue:
                    self._plan(rng)
                self._planned = self._queue.popleft()
        return self._planned[0]

    def update(self, arm, reward):
        arm, reward = arm_index(arm, self.n_arms), finite_float(reward, "reward")
        self.support.validate(reward)
        if self._planned is None or arm != self._planned[0]:
            raise ValueError("update must match the selected arm")
        if not self.duels:
            # The supplement's per-arm ablation updates only the pulled arm's
            # stale index, using the best mean AFTER observing this reward.
            super().update(arm, reward)
            target, count = self.stats.means.max(), int(self.stats.counts[arm])
            if np.isclose(self.stats.means[arm], target):
                index = np.log(count)
            elif np.isclose(target, self.support.upper):
                index = np.inf
            else:
                payoff = (self.portfolio_upper - reward) / (
                    self.portfolio_upper - target
                )
                new = self.portfolio(self.portfolios[arm, arm], payoff, count)
                score = self.log_wealth[arm, arm] + np.log1p(new * (payoff - 1))
                if self.variant == "reference":
                    score = min(
                        score, count * np.log(1 / (self.portfolio_upper - target))
                    )
                self.portfolios[arm, arm], self.log_wealth[arm, arm] = new, score
                self.pair_counts[arm, arm] += 1
                index = score + np.log(count)
            self._ablation_indices[arm] = index
            self._planned = None
            return
        _, leader, reference, online = self._planned
        if online and reference < self.portfolio_upper:
            payoff = (self.portfolio_upper - reward) / (
                self.portfolio_upper - reference
            )
            old = self.portfolios[arm, leader]
            count = int(self.pair_counts[arm, leader]) + 1
            new = self.portfolio(old, payoff, count)
            # Both paper pseudocode and supplied implementation update lambda
            # before adding its log payoff; retain that explicit convention.
            increment = np.log1p(new * (payoff - 1))
            score = self.log_wealth[arm, leader] + increment
            if self.variant == "reference":
                updated_mean = (self.stats.reward_sums[arm] + reward) / (
                    self.stats.counts[arm] + 1
                )
                score = (
                    0.0
                    if updated_mean >= reference
                    else max(
                        0.0,
                        min(
                            score,
                            count * np.log(1 / (self.portfolio_upper - reference)),
                        ),
                    )
                )
            self.log_wealth[arm, leader] = score
            self.portfolios[arm, leader] = new
            self.pair_counts[arm, leader] = count
        super().update(arm, reward)
        self._planned = None


class OMED(OIMED):
    """Online randomized MED; challenger wins with min(1, exp(-log_wealth))."""

    def _wins(self, leader, challenger, rng):
        return rng.random() < np.exp(-max(0.0, self.log_wealth[challenger, leader]))


class DiscretizedIMED(Policy):
    """IMED after mean-preserving stochastic rounding to a known fixed grid.

    Stores only grid counts, using O(K*M) memory for M grid points. The default
    grid has 11 equally spaced points on [0,1]. This is a fixed-grid approximation
    from Riou and Honda, evaluated in the fast nonparametric paper's Appendix D/F.6.
    """

    def __init__(self, n_arms, *, grid=None, n_bins=10, support=BoundedSupport()):
        from ezmab._validation import integer

        super().__init__(n_arms)
        self.support = support
        self.grid = (
            np.linspace(
                support.lower, support.upper, integer(n_bins, "n_bins", minimum=1) + 1
            )
            if grid is None
            else np.asarray(grid, dtype=float).copy()
        )
        if (
            self.grid.ndim != 1
            or len(self.grid) < 2
            or not np.all(np.isfinite(self.grid))
            or np.any(np.diff(self.grid) <= 0)
            or self.grid[0] > support.lower
            or self.grid[-1] < support.upper
        ):
            raise ValueError("grid must be strictly increasing and cover the support")
        self.oracle = BoundedKinf(
            BoundedSupport(float(self.grid[0]), float(self.grid[-1]))
        )
        self.grid_counts = np.zeros((self.n_arms, len(self.grid)), dtype=np.int64)
        self._pending = None

    def reset(self):
        super().reset()
        self.grid_counts.fill(0)
        self._pending = None

    def select(self, rng):
        if self._pending is None:
            arm = self._unpulled_arm()
            if arm is None:
                means = self.grid_counts @ self.grid / self.stats.counts
                target = means.max()
                divs = np.array(
                    [
                        self.oracle.value_and_gradient(self.grid, target, row)[0]
                        for row in self.grid_counts
                    ]
                )
                arm = _random_argmax(
                    -(self.stats.counts * divs + np.log(self.stats.counts)), rng
                )
            self._pending = (arm, rng.random())
        return self._pending[0]

    def update(self, arm, reward):
        arm, reward = arm_index(arm, self.n_arms), finite_float(reward, "reward")
        self.support.validate(reward)
        if self._pending is None or arm != self._pending[0]:
            raise ValueError("update must match the selected arm")
        left = int(
            np.clip(
                np.searchsorted(self.grid, reward, side="right") - 1,
                0,
                len(self.grid) - 2,
            )
        )
        probability = (reward - self.grid[left]) / (
            self.grid[left + 1] - self.grid[left]
        )
        index = left + int(self._pending[1] < probability)
        self.grid_counts[arm, index] += 1
        super().update(arm, reward)
        self._pending = None
