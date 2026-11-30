"""Upper confidence bound policy."""

import numpy as np

from mab_library._validation import finite_float
from mab_library.components.confidence import (
    GaussianConfidence,
    KLConfidence,
    invert_divergence,
)
from mab_library.components.divergences import BoundedKinf
from mab_library.components.schedules import LogExploration
from mab_library.components._per_arm import per_arm
from mab_library.policies.base import Policy, _random_argmax


class UCB(Policy):
    """Select the largest empirical mean plus a confidence bonus.

    After pulling each arm once, the index is
    ``mean + exploration * sqrt(2 * log(total_pulls) / arm_pulls)``.
    ``exploration`` sets the reward scale; the default is the historical UCB1
    baseline for rewards in [0, 1]. For Gaussian rewards it can be set to a
    known upper bound on the arms' standard deviations.
    """

    def __init__(
        self, n_arms: int, exploration: float = 1.0, *, confidence=None, schedule=None
    ) -> None:
        super().__init__(n_arms)
        self.exploration = finite_float(exploration, "exploration")
        if self.exploration < 0:
            raise ValueError("exploration must be nonnegative")
        self.confidence = confidence or GaussianConfidence()
        self._bounds = per_arm(self.confidence, self.n_arms)
        self.schedule = schedule or LogExploration()

    def select(self, rng: np.random.Generator) -> int:
        unpulled = self._unpulled_arm()
        if unpulled is not None:
            return unpulled
        budget = finite_float(
            self.schedule(self.stats.n_observations), "exploration budget"
        )
        if budget < 0:
            raise ValueError("exploration budget must be nonnegative")
        indices = [
            m + self.exploration * (bound(m, int(n), budget) - m)
            for m, n, bound in zip(self.stats.means, self.stats.counts, self._bounds)
        ]
        return _random_argmax(np.asarray(indices), rng)


class KLUCB(UCB):
    """KL-UCB; default Gaussian divergence with known unit variance."""

    def __init__(self, n_arms, *, divergence=None, confidence=None, schedule=None):
        if divergence is not None and confidence is not None:
            raise ValueError("supply divergence or confidence, not both")
        if confidence is not None:
            bound = confidence
        elif divergence is None:
            bound = KLConfidence()
        elif isinstance(divergence, (list, tuple)):
            bound = [KLConfidence(d) for d in per_arm(divergence, n_arms)]
        else:
            bound = KLConfidence(divergence)
        super().__init__(n_arms, confidence=bound, schedule=schedule)

    def update(self, arm, reward):
        from mab_library._validation import arm_index

        arm = arm_index(arm, self.n_arms)
        reward = finite_float(reward, "reward")
        divergence = getattr(self._bounds[arm], "divergence", None)
        if hasattr(divergence, "validate"):
            divergence.validate(reward)
        super().update(arm, reward)


class EmpiricalKLUCB(Policy):
    """Invert an empirical K-inf oracle; bounded [0,1] by default."""

    def __init__(self, n_arms, *, divergence=None, upper=None, schedule=None):
        super().__init__(n_arms, store_history=True)
        self.divergence = divergence or BoundedKinf()
        self._oracles = per_arm(self.divergence, self.n_arms)
        self.upper = (
            np.array([getattr(d, "upper", np.inf) for d in self._oracles])
            if upper is None
            else np.broadcast_to(upper, (self.n_arms,)).copy()
        )
        if np.any(np.isnan(self.upper)):
            raise ValueError("upper bounds must not be NaN")
        self.schedule = schedule or LogExploration()

    def update(self, arm, reward):
        from mab_library._validation import arm_index

        arm = arm_index(arm, self.n_arms)
        reward = finite_float(reward, "reward")
        if hasattr(self._oracles[arm], "support"):
            self._oracles[arm].support.validate(reward)
        super().update(arm, reward)

    def select(self, rng):
        arm = self._unpulled_arm()
        if arm is not None:
            return arm
        budget = finite_float(
            self.schedule(self.stats.n_observations), "exploration budget"
        )
        if budget < 0:
            raise ValueError("exploration budget must be nonnegative")
        indices = []
        for arm, n in enumerate(self.stats.counts):
            x = np.asarray(self.stats.history.values(arm))
            if x.mean() > self.upper[arm]:
                indices.append(np.inf)  # empirical law violates its assumed model
            else:
                indices.append(
                    invert_divergence(
                        x.mean(),
                        budget / n,
                        lambda target: self._oracles[arm](x, target),
                        upper=self.upper[arm],
                    )
                )
        return _random_argmax(np.asarray(indices), rng)


class MOSS(UCB):
    """MOSS index; uses supplied horizon or an anytime time-dependent variant."""

    def __init__(self, n_arms, *, horizon=None, exploration=1.0, confidence=None):
        from mab_library._validation import integer

        super().__init__(n_arms, exploration, confidence=confidence)
        self.horizon = (
            None if horizon is None else integer(horizon, "horizon", minimum=1)
        )

    def select(self, rng):
        arm = self._unpulled_arm()
        if arm is not None:
            return arm
        time = self.stats.n_observations if self.horizon is None else self.horizon
        indices = [
            m
            + self.exploration
            * (bound(m, int(n), max(0, np.log(time / (self.n_arms * n)))) - m)
            for m, n, bound in zip(self.stats.means, self.stats.counts, self._bounds)
        ]
        return _random_argmax(np.asarray(indices), rng)


class CachedEmpiricalKLUCB(EmpiricalKLUCB):
    """Fixed-horizon KL-UCB with exact caching of unchanged arm indices.

    Replaces the broken legacy KL_UCB_proxy branch. All dirty arms are updated;
    changing empirical reference values cannot leave stale indices behind.
    """

    def __init__(self, n_arms, horizon, **kwargs):
        from mab_library._validation import integer

        super().__init__(n_arms, **kwargs)
        self.horizon = integer(horizon, "horizon", minimum=1)
        self._indices = np.full(self.n_arms, np.inf)
        self._dirty = set(range(self.n_arms))

    def update(self, arm, reward):
        from mab_library._validation import arm_index

        arm = arm_index(arm, self.n_arms)
        super().update(arm, reward)
        self._dirty.add(arm)

    def select(self, rng):
        arm = self._unpulled_arm()
        if arm is not None:
            return arm
        budget = finite_float(self.schedule(self.horizon), "exploration budget")
        if budget < 0:
            raise ValueError("exploration budget must be nonnegative")
        for arm in sorted(self._dirty):
            x = np.asarray(self.stats.history.values(arm))
            self._indices[arm] = (
                np.inf
                if x.mean() > self.upper[arm]
                else invert_divergence(
                    x.mean(),
                    budget / len(x),
                    lambda target: self._oracles[arm](x, target),
                    upper=self.upper[arm],
                )
            )
        self._dirty.clear()
        return _random_argmax(self._indices, rng)

    def reset(self):
        super().reset()
        self._indices.fill(np.inf)
        self._dirty = set(range(self.n_arms))


class RobustUCB(UCB):
    """Legacy R_UCB_LT: mean + sqrt(f(t)*log(t)/n), default f=log."""

    def __init__(self, n_arms, growth=np.log):
        self.growth = growth
        super().__init__(
            n_arms,
            confidence=GaussianConfidence(0.5),
            schedule=lambda t: float(growth(t) * np.log(t)),
        )


class UCBTuned(UCB):
    """UCB1-Tuned for rewards on [0,1]."""

    def __init__(self, n_arms):
        super().__init__(n_arms)
        self._squares = np.zeros(self.n_arms)

    def update(self, arm, reward):
        from mab_library._validation import arm_index
        from mab_library.components.constraints import BoundedSupport

        arm = arm_index(arm, self.n_arms)
        reward = finite_float(reward, "reward")
        BoundedSupport().validate(reward)
        super().update(arm, reward)
        self._squares[arm] += reward**2

    def reset(self):
        super().reset()
        self._squares.fill(0)

    def select(self, rng):
        arm = self._unpulled_arm()
        if arm is not None:
            return arm
        n, means = self.stats.counts, self.stats.means
        logt = np.log(self.stats.n_observations)
        variance = np.maximum(0, self._squares / n - means**2)
        bonus = np.sqrt(logt / n * np.minimum(0.25, variance + np.sqrt(2 * logt / n)))
        return _random_argmax(means + bonus, rng)
