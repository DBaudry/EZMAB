"""IMED and MED action rules over interchangeable divergence oracles."""

import numpy as np

from mab_library._validation import integer
from mab_library.components.constraints import PowerMoment
from mab_library.components.divergences import GaussianKL, BoundedKinf, MomentKinf
from mab_library.components._per_arm import per_arm
from mab_library.policies.base import Policy, _random_argmax


class _DivergencePolicy(Policy):
    def __init__(self, n_arms, *, divergence=None, empirical=False, initial_pulls=1):
        super().__init__(n_arms, store_history=empirical)
        self.divergence = divergence or (BoundedKinf() if empirical else GaussianKL())
        self._oracles = per_arm(self.divergence, self.n_arms)
        self.empirical = bool(empirical)
        self.initial_pulls = integer(initial_pulls, "initial_pulls", minimum=1)

    def _initial_arm(self):
        if self.stats.n_observations < self.n_arms * self.initial_pulls:
            return self.stats.n_observations % self.n_arms
        return None

    def update(self, arm, reward):
        from mab_library._validation import finite_float, arm_index

        arm = arm_index(arm, self.n_arms)
        reward = finite_float(reward, "reward")
        divergence = self._oracles[arm]
        if hasattr(divergence, "support"):
            divergence.support.validate(reward)
        elif hasattr(divergence, "validate"):
            divergence.validate(reward)
        super().update(arm, reward)

    def divergences(self):
        target = self.stats.means.max()
        values = []
        for arm, mean in enumerate(self.stats.means):
            if mean >= target:
                values.append(0.0)
            else:
                x = (
                    np.asarray(self.stats.history.values(arm))
                    if self.empirical
                    else mean
                )
                values.append(self._oracles[arm](x, target))
        values = np.asarray(values, dtype=float)
        if np.any(np.isnan(values)) or np.any(values < -1e-12):
            raise ValueError("divergences must be nonnegative and not NaN")
        return np.maximum(0, values)


class IMED(_DivergencePolicy):
    """Minimize n*KL(empirical mean, best empirical mean) + log(n).

    Default divergence is Gaussian with known variance one.
    """

    def select(self, rng):
        arm = self._initial_arm()
        if arm is not None:
            return arm
        indices = self.stats.counts * self.divergences() + np.log(self.stats.counts)
        return _random_argmax(-indices, rng)


class MED(_DivergencePolicy):
    """Draw with probabilities proportional to exp(-n*divergence).

    ``count_correction=True`` applies the historical MED_exp factor 1/(1+1/n).
    """

    def __init__(
        self, n_arms, *, count_correction=False, cache_tolerance=None, **kwargs
    ):
        super().__init__(n_arms, **kwargs)
        self.count_correction = bool(count_correction)
        if cache_tolerance is not None:
            from mab_library._validation import finite_float

            cache_tolerance = finite_float(cache_tolerance, "cache_tolerance")
            if cache_tolerance < 0:
                raise ValueError("cache_tolerance must be nonnegative")
        self.cache_tolerance = cache_tolerance
        self._cached_divergences = None
        self._cached_target = None
        self._updated_arm = None

    def divergences(self):
        target = self.stats.means.max()
        if (
            self.cache_tolerance is None
            or self._cached_divergences is None
            or abs(target - self._cached_target) >= self.cache_tolerance
        ):
            values = super().divergences()
        else:
            values = self._cached_divergences.copy()
            arm = self._updated_arm
            if arm is not None:
                observations = (
                    np.asarray(self.stats.history.values(arm))
                    if self.empirical
                    else self.stats.means[arm]
                )
                values[arm] = (
                    0.0
                    if self.stats.means[arm] >= target
                    else self._oracles[arm](observations, target)
                )
        self._cached_divergences, self._cached_target = values.copy(), target
        return values

    def update(self, arm, reward):
        super().update(arm, reward)
        self._updated_arm = arm

    def reset(self):
        super().reset()
        self._cached_divergences = self._cached_target = self._updated_arm = None

    @property
    def probabilities(self):
        if np.any(self.stats.counts == 0):
            return np.full(self.n_arms, 1 / self.n_arms)
        divs = self.divergences()
        if self.count_correction:
            divs /= 1 + 1 / self.stats.counts
        logp = -self.stats.counts * divs
        weights = np.exp(logp - logp.max())
        return weights / weights.sum()

    def select(self, rng):
        arm = self._initial_arm()
        return (
            arm
            if arm is not None
            else int(rng.choice(self.n_arms, p=self.probabilities))
        )


class EmpiricalIMED(IMED):
    """IMED with empirical K-inf; assumes support [0,1] by default."""

    def __init__(self, n_arms, *, divergence=None, **kwargs):
        super().__init__(n_arms, divergence=divergence, empirical=True, **kwargs)


class EmpiricalMED(MED):
    """MED with empirical K-inf; assumes support [0,1] by default."""

    def __init__(self, n_arms, *, divergence=None, **kwargs):
        super().__init__(n_arms, divergence=divergence, empirical=True, **kwargs)


class HMED(EmpiricalMED):
    def __init__(
        self,
        n_arms,
        *,
        constraint=PowerMoment(centered=True),
        solver="CLARABEL",
        **kwargs,
    ):
        super().__init__(n_arms, divergence=MomentKinf(constraint, solver), **kwargs)


__all__ = ["IMED", "MED", "EmpiricalIMED", "EmpiricalMED", "HMED"]
