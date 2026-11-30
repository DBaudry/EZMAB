"""Bootstrap and perturbed-history action rules."""

import numpy as np

from mab_library._validation import finite_float, integer
from mab_library.distributions import Bernoulli
from mab_library.policies.base import Policy, _random_argmax


class BootstrapThompsonSampling(Policy):
    """Resample histories, optionally augmented with freshly drawn prior data.

    ``prior_size=0`` is the legacy vanilla_bootstrap. A prior is a reward law
    with sample(rng,size), not a callable using NumPy's global RNG.
    """

    def __init__(self, n_arms, *, prior=None, prior_size=0):
        super().__init__(n_arms, store_history=True)
        self.prior_size = integer(prior_size, "prior_size")
        if self.prior_size and prior is None:
            raise ValueError("prior is required when prior_size > 0")
        self.prior = prior

    def select(self, rng):
        arm = self._unpulled_arm()
        if arm is not None:
            return arm
        draws = []
        for arm in range(self.n_arms):
            x = np.asarray(self.stats.history.values(arm))
            if self.prior_size:
                x = np.append(x, self.prior.sample(rng, size=self.prior_size))
            draws.append(rng.choice(x, size=len(x), replace=True).mean())
        return _random_argmax(np.asarray(draws), rng)


class PHE(Policy):
    """Perturbed history: add floor(a*n)+1 artificial observations each draw.

    The default perturbation is Bernoulli(1/2), on [0,1]. Configure a reward
    law explicitly when using another reward scale.
    """

    def __init__(self, n_arms, a=2.0, *, perturbation=None, artificial_offset=1):
        super().__init__(n_arms)
        self.a = finite_float(a, "a")
        if self.a < 0:
            raise ValueError("a must be nonnegative")
        self.perturbation = perturbation or Bernoulli(0.5)
        self.artificial_offset = integer(artificial_offset, "artificial_offset")

    def select(self, rng):
        arm = self._unpulled_arm()
        if arm is not None:
            return arm
        indices = []
        for n, total in zip(self.stats.counts, self.stats.reward_sums):
            m = int(self.a * n) + self.artificial_offset
            indices.append(
                (total + np.sum(self.perturbation.sample(rng, size=m))) / (n + m)
            )
        return _random_argmax(np.asarray(indices), rng)


class ReBoot(Policy):
    """Residual bootstrap with two artificial residuals, scale sigma=1.

    A custom weight sampler accepts (rng, size). ``gaussian=True`` integrates
    independent standard normal weights analytically (legacy ReBootG).
    """

    def __init__(self, n_arms, sigma=1.0, *, gaussian=False, weights=None):
        super().__init__(n_arms, store_history=True)
        self.sigma = finite_float(sigma, "sigma")
        if self.sigma < 0:
            raise ValueError("sigma must be nonnegative")
        if gaussian and weights is not None:
            raise ValueError("Gaussian shortcut requires standard normal weights")
        self.gaussian, self.weights = bool(gaussian), weights

    def select(self, rng):
        arm = self._unpulled_arm()
        if arm is not None:
            return arm
        draws = []
        for arm, mean in enumerate(self.stats.means):
            x = np.asarray(self.stats.history.values(arm))
            m = len(x) + 2
            e = np.append(x - mean, [np.sqrt(m) * self.sigma, -np.sqrt(m) * self.sigma])
            if self.gaussian:
                draw = rng.normal(0, np.linalg.norm(e) / m)
            else:
                w = (
                    rng.normal(size=m)
                    if self.weights is None
                    else np.asarray(self.weights(rng, m))
                )
                if w.shape != e.shape or not np.all(np.isfinite(w)):
                    raise ValueError(
                        "weights must return a finite vector of the requested length"
                    )
                draw = np.mean(e * w)
            draws.append(mean + draw)
        return _random_argmax(np.asarray(draws), rng)


class ReBootG(ReBoot):
    def __init__(self, n_arms, sigma=1.0):
        super().__init__(n_arms, sigma, gaussian=True)


__all__ = ["BootstrapThompsonSampling", "PHE", "ReBoot", "ReBootG"]
