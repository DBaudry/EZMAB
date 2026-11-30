"""Sampled and quadrature IDS, and exact finite-latent-model IDS."""

import numpy as np
from scipy.special import xlogy
from mab_library._validation import arm_index, finite_float, integer
from mab_library.components.posteriors import GaussianPosterior, BetaBernoulliPosterior
from mab_library.components.information import (
    information_ratio_allocation,
    sample_optimal_moments,
    grid_optimal_moments,
    information_scores,
)
from mab_library.policies.base import Policy


class InformationDirectedSampling(Policy):
    """Independent-arm IDS with a pluggable conjugate posterior.

    Gaussian models use the variance information surrogate (VIDS); Bernoulli
    models can use exact predictive mutual information. Proper priors are
    required because IDS evaluates all arms before initialization.
    """

    def __init__(
        self,
        n_arms,
        *,
        posterior=None,
        samples=1000,
        variance=True,
        method="sample",
        grid_size=1001,
        grid_range=10.0,
        randomized=True,
        commit_threshold=None,
    ):
        super().__init__(n_arms)
        self.posterior = posterior or GaussianPosterior(prior_precision=1.0)
        if not isinstance(self.posterior, (GaussianPosterior, BetaBernoulliPosterior)):
            raise TypeError("IDS requires a Gaussian or Beta-Bernoulli posterior")
        if isinstance(self.posterior, GaussianPosterior):
            if self.posterior.prior_precision <= 0 or not variance:
                raise ValueError(
                    "Gaussian IDS requires a proper prior and variance=True"
                )
            self.posterior.parameters(self.stats)
        self.samples = integer(samples, "samples", minimum=2)
        self.grid_size = integer(grid_size, "grid_size", minimum=10)
        self.grid_range = finite_float(grid_range, "grid_range")
        if method not in ("sample", "grid") or self.grid_range <= 0:
            raise ValueError("method must be sample/grid and grid_range positive")
        self.method, self.variance, self.randomized = (
            method,
            bool(variance),
            bool(randomized),
        )
        self.commit_threshold = commit_threshold
        if (
            commit_threshold is not None
            and not 0.5 < finite_float(commit_threshold, "commit_threshold") <= 1
        ):
            raise ValueError("commit_threshold must lie in (.5,1]")
        self.committed_arm = None
        self.last_allocation = np.full(n_arms, 1 / n_arms)
        self.optimal_probabilities = self.last_allocation.copy()

    def select(self, rng):
        if self.committed_arm is not None:
            return self.committed_arm
        if self.method == "grid":
            p, conditional, mean = grid_optimal_moments(
                self.posterior, self.stats, self.grid_size, self.grid_range
            )
        else:
            pars = self.posterior.parameters(self.stats)
            if isinstance(self.posterior, GaussianPosterior):
                draws = rng.normal(
                    pars[0][:, None],
                    np.sqrt(pars[1])[:, None],
                    (self.n_arms, self.samples),
                )
            else:
                draws = rng.beta(
                    pars[0][:, None], pars[1][:, None], (self.n_arms, self.samples)
                )
            p, conditional, mean = sample_optimal_moments(draws)
        self.optimal_probabilities = p
        delta, gain = information_scores(p, conditional, mean, variance=self.variance)
        self.last_allocation = information_ratio_allocation(
            delta, gain, randomized=self.randomized
        )
        if self.commit_threshold is not None and p.max() >= self.commit_threshold:
            self.committed_arm = int(np.argmax(p))
            self.last_allocation = np.eye(self.n_arms)[self.committed_arm]
        return int(rng.choice(self.n_arms, p=self.last_allocation))

    def update(self, arm, reward):
        self.posterior.validate(reward)
        super().update(arm, reward)

    def reset(self):
        super().reset()
        self.committed_arm = None
        self.last_allocation.fill(1 / self.n_arms)
        self.optimal_probabilities.fill(1 / self.n_arms)


class BernoulliIDS(InformationDirectedSampling):
    def __init__(
        self, n_arms, *, alpha=1.0, beta=1.0, variance=False, randomized=None, **kwargs
    ):
        super().__init__(
            n_arms,
            posterior=BetaBernoulliPosterior(alpha, beta),
            variance=variance,
            randomized=(not variance) if randomized is None else randomized,
            **kwargs,
        )


class GaussianVIDS(InformationDirectedSampling):
    pass


class FiniteModelIDS(Policy):
    """Exact IDS for a finite prior and finite, identifiable reward outcomes.

    likelihoods[model, arm, outcome] defines both belief updates and predictive
    information. Equal-optimum models split their mass between tied arms.
    """

    def __init__(self, n_arms, likelihoods, outcomes, *, prior=None, randomized=True):
        super().__init__(n_arms)
        q, values = np.asarray(likelihoods, float), np.asarray(outcomes, float)
        if (
            q.ndim != 3
            or q.shape[0] == 0
            or q.shape[1] != n_arms
            or values.shape != (q.shape[2],)
        ):
            raise ValueError("likelihoods must have shape (models, n_arms, outcomes)")
        if (
            not np.all(np.isfinite(q))
            or np.any(q < 0)
            or not np.allclose(q.sum(axis=2), 1)
        ):
            raise ValueError("each outcome law must be a probability vector")
        if not np.all(np.isfinite(values)) or len(np.unique(values)) != len(values):
            raise ValueError("outcome reward values must be finite and distinct")
        p = np.ones(q.shape[0]) if prior is None else np.asarray(prior, float)
        if (
            p.shape != (q.shape[0],)
            or not np.all(np.isfinite(p))
            or np.any(p < 0)
            or p.sum() <= 0
        ):
            raise ValueError("prior must be a nonnegative vector with positive mass")
        self.likelihoods, self.outcomes = q.copy(), values.copy()
        self.initial_prior, self.posterior = p / p.sum(), p / p.sum()
        means = q @ values
        self.optimal_membership = (means == means.max(axis=1, keepdims=True)).astype(
            float
        )
        self.optimal_membership /= self.optimal_membership.sum(axis=1, keepdims=True)
        self.model_means = means
        self.randomized = bool(randomized)
        self.last_allocation = np.full(n_arms, 1 / n_arms)

    def information(self):
        pstar = self.posterior @ self.optimal_membership
        predictive = np.einsum("m,mky->ky", self.posterior, self.likelihoods)
        joint = np.einsum(
            "m,ma,mky->kay", self.posterior, self.optimal_membership, self.likelihoods
        )
        # Separate logs avoid underflow in p*(a) * p(y) for small prior masses.
        gain = (
            xlogy(joint, joint)
            - xlogy(joint, pstar[None, :, None])
            - xlogy(joint, predictive[:, None, :])
        ).sum(axis=(1, 2))
        delta = (
            self.posterior @ self.model_means.max(axis=1) - predictive @ self.outcomes
        )
        return np.maximum(delta, 0), np.maximum(gain, 0)

    def select(self, rng):
        self.last_allocation = information_ratio_allocation(
            *self.information(), randomized=self.randomized
        )
        return int(rng.choice(self.n_arms, p=self.last_allocation))

    def update(self, arm, reward):
        arm = arm_index(arm, self.n_arms)
        indices = np.flatnonzero(self.outcomes == reward)
        if not indices.size:
            raise ValueError("reward is outside the finite observation model")
        updated = self.posterior * self.likelihoods[:, arm, indices[0]]
        if updated.sum() <= 0:
            raise ValueError("observation has zero posterior predictive probability")
        super().update(arm, reward)
        self.posterior = updated / updated.sum()

    def reset(self):
        super().reset()
        self.posterior = self.initial_prior.copy()
        self.last_allocation.fill(1 / self.n_arms)
