"""Shared-parameter linear policies with finite, known action features."""

import numpy as np
from mab_library._validation import finite_float, integer
from mab_library.components.information import (
    information_ratio_allocation,
    sample_optimal_moments,
    information_scores,
)
from mab_library.policies.linear._base import _LinearPolicy


class LinearVIDS(_LinearPolicy):
    def __init__(
        self,
        n_arms,
        features,
        *,
        samples=1000,
        randomized=False,
        commit_threshold=None,
        **kwargs,
    ):
        super().__init__(n_arms, features, **kwargs)
        self.samples = integer(samples, "samples", minimum=2)
        self.randomized, self.commit_threshold = bool(randomized), commit_threshold
        if (
            commit_threshold is not None
            and not 0.5 < finite_float(commit_threshold, "commit_threshold") <= 1
        ):
            raise ValueError("commit_threshold must lie in (.5,1]")
        self.committed_arm = None
        self.last_allocation = np.full(n_arms, 1 / n_arms)

    def select(self, rng):
        if self.committed_arm is not None:
            return self.committed_arm
        draws = self.features @ self.posterior.sample(rng, self.samples).T
        p, conditional, mean = sample_optimal_moments(draws)
        self.last_allocation = information_ratio_allocation(
            *information_scores(p, conditional, mean), randomized=self.randomized
        )
        if self.commit_threshold is not None and p.max() >= self.commit_threshold:
            self.committed_arm = int(np.argmax(p))
            self.last_allocation = np.eye(self.n_arms)[self.committed_arm]
        return int(rng.choice(self.n_arms, p=self.last_allocation))

    def reset(self):
        super().reset()
        self.committed_arm = None
        self.last_allocation.fill(1 / self.n_arms)
