"""Shared-parameter linear policies with finite, known action features."""

import numpy as np
from mab_library.components.linear import LinearGaussianPosterior
from mab_library.policies.base import Policy


class _LinearPolicy(Policy):
    def __init__(
        self,
        n_arms,
        features,
        *,
        prior_mean=0.0,
        prior_precision=1.0,
        observation_variance=1.0,
    ):
        super().__init__(n_arms)
        x = np.asarray(features, float)
        if x.ndim != 2 or x.shape[0] != n_arms or not np.all(np.isfinite(x)):
            raise ValueError("features must be a finite n_arms by dimension array")
        self.features = x.copy()
        self.posterior = LinearGaussianPosterior(
            x.shape[1],
            prior_mean=prior_mean,
            prior_precision=prior_precision,
            observation_variance=observation_variance,
        )

    def update(self, arm, reward):
        super().update(arm, reward)
        self.posterior.update(self.features[arm], reward)

    def reset(self):
        super().reset()
        self.posterior.reset()

    def predictions(self):
        mean = self.features @ self.posterior.mean
        variance = np.einsum(
            "ij,jk,ik->i", self.features, self.posterior.covariance, self.features
        )
        return mean, np.sqrt(np.maximum(variance, 0))
