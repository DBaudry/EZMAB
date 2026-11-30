"""Gaussian linear regression posterior, updated from observed features only."""

import numpy as np
from .._validation import finite_float, integer


class LinearGaussianPosterior:
    def __init__(
        self,
        dimension,
        *,
        prior_mean=0.0,
        prior_precision=1.0,
        observation_variance=1.0,
    ):
        self.dimension = integer(dimension, "dimension", minimum=1)
        self.prior_precision = finite_float(prior_precision, "prior_precision")
        self.observation_variance = finite_float(
            observation_variance, "observation_variance"
        )
        self.prior_mean = np.broadcast_to(
            np.asarray(prior_mean, float), (self.dimension,)
        ).copy()
        if (
            self.prior_precision <= 0
            or self.observation_variance <= 0
            or not np.all(np.isfinite(self.prior_mean))
        ):
            raise ValueError(
                "linear posterior requires finite means and positive precision/variance"
            )
        self.reset()

    def reset(self):
        self.precision = self.prior_precision * np.eye(self.dimension)
        self.information = self.prior_precision * self.prior_mean.copy()

    @property
    def covariance(self):
        return np.linalg.inv(self.precision)

    @property
    def mean(self):
        return np.linalg.solve(self.precision, self.information)

    def update(self, features, reward):
        x = np.asarray(features, float)
        if x.shape != (self.dimension,) or not np.all(np.isfinite(x)):
            raise ValueError("features must be a finite dimension-vector")
        reward = finite_float(reward, "reward")
        self.precision += np.outer(x, x) / self.observation_variance
        self.information += x * reward / self.observation_variance

    def sample(self, rng, size=None):
        return rng.multivariate_normal(self.mean, self.covariance, size=size)
