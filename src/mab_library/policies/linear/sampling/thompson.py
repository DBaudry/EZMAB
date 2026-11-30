"""Shared-parameter linear policies with finite, known action features."""

from mab_library.policies.base import _random_argmax
from mab_library.policies.linear._base import _LinearPolicy


class LinearThompsonSampling(_LinearPolicy):
    def select(self, rng):
        return _random_argmax(self.features @ self.posterior.sample(rng), rng)
