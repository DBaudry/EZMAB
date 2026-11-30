"""IMED after stochastic binarization, with original rewards kept for logs."""

from ezmab.components.constraints import BoundedSupport
from ezmab.components.divergences import BernoulliKL
from ezmab.policies.mab.sampling.thompson.thompson import (
    BinarizedThompsonSampling,
)
from ezmab.policies.mab.divergence.imed import IMED


class BinarizedIMED(BinarizedThompsonSampling):
    def __init__(self, n_arms, *, support=BoundedSupport()):
        super().__init__(n_arms, support=support)
        self._inner = IMED(n_arms, divergence=BernoulliKL())
