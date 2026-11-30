"""IMED after stochastic binarization, with original rewards kept for logs."""

from mab_library.components.constraints import BoundedSupport
from mab_library.components.divergences import BernoulliKL
from mab_library.policies.mab.sampling.thompson.thompson import (
    BinarizedThompsonSampling,
)
from mab_library.policies.mab.divergence.imed import IMED


class BinarizedIMED(BinarizedThompsonSampling):
    def __init__(self, n_arms, *, support=BoundedSupport()):
        super().__init__(n_arms, support=support)
        self._inner = IMED(n_arms, divergence=BernoulliKL())
