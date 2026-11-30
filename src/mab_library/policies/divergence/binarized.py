"""IMED after stochastic binarization, with original rewards kept for logs."""

from ...components.constraints import BoundedSupport
from ...components.divergences import BernoulliKL
from ..sampling.thompson.thompson import BinarizedThompsonSampling
from .imed import IMED


class BinarizedIMED(BinarizedThompsonSampling):
    def __init__(self, n_arms, *, support=BoundedSupport()):
        super().__init__(n_arms, support=support)
        self._inner = IMED(n_arms, divergence=BernoulliKL())
