"""Thompson policies with interchangeable posterior models."""

from mab_library.policies.mab.sampling.thompson.thompson import (
    ThompsonSampling,
    BernoulliThompsonSampling,
    GaussianThompsonSampling,
    ExponentialThompsonSampling,
    PoissonThompsonSampling,
    FiniteThompsonSampling,
    BinarizedThompsonSampling,
    RademacherThompsonSampling,
)

__all__ = [
    "ThompsonSampling",
    "BernoulliThompsonSampling",
    "GaussianThompsonSampling",
    "ExponentialThompsonSampling",
    "PoissonThompsonSampling",
    "FiniteThompsonSampling",
    "BinarizedThompsonSampling",
    "RademacherThompsonSampling",
]
from mab_library.policies.mab.sampling.thompson.thompson import BinarizedPolicy

__all__ += ["BinarizedPolicy"]
