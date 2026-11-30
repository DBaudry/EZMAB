"""Thompson policies with interchangeable posterior models."""

from .thompson import (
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
from .thompson import BinarizedPolicy

__all__ += ["BinarizedPolicy"]
