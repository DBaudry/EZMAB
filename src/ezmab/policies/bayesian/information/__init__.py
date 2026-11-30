"""Policies organized by setting and action rule."""

from ezmab.policies.bayesian.information.ids import (
    InformationDirectedSampling,
    BernoulliIDS,
    GaussianVIDS,
    FiniteModelIDS,
)

__all__ = [
    "InformationDirectedSampling",
    "BernoulliIDS",
    "GaussianVIDS",
    "FiniteModelIDS",
]
