"""Policies organized by setting and action rule."""

from ezmab.policies.bayesian.knowledge_gradient.knowledge import (
    GaussianKnowledgeGradient,
    BernoulliKnowledgeGradient,
)

__all__ = ["GaussianKnowledgeGradient", "BernoulliKnowledgeGradient"]
