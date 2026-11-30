"""Compatibility imports; policies are organized by setting and family."""

from ezmab.policies.bayesian.optimism.gp import gp_budget, GPUCB
from ezmab.policies.bayesian.knowledge_gradient.knowledge import (
    GaussianKnowledgeGradient,
    BernoulliKnowledgeGradient,
)
