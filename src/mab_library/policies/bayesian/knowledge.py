"""Compatibility imports; policies are organized by setting and family."""

from mab_library.policies.bayesian.optimism.gp import gp_budget, GPUCB
from mab_library.policies.bayesian.knowledge_gradient.knowledge import (
    GaussianKnowledgeGradient,
    BernoulliKnowledgeGradient,
)
