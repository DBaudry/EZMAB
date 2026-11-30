"""Policies that maximize a confidence index."""

from ezmab.policies.mab.optimism.ucb import (
    UCB,
    KLUCB,
    EmpiricalKLUCB,
    CachedEmpiricalKLUCB,
    MOSS,
    RobustUCB,
    UCBTuned,
)
from ezmab.policies.mab.optimism.bayes import BayesUCB

__all__ = [
    "UCB",
    "KLUCB",
    "EmpiricalKLUCB",
    "CachedEmpiricalKLUCB",
    "MOSS",
    "RobustUCB",
    "UCBTuned",
    "BayesUCB",
]
