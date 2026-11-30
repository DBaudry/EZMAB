"""Policies that maximize a confidence index."""

from .ucb import UCB, KLUCB, EmpiricalKLUCB, CachedEmpiricalKLUCB, MOSS, RobustUCB, UCBTuned
from .bayes import BayesUCB

__all__ = ["UCB", "KLUCB", "EmpiricalKLUCB", "CachedEmpiricalKLUCB", "MOSS", "RobustUCB", "UCBTuned", "BayesUCB"]
