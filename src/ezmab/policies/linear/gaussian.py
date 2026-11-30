"""Compatibility imports; policies are organized by setting and family."""

from ezmab.policies.linear._base import _LinearPolicy
from ezmab.policies.linear.sampling.thompson import LinearThompsonSampling
from ezmab.policies.linear.optimism.gaussian import (
    LinearUCB,
    LinearBayesUCB,
    LinearGPUCB,
)
from ezmab.policies.linear.information.ids import LinearVIDS
