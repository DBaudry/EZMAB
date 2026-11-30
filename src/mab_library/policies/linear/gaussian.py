"""Compatibility imports; policies are organized by setting and family."""

from mab_library.policies.linear._base import _LinearPolicy
from mab_library.policies.linear.sampling.thompson import LinearThompsonSampling
from mab_library.policies.linear.optimism.gaussian import (
    LinearUCB,
    LinearBayesUCB,
    LinearGPUCB,
)
from mab_library.policies.linear.information.ids import LinearVIDS
