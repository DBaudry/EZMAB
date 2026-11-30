"""Compatibility imports; policies are organized by setting and family."""

from ezmab.policies.extreme.exploration.etc import UniformExploration
from ezmab.policies.extreme._statistics import block_max_quantile
from ezmab.policies.extreme.exploration.etc import (
    ExtremeExploreThenCommit,
    SimpleExtremeETC,
    QoMaxETC,
    MoMaxETC,
)
from ezmab.policies.extreme.order_statistics.max_median import MaxMedian
from ezmab.policies.extreme.optimism.threshold import ThresholdAscent
from ezmab.policies.extreme.optimism.pareto import (
    pareto_ucb_scores,
    ExtremeHunter,
    ExtremeETC,
)
from ezmab.policies.extreme.subsampling.sda import SMAX, QoMaxSDA, MoMaxSDA
