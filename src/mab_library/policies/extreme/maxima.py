"""Compatibility imports; policies are organized by setting and family."""

from mab_library.policies.extreme.exploration.etc import UniformExploration
from mab_library.policies.extreme._statistics import block_max_quantile
from mab_library.policies.extreme.exploration.etc import (
    ExtremeExploreThenCommit,
    SimpleExtremeETC,
    QoMaxETC,
    MoMaxETC,
)
from mab_library.policies.extreme.order_statistics.max_median import MaxMedian
from mab_library.policies.extreme.optimism.threshold import ThresholdAscent
from mab_library.policies.extreme.optimism.pareto import (
    pareto_ucb_scores,
    ExtremeHunter,
    ExtremeETC,
)
from mab_library.policies.extreme.subsampling.sda import SMAX, QoMaxSDA, MoMaxSDA
