"""EZ MAB: reward models, bandit policies, and reproducible simulation."""

from .distributions import *
from .distributions import __all__ as _distribution_exports
from .environments import StationaryBandit
from .evaluation import cumulative_pseudo_regret
from .policies import *
from .policies import __all__ as _policy_exports
from .simulation import RepeatedResult, SimulationResult, load_result, run, run_repeated

__all__ = (
    _distribution_exports
    + _policy_exports
    + [
        "StationaryBandit",
        "SimulationResult",
        "run",
        "RepeatedResult",
        "run_repeated",
        "load_result",
        "cumulative_pseudo_regret",
    ]
)

from .environments import (
    CVaRBandit,
    ExtremeBandit,
    PiecewiseStationaryBandit,
    LinearGaussianBandit,
    FiniteModelBandit,
    RevenueBandit,
)
from .simulation import (
    ObjectiveResult,
    ObjectiveRepeatedResult,
    run_cvar,
    run_extreme,
    run_nonstationary,
    run_revenue,
    run_objective_repeated,
)
from .evaluation.risk import lower_cvar, distribution_cvar

__all__ += [
    "CVaRBandit",
    "ExtremeBandit",
    "PiecewiseStationaryBandit",
    "LinearGaussianBandit",
    "FiniteModelBandit",
    "RevenueBandit",
    "ObjectiveResult",
    "ObjectiveRepeatedResult",
    "run_cvar",
    "run_extreme",
    "run_nonstationary",
    "run_revenue",
    "run_objective_repeated",
    "lower_cvar",
    "distribution_cvar",
]
