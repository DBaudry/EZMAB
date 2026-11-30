"""Policies choose actions and learn from observations."""

from .base import Policy
from .confidence import (
    UCB,
    KLUCB,
    EmpiricalKLUCB,
    CachedEmpiricalKLUCB,
    MOSS,
    RobustUCB,
    UCBTuned,
    BayesUCB,
)
from .divergence import IMED, MED, EmpiricalIMED, EmpiricalMED, HMED
from .exploration import RandomPolicy, ExploreThenCommit
from .policy_gradient import SGB, ScheduledSGB, SAMBA
from .sampling.dirichlet import (
    NPTS,
    NPTSStar,
    DirichletDueling,
    BDS,
    QDS,
    RDS,
    GeneralizedNPTS,
    HNPTS,
    ConstrainedDS,
)
from .sampling.resampling import BootstrapThompsonSampling, PHE, ReBoot, ReBootG
from .sampling.thompson import (
    ThompsonSampling,
    BernoulliThompsonSampling,
    GaussianThompsonSampling,
    ExponentialThompsonSampling,
    PoissonThompsonSampling,
    FiniteThompsonSampling,
    BinarizedThompsonSampling,
    RademacherThompsonSampling,
)
from .subsampling import (
    RBSDA,
    LBSDA,
    BESA,
    SSMC,
    SSMCStar,
    WRSDA,
    IBSDA,
    LDSSDA,
    sqrt_log_exploration,
)

__all__ = [
    "Policy",
    "UCB",
    "KLUCB",
    "EmpiricalKLUCB",
    "CachedEmpiricalKLUCB",
    "MOSS",
    "RobustUCB",
    "UCBTuned",
    "BayesUCB",
    "IMED",
    "MED",
    "EmpiricalIMED",
    "EmpiricalMED",
    "HMED",
    "RandomPolicy",
    "ExploreThenCommit",
    "SGB",
    "ScheduledSGB",
    "SAMBA",
    "NPTS",
    "NPTSStar",
    "DirichletDueling",
    "BDS",
    "QDS",
    "RDS",
    "GeneralizedNPTS",
    "HNPTS",
    "ConstrainedDS",
    "BootstrapThompsonSampling",
    "PHE",
    "ReBoot",
    "ReBootG",
    "ThompsonSampling",
    "BernoulliThompsonSampling",
    "GaussianThompsonSampling",
    "ExponentialThompsonSampling",
    "PoissonThompsonSampling",
    "FiniteThompsonSampling",
    "BinarizedThompsonSampling",
    "RademacherThompsonSampling",
    "RBSDA",
    "LBSDA",
    "BESA",
    "SSMC",
    "SSMCStar",
    "WRSDA",
    "IBSDA",
    "LDSSDA",
    "sqrt_log_exploration",
]

# Different objectives and model structures have their own implementation areas.
from .risk import *
from .risk import __all__ as _risk_exports
from .extreme import *
from .extreme import __all__ as _extreme_exports
from .nonstationary import *
from .nonstationary import __all__ as _nonstationary_exports
from .bayesian import *
from .bayesian import __all__ as _bayesian_exports
from .linear import *
from .linear import __all__ as _linear_exports
from .revenue import *
from .revenue import __all__ as _revenue_exports
from .divergence.binarized import BinarizedIMED
from .subsampling.upper_bonus import UpperBonusRBSDA
from .exploration.index import IndexPolicy

__all__ += (
    _risk_exports
    + _extreme_exports
    + _nonstationary_exports
    + _bayesian_exports
    + _linear_exports
    + _revenue_exports
    + ["BinarizedIMED", "UpperBonusRBSDA", "IndexPolicy"]
)
from .sampling.thompson.thompson import BinarizedPolicy

__all__ += ["BinarizedPolicy"]
