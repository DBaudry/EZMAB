"""Policies choose actions and learn from observations."""

from ezmab.policies.base import Policy
from ezmab.policies.mab.optimism import (
    UCB,
    KLUCB,
    EmpiricalKLUCB,
    CachedEmpiricalKLUCB,
    MOSS,
    RobustUCB,
    UCBTuned,
    BayesUCB,
)
from ezmab.policies.mab.divergence import (
    IMED,
    MED,
    EmpiricalIMED,
    EmpiricalMED,
    HMED,
)
from ezmab.policies.mab.exploration import RandomPolicy, ExploreThenCommit
from ezmab.policies.mab.policy_gradient import SGB, ScheduledSGB, SAMBA
from ezmab.policies.mab.sampling.dirichlet import (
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
from ezmab.policies.mab.sampling.resampling import (
    BootstrapThompsonSampling,
    PHE,
    ReBoot,
    ReBootG,
)
from ezmab.policies.mab.sampling.thompson import (
    ThompsonSampling,
    BernoulliThompsonSampling,
    GaussianThompsonSampling,
    ExponentialThompsonSampling,
    PoissonThompsonSampling,
    FiniteThompsonSampling,
    BinarizedThompsonSampling,
    RademacherThompsonSampling,
)
from ezmab.policies.mab.subsampling import (
    RBSDA,
    LBSDA,
    BESA,
    SSMC,
    SSMCStar,
    WRSDA,
    IBSDA,
    LDSSDA,
    LimitedMemorySDA,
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
    "LimitedMemorySDA",
    "sqrt_log_exploration",
]

# Different objectives and model structures have their own implementation areas.
from ezmab.policies.risk import *
from ezmab.policies.risk import __all__ as _risk_exports
from ezmab.policies.extreme import *
from ezmab.policies.extreme import __all__ as _extreme_exports
from ezmab.policies.nonstationary import *
from ezmab.policies.nonstationary import __all__ as _nonstationary_exports
from ezmab.policies.bayesian import *
from ezmab.policies.bayesian import __all__ as _bayesian_exports
from ezmab.policies.linear import *
from ezmab.policies.linear import __all__ as _linear_exports
from ezmab.policies.revenue import *
from ezmab.policies.revenue import __all__ as _revenue_exports
from ezmab.policies.mab.divergence.binarized import BinarizedIMED
from ezmab.policies.mab.subsampling.upper_bonus import UpperBonusRBSDA
from ezmab.policies.mab.exploration.index import IndexPolicy

__all__ += (
    _risk_exports
    + _extreme_exports
    + _nonstationary_exports
    + _bayesian_exports
    + _linear_exports
    + _revenue_exports
    + ["BinarizedIMED", "UpperBonusRBSDA", "IndexPolicy"]
)
from ezmab.policies.mab.sampling.thompson.thompson import BinarizedPolicy

__all__ += ["BinarizedPolicy"]

from ezmab.policies.mab.divergence.fast import FIMED, FMED, OIMED, OMED, DiscretizedIMED

__all__ += ["FIMED", "FMED", "OIMED", "OMED", "DiscretizedIMED"]
