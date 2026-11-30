"""Policies choose actions and learn from observations."""

from mab_library.policies.base import Policy
from mab_library.policies.mab.optimism import (
    UCB,
    KLUCB,
    EmpiricalKLUCB,
    CachedEmpiricalKLUCB,
    MOSS,
    RobustUCB,
    UCBTuned,
    BayesUCB,
)
from mab_library.policies.mab.divergence import (
    IMED,
    MED,
    EmpiricalIMED,
    EmpiricalMED,
    HMED,
)
from mab_library.policies.mab.exploration import RandomPolicy, ExploreThenCommit
from mab_library.policies.mab.policy_gradient import SGB, ScheduledSGB, SAMBA
from mab_library.policies.mab.sampling.dirichlet import (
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
from mab_library.policies.mab.sampling.resampling import (
    BootstrapThompsonSampling,
    PHE,
    ReBoot,
    ReBootG,
)
from mab_library.policies.mab.sampling.thompson import (
    ThompsonSampling,
    BernoulliThompsonSampling,
    GaussianThompsonSampling,
    ExponentialThompsonSampling,
    PoissonThompsonSampling,
    FiniteThompsonSampling,
    BinarizedThompsonSampling,
    RademacherThompsonSampling,
)
from mab_library.policies.mab.subsampling import (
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
from mab_library.policies.risk import *
from mab_library.policies.risk import __all__ as _risk_exports
from mab_library.policies.extreme import *
from mab_library.policies.extreme import __all__ as _extreme_exports
from mab_library.policies.nonstationary import *
from mab_library.policies.nonstationary import __all__ as _nonstationary_exports
from mab_library.policies.bayesian import *
from mab_library.policies.bayesian import __all__ as _bayesian_exports
from mab_library.policies.linear import *
from mab_library.policies.linear import __all__ as _linear_exports
from mab_library.policies.revenue import *
from mab_library.policies.revenue import __all__ as _revenue_exports
from mab_library.policies.mab.divergence.binarized import BinarizedIMED
from mab_library.policies.mab.subsampling.upper_bonus import UpperBonusRBSDA
from mab_library.policies.mab.exploration.index import IndexPolicy

__all__ += (
    _risk_exports
    + _extreme_exports
    + _nonstationary_exports
    + _bayesian_exports
    + _linear_exports
    + _revenue_exports
    + ["BinarizedIMED", "UpperBonusRBSDA", "IndexPolicy"]
)
from mab_library.policies.mab.sampling.thompson.thompson import BinarizedPolicy

__all__ += ["BinarizedPolicy"]
