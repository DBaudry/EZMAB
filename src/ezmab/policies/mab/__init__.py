"""Stationary mean-reward bandit policies, organized by action rule."""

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
from ezmab.policies.mab.divergence.imed import (
    IMED,
    MED,
    EmpiricalIMED,
    EmpiricalMED,
    HMED,
)
from ezmab.policies.mab.exploration.simple import RandomPolicy, ExploreThenCommit
from ezmab.policies.mab.policy_gradient.sgb import SGB, ScheduledSGB, SAMBA
from ezmab.policies.mab.sampling.dirichlet.npts import (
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
from ezmab.policies.mab.sampling.resampling.bootstrap import (
    BootstrapThompsonSampling,
    PHE,
    ReBoot,
    ReBootG,
)
from ezmab.policies.mab.sampling.thompson.thompson import (
    ThompsonSampling,
    BernoulliThompsonSampling,
    GaussianThompsonSampling,
    ExponentialThompsonSampling,
    PoissonThompsonSampling,
    FiniteThompsonSampling,
    BinarizedThompsonSampling,
    RademacherThompsonSampling,
)
from ezmab.policies.mab.subsampling.sda import RBSDA, LBSDA
from ezmab.policies.mab.subsampling.dueling import (
    BESA,
    SSMC,
    SSMCStar,
    WRSDA,
    IBSDA,
    LDSSDA,
)
from ezmab.policies.mab.subsampling.limited_memory import LimitedMemorySDA
from ezmab.policies.mab.divergence.binarized import BinarizedIMED
from ezmab.policies.mab.subsampling.upper_bonus import UpperBonusRBSDA
from ezmab.policies.mab.exploration.index import IndexPolicy
from ezmab.policies.mab.sampling.thompson.thompson import BinarizedPolicy
from .subsampling import sqrt_log_exploration

__all__ = [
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
    "BinarizedIMED",
    "UpperBonusRBSDA",
    "IndexPolicy",
    "BinarizedPolicy",
    "sqrt_log_exploration",
]

from ezmab.policies.mab.divergence.fast import FIMED, FMED, OIMED, OMED, DiscretizedIMED

__all__ += ["FIMED", "FMED", "OIMED", "OMED", "DiscretizedIMED"]
