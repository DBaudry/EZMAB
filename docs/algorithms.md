# Policies and assumptions

This guide covers stationary `mab` policies and their statistical assumptions.
The [policy catalog](policies/README.md) provides per-policy papers and a README
for each setting. Within a setting, policies are grouped by how they select an arm.
Reward generation is independent of a policy's assumed model. All public classes can be imported from
`mab_library`, or from the family packages below.

| Family | Policies | Components |
| --- | --- | --- |
| `mab.optimism` | `UCB`, `KLUCB`, `EmpiricalKLUCB`, `CachedEmpiricalKLUCB`, `MOSS`, `RobustUCB`, `UCBTuned`, `BayesUCB` | Confidence bound, exploration schedule; posterior quantile for Bayes-UCB |
| `mab.sampling.thompson` | `ThompsonSampling`, Bernoulli/Gaussian/Exponential/Poisson/finite-support presets, binarized and Rademacher TS | Posterior model; `star=True` selects TS* |
| `mab.sampling.dirichlet` | `NPTS`, `NPTSStar`, `BDS`, `QDS`, `RDS`, `GeneralizedNPTS`, `DirichletDueling`, `HNPTS`, `ConstrainedDS` | Anchor, empirical representation, support or moment constraint |
| `mab.sampling.resampling` | `BootstrapThompsonSampling`, `PHE`, `ReBoot`, `ReBootG` | Artificial-history law, residual weights, perturbation scale |
| `mab.divergence` | `IMED`, `MED`, `EmpiricalIMED`, `EmpiricalMED`, `HMED` | Mean divergence or empirical K-inf oracle |
| `mab.subsampling` | `RBSDA`, `LBSDA`, `WRSDA`, `IBSDA`, `LDSSDA`, `SSMC`, `SSMCStar`, `BESA`, `LimitedMemorySDA`, `UpperBonusRBSDA` | Subsample/block rule, forced exploration |
| `mab.policy_gradient` | `SGB`, `ScheduledSGB`, `SAMBA` | Learning rate, explicit reward transform |
| `mab.exploration` | `RandomPolicy`, `ExploreThenCommit` | Exploration duration |

## Defaults and model selection

`UCB`, `KLUCB`, `IMED`, `MED`, `ThompsonSampling`, `GaussianThompsonSampling`
and `BayesUCB` default to a Gaussian model with known **observation variance 1**.
Gaussian TS uses the **improper flat prior**, represented by
`prior_precision=0`. After n observations its posterior is
`Normal(empirical_mean, variance=observation_variance/n)`. Each arm is observed
once before this posterior is sampled. Unobserved posterior means are NaN and
variances are infinity; these values are never sampled. A proper normal prior
requires an explicit positive `prior_precision`.

**Bounded NPTS defaults to support [0,1] and anchor 1.** This assumption also
appears in the default bounded K-inf oracles, empirical IMED/MED/KL-UCB,
binarized TS, UCB-Tuned and Bernoulli PHE perturbations. Gaussian defaults do not
override these bounded assumptions. NPTS rejects observations outside its
configured support. For another interval, pass both `BoundedSupport(lower,
upper)` and an anchor at least `upper`. Pseudo-observations never increment
observed counts or reward sums.

The environment is never used to infer these assumptions. For example:

```python
from mab_library import KLUCB, IMED, ThompsonSampling, NPTS, RDS, SGB
from mab_library.components import (
    BernoulliKL, GaussianKL, GaussianPosterior, BoundedSupport,
    PowerDecay, AffineReward,
)

bounded_ucb = KLUCB(3, divergence=BernoulliKL())
gaussian_imed = IMED(3, divergence=GaussianKL(variance=4))
flat_ts = ThompsonSampling(3, posterior=GaussianPosterior(observation_variance=4))
bounded_npts = NPTS(3)  # anchor=1, support=[0,1]
other_bounded_npts = NPTS(3, anchor=5, support=BoundedSupport(-2, 5))
unbounded_ds = RDS(3)  # adaptive anchor, no bounded-support claim
gradient = SGB(3, eta=PowerDecay(.1, .5),
               reward_transform=AffineReward(scale=.5, offset=.5))
```

`Gaussian(mean, std)` takes a **standard deviation**, while confidence,
divergence and posterior components take a **variance**.

## Optimism and divergence policies

`UCB` maximizes `mean + exploration * (confidence(mean,n,budget)-mean)`.
The default is `mean + exploration * sqrt(2*log(total_pulls)/n)`; existing UCB
usage and its `exploration` argument remain valid. Custom confidence functions
accept `(mean, count, budget)`. Exploration schedules accept a pull count and
return a nonnegative budget. `LogExploration(loglog=c)` implements
`log(t) + c*log(max(1,log(t)))`, using t >= 2.

`KLUCB` uses the largest target mean satisfying `KL(mean,target) <= budget/n`.
Available mean divergences are `GaussianKL`, `BernoulliKL`, `ExponentialKL`
and `PoissonKL`. Exponential KL is parameterized by **means**:
`log(target/mean) + mean/target - 1`.

Confidence and divergence arguments can also be lists with one component per
arm, e.g. `MED(2,divergence=[GaussianKL(1),GaussianKL(4)])` for known unequal
variances. Gaussian TS accepts scalar or per-arm observation variances directly.

`EmpiricalKLUCB` instead inverts an empirical oracle on the observations.
`CachedEmpiricalKLUCB(n_arms,horizon=...)` uses a fixed horizon budget and
recomputes only arms whose observations have changed, exactly matching full
recomputation with that fixed budget. It replaces the broken historical proxy.

`MOSS(horizon=T)` uses `max(0,log(T/(K*n)))` in its confidence bound. Without a
horizon, it uses the current pull count for an anytime variant. Its default
Gaussian confidence has radius `sqrt(2*budget/n)`; use `exploration=sqrt(2)` to
recover the historical radius `sqrt(4*budget/n)` with rho=1. `RobustUCB` is the
historical light-tail index `mean+sqrt(f(t)*log(t)/n)`, default f=log.
`UCBTuned` implements the bounded UCB1-Tuned empirical variance index.
`BayesUCB` maximizes a posterior quantile, default probability `1-1/(t+1)`;
the posterior component must provide `quantile(stats, probability)`.

`IMED` minimizes `n*divergence + log(n)`. `MED` draws an arm with probabilities
proportional to `exp(-n*divergence)`, evaluated with stable log weights.
`count_correction=True` applies the historical MED_exp factor `1/(1+1/n)`.
Both accept `initial_pulls`, default 1 per arm.

Mean divergences accept `(observed_mean, best_empirical_mean)`. Empirical
oracles accept `(observations, best_empirical_mean)` and return a divergence
**per observation**. Policies multiply by n exactly once.

`BoundedKinf` solves the one-dimensional bounded reverse-KL dual with support
[0,1] by default. It neither appends a fake observation to histories nor changes
their normalization. `MomentKinf(PowerMoment(bound=B,power=p))` enforces an
uncentered power-moment bound on the whole real line using a convex dual.
It requires `pip install 'mab-library[optimization]'` (CVXPY and a compatible
solver, default CLARABEL). Solver failures are surfaced.

`PowerMoment(centered=True)` uses the historical h-MED **target-centered
comparison**: shift observations by the target, then constrain the absolute
moment about zero. This is a distinct oracle from optimization over every law
whose moment about its own unknown mean is bounded. `HMED` uses this comparison
by default. Empirical violations of the configured moment model return zero
divergence to encourage exploration, as in the source algorithm. Expensive
moment optimization is kept out of the standard comparison configuration.

## Thompson sampling

The [sampling entries](policies/mab/README.md#thompsonsampling) distinguish
Thompson's original rule, Agrawal–Goyal's Bernoulli and Gaussian analyses, and
Korda–Kaufmann–Munos's Jeffreys-prior exponential-family result. Prior choices
matter: the default proper Poisson Gamma(1,1) prior is not Jeffreys. Honda–Takemura's
unknown-variance Gaussian analysis is listed as related work: no unknown-variance
Gaussian posterior is currently implemented.

`ThompsonSampling` draws one parameter mean per arm and selects the maximum.
Posterior components are stateless functions of the policy's observed state.
They validate observations and declare whether they need full histories.

| Model | Posterior | Default prior |
| --- | --- | --- |
| Gaussian, known variance | Normal | Improper flat mean prior |
| Bernoulli | Beta | Beta(1,1) |
| Exponential, positive observations | Inverse-Gamma mean / Gamma rate | Improper 1/rate prior; shape=rate=0 |
| Poisson | Gamma rate | Gamma(shape=1,rate=1) |
| Known finite support | Dirichlet masses | Unit concentration per support point |

`star=True` uses TS*: keep the empirical best arm as a candidate, add arms with
posterior draws at least its empirical mean, then choose uniformly. All TS
presets initialize with one observed pull per arm.

`BinarizedThompsonSampling` transforms the specified support to [0,1], generates
a Bernoulli observation with that success probability, and learns a Beta
posterior. A uniform coin is prepared during `select`, then consumed during
`update`; there is no hidden RNG. `RademacherThompsonSampling` validates {-1,1}
observations and uses their exact binary transform. Original rewards remain in
the policy's public statistics and simulation logs.

## Dirichlet sampling

`NPTS` draws a Bayesian-bootstrap mean of each arm's observations plus its
anchor. The anchor has unit concentration by default; `prior_weight` changes
it explicitly. NPTS starts directly from the anchor-only laws, without forced
observations. `NPTSStar` uses the candidate rule after every arm has been
observed, and the ordinary NPTS rule beforehand. Reference means use actual
observations, correcting the historical pseudo-count shrinkage.

A Dirichlet law whose support values are all identical returns that value
exactly, after drawing its weights. This preserves random-stream consumption
and prevents tiny normalization/reduction errors from creating artificial
winners between mathematically tied constant posteriors.

`DirichletDueling` chooses the most-pulled arm as leader, then evaluates all
lower-count challengers from one round snapshot. An empirically better
challenger wins directly; otherwise its Dirichlet draw must exceed the leader
mean. Winners are shuffled and each pulled once; otherwise pull the leader.

| Preset | Anchor / representation |
| --- | --- |
| `BDS(rho=1,gamma=0)` | max(max observed + gamma, leader mean + rho * mean positive gap) |
| `RDS(rho=log1p)` | leader mean + rho(n) * mean positive gap |
| `QDS(rho=1,q_left=.05,q_right=.95)` | Same gap anchor; compress empirical tails to their means with concentrations equal to tail counts |
| `GeneralizedNPTS` | `fixed`, `gap`, `pos_gap`, `ratio_gap`, `ratio_gap_ssize`, or `constant` anchor rule |

`RawEmpirical`, `FiniteEmpirical` and `QuantileEmpirical` supply values and
concentrations. Compression preserves total count and empirical mean. Raw and
finite representations describe the same bootstrap law; quantile compression
is an explicit approximation. It does not by itself limit stored history.

`HNPTS` implements the centered h-NPTS exponential-weight feasibility test,
with an explicit nonnegative convex increasing h, bound and slack gamma. Its
default h is squared absolute value, bound 1, gamma 0.
`ConstrainedDS` implements the uncentered DS rule: anchor h_inverse(B), sample
Dirichlet laws, and test both mean improvement and the moment constraint.
It starts with 10 observations per arm by default. These are distinct policies.

## Bootstrap and subsampling

`BootstrapThompsonSampling(prior_size=0)` resamples observed histories with
replacement (vanilla bootstrap). Set `prior` to a reward law and `prior_size`
to add freshly sampled artificial observations before each resampling draw.
`PHE` adds floor(a*n)+1 artificial rewards, default a=2 and Bernoulli(1/2).
`ReBoot` uses residuals plus two artificial residuals +/-sqrt(n+2)*sigma, with
default sigma=1 and independent normal weights. Custom weights take `(rng,size)`.
`ReBootG` samples the equivalent Gaussian perturbation directly.

SDA leader ties use maximum count, then reward sum, then retention of the
previous eligible leader, then a random tie break. RB/LB/IB/LDS compare only
strictly lower-count challengers. `RBSDA` retains the legacy exclusive upper
bound on block starts; `include_last_block=True` includes the final block.
`LBSDA` uses the latest block. `WRSDA` uses BESA duels without replacement,
including equal-count arms. `IBSDA` marks previously used indices until the
available pool is exhausted. `LDSSDA` uses circular blocks starting at a shared
one-dimensional Sobol fraction each round, starting at sequence index 1.

`SSMC` compares all contiguous leader blocks when the leader changes and the
latest block while it persists. `SSMCStar` uses disjoint blocks on leader
changes. Both allow equal-count comparisons. SSMC defaults to sqrt(log(round))
forced exploration; the other subsampling variants default to none. The source
SSMC* reset its block cache inside every round; the migrated behavior does not
pretend that cache eliminated comparisons.

`BESA` uses a shuffled elimination tournament. Each duel subsamples the arm with
more observations without replacement to match the smaller history. Ties are
random. `initial_pulls=1` controls round-robin initialization.

All round policies keep pending pulls until successful updates, so a horizon
may stop partway through a round. This stationary `LBSDA` is distinct from
SW-LB-SDA in `nonstationary.subsampling`. Stationary `LimitedMemorySDA` lives
in `mab.subsampling`; it retains bounded per-arm histories with all-time counts.

## Gradient policies

SGB starts with zero preferences and uniform action probabilities. After an
observed reward r it updates `theta += eta(t)*(r-baseline)*(one_hot(action)-p)`.
Softmax subtracts the maximum preference for numerical stability. A constant
eta defaults to .1; `ScheduledSGB` requires an explicit callable schedule.
An optional `AffineReward` transforms rewards for learning, while logged rewards
and public observed statistics stay on their original scale.

SAMBA updates action probabilities directly, with alpha in (0,1), default .1.
Transformed rewards must lie in [0,1] to preserve its probability simplex.
Use `AffineReward(.5,.5)` for {-1,1} observations. It also starts uniformly,
without compulsory initial arm pulls. SGB and SAMBA retain the selected action
until its update; an update for another action is rejected.

## Evaluation and scope

Every executed pull counts toward the horizon, including initialization and
partial rounds. Cumulative pseudo-regret is `sum(max(mu)-mu[action])`; raw
rewards and cumulative rewards are separate. Exactly tied indices use the
policy's explicit Generator.

The maintained scope here is stationary, independent-arm mean reward bandits.
Implemented IDS/VIDS, knowledge gradient, structured models, nonstationarity,
CVaR, extreme and revenue objectives are described in [extensions](extensions.md).
They use explicit objective runners and model inputs.
