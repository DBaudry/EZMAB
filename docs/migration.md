# Migration record

`Context/` is the historical reference and remains unchanged. The central package imports no code from it at runtime. The external `/home/dbaudry/Desktop/SGB` checkout is also a read-only reference.

## First slice

| Historical reference | Central implementation | Preserved behavior |
| --- | --- | --- |
| [ArmBernoulli and ArmGaussian](../Context/the_ultimate_npts/code/MAB/arms.py) | [distributions](../src/ezmab/distributions/) | Binary rewards with success probability p; Gaussian scale is a standard deviation. |
| [GenericMAB.UCB1 and Index_Policy](../Context/the_ultimate_npts/code/MAB/MAB.py) | [UCB](../src/ezmab/policies/mab/optimism/ucb.py) | One initial pull per arm; empirical mean plus `rho * sqrt(2 * log(total_pulls) / counts)`. `rho` is now named `exploration`. |
| [BetaBernoulliMAB.TS](../Context/the_ultimate_npts/code/MAB/BernoulliMAB.py) | [BernoulliThompsonSampling](../src/ezmab/policies/mab/sampling/thompson/thompson.py) | Initial pulls and the Beta(1 + successes, 1 + failures) default posterior. Explicit positive Beta priors are also supported. |
| [GaussianMAB.TS](../Context/the_ultimate_npts/code/MAB/GaussianMAB.py) | [GaussianThompsonSampling](../src/ezmab/policies/mab/sampling/thompson/thompson.py) | Known observation variances, improper flat mean prior, initialization, and posterior variance `v / n`. |
| [Tracker2.regret](../Context/the_ultimate_npts/code/MAB/tracker.py) | [cumulative_pseudo_regret](../src/ezmab/evaluation/regret.py) | Cumulative expected reward gaps against the best stationary arm. |

These concepts also occur in the other core candidates. This table identifies concrete reference implementations; it does not select a single historical repository as authoritative for every future method.

## Stationary subsampling milestone

| Historical reference | Central implementation | Preserved behavior |
| --- | --- | --- |
| [GenericMAB.RB_SDA](../Context/Sub-Sampling-Dueling-Algorithms-Neurips20/MAB.py) | [RBSDA](../src/ezmab/policies/mab/subsampling/sda.py) | Random contiguous leader blocks, strictly lower-count challengers, inclusive mean comparison, shuffled challenger order, and default zero forced exploration. |
| [GenericMAB.LB_SDA](../Context/Sub-Sampling-Dueling-Algorithms-Neurips20/MAB.py) | [LBSDA](../src/ezmab/policies/mab/subsampling/sda.py) | Last-block comparison with all challengers decided from the same round snapshot. |
| [get_leader](../Context/Sub-Sampling-Dueling-Algorithms-Neurips20/utils.py) | SDA leader selection | Maximal counts, then reward sums, retention of an eligible previous leader, then random tie breaking. |
| [Tracker2.rewards_arm](../Context/Sub-Sampling-Dueling-Algorithms-Neurips20/tracker.py) | [RewardHistory](../src/ezmab/state/history.py) | Separate ordered histories for each arm, optional on shared statistics. |

The round schedule is now an internal pending queue. Updates during a round do not change already selected challengers or the leader. A run may stop midway through the queue; initialization also respects horizons shorter than the number of arms, where the historical SDA loop indexed beyond its allocated trajectory.

The original RB sampler excludes the final possible contiguous block. The migrated default preserves this behavior. `include_last_block=True` deliberately changes the endpoint to sample every valid block; the comparison configuration leaves it false. The original source is unchanged.

The [configured comparison](../experiments/subsampling/README.md) adds serial independent repetitions, shared aggregation, sample standard errors, and NPZ/JSON storage. Its problem settings come from the historical driver, with explicitly recorded run sizes. It is a small comparison, not a claim to reproduce every paper figure.

## Intentional structural changes

- Policies and reward environments are separate objects. Policies learn from observations without accessing true means.
- The simulator owns the run loop, pull budget, seeds, and trajectory logs. Reusing a policy through `run` resets its observations.
- Distribution sampling and randomized decisions take explicit generators. Independent child streams replace global random state and internally generated arm seeds. Seeded trajectories are therefore not expected to be bit-for-bit identical to historical runs.
- Counts and reward sums are independent of logged trajectories and prior pseudo-counts.
- Parameters, rewards, arm indices, and run budgets are validated. Short horizons terminate within the requested budget.
- Pseudo-regret is accumulated as nonnegative mean gaps rather than a subtraction of cumulative sums, preserving the definition while avoiding cancellation in that subtraction.
- Runtime dependencies are NumPy and SciPy. CVXPY is an optional `optimization` extra for moment K-inf. Plotting, notebook dependencies and saved artifacts are outside the package.

## Validation

The tests check analytic posterior updates, sampling moments, initialization, pull budgets, exact regret examples, deterministic trace relationships, seed reproducibility, and isolation from both policy RNG consumption and NumPy's global random state. The installed example compares UCB and Thompson sampling on Bernoulli and Gaussian problems over independent repetitions.

For SDA, [tools/generate_sda_reference.py](../tools/generate_sda_reference.py) compiles the inspected original tracker, leader helper, and two SDA methods without executing historical imports or drivers. Fixed per-arm rewards and an RNG adapter allow both implementations to consume the same reward and decision draws. The checked-in fixture records source hashes and 108 action/reward traces covering Bernoulli, Gaussian, ties, three exploration rules, and partial rounds. The migrated default policies match these traces exactly. Normal tests use the fixture and do not access `Context/`.

Additional checks cover round snapshots, queue/reset behavior, the alternate RB endpoint, history isolation, repetition-seed replay, uncertainty estimates, saved results, and the comparison driver. CI runs the source tests and installed-wheel tests outside the checkout on Python 3.10 and 3.13, plus a small configured experiment. The workflow itself runs when the repository is hosted on GitHub.

The full historical experiment suites have not been executed or modified. Future algorithm migrations should add their source mapping, assumptions, and targeted comparisons here before retiring any duplicate maintained implementation.

## Stationary family migration

| Historical source | Maintained implementation / variant |
| --- | --- |
| ultimate_npts `NPTS`, unified_MED_TS `NPTS_star` | `sampling.dirichlet.NPTS`, `NPTSStar`; default anchor 1, support [0,1] |
| ultimate_npts `BDS`, `QDS`, `RDS`, `Generalized_NPTS` | `sampling.dirichlet`; shared round planner, explicit anchor and representation |
| unified_MED_TS `h_NPTS`, unifying-npts `DS` | `HNPTS`, `ConstrainedDS`; separate centered and uncentered feasibility rules |
| distribution-specific `TS`, `TS_star`, `TS_binarized` | `sampling.thompson` and posterior components; `star=True`, binarized and Rademacher presets |
| ultimate_npts `vanilla_bootstrap`, `Bootstrapped_TS`, `PHE`, `ReBoot`, `ReBootG` | `sampling.resampling`; optional artificial-history law and size, explicit perturbation/weight samplers |
| distribution wrappers `kl_ucb`, ultimate_npts `empirical_KL_UCB`, unifying-npts `KL_UCB` / `KL_UCB_proxy` | `KLUCB`, `EmpiricalKLUCB`, `CachedEmpiricalKLUCB`, using explicit divergences |
| ultimate_npts `IMED`, `empirical_IMED`, unified_MED_TS `Generic_MED`, `h_MED`, distribution-specific MED | `divergence.IMED`, `EmpiricalIMED`, `MED`, `EmpiricalMED`, `HMED` |
| unifying-npts `MED_exp` | `MED(count_correction=True,initial_pulls=10)`; each variant's initialization is explicit |
| NeurIPS SDA `BESA`, `SSMC`, `SSMC_star`, `WR_SDA`, `IB_SDA`, `LDS_SDA` | `subsampling.BESA`, `SSMC`, `SSMCStar`, `WRSDA`, `IBSDA`, `LDSSDA` |
| ultimate_npts `R_UCB_LT`, IDS repository `UCB_Tuned`, `MOSS`, `BayesUCB` | `confidence.RobustUCB`, `UCBTuned`, `MOSS`, `BayesUCB`; horizon and prior choices are explicit |
| core `DummyPolicy` / `RandomPolicy`, `ExploreCommit` | `exploration.RandomPolicy`, `ExploreThenCommit` |
| `/home/dbaudry/Desktop/SGB/MAB/MAB.py` `SGB`, `SGB_decay`, `SAMBA` | `policy_gradient.SGB`, `ScheduledSGB`, `SAMBA`; stable softmax and explicit reward transforms |
| All historical `arms.py` reward types | [Distribution catalogue and legacy mappings](distributions.md) |

Duplicate algorithm names and distribution-specific environment wrappers map to
one maintained action rule with model components. Experimental `bandits_xp` samplers map to their distinct maintained SDA
implementations and explicit variants. The CVaR, extreme, nonstationary,
IDS/knowledge-gradient, structured and allocation extensions are now implemented;
[complete coverage](policy_coverage.md) records all 357 source entry points and
intentional corrections. [Extension assumptions](extensions.md) define their
objectives and approximation limits.

### Intentional fixes and explicit variants

- Gaussian defaults use known variance one and the improper flat TS prior.
  Bernoulli, exponential and other models require explicit components/presets.
- Bounded NPTS retains the original anchor-first draw order and unit prior mass,
  but keeps pseudo-counts out of actual observed statistics. NPTS* and constrained
  DS use actual empirical reference means rather than dividing observed sums by
  counts augmented with an unobserved anchor. This intentionally fixes their
  historical shrinkage and may change decisions.
- Bounded empirical K-inf is normalized by actual sample count and never appends
  an upper endpoint to mutable histories. The historical empirical-KL-UCB bug
  mixed observed data and artificial support points.
- Bernoulli KL handles endpoints analytically, including KL(1,y)>0 when y<1.
  Bernoulli KL-UCB no longer gives index 1 to an all-failure arm unconditionally.
  Exponential KL consistently accepts means, avoiding wrapper-dependent inverse
  parameter conventions.
- Cached KL-UCB computes every dirty index with a fixed horizon budget and
  propagates errors. It does not retain the undefined `arms` variable, broad
  exception fallback or partially initialized cache in the proxy prototype.
  MED recomputes current divergences rather than using the prototype's optional
  approximate cache when the best empirical mean changes slightly.
- Power-moment K-inf enforces dual positivity for all real rewards. The archived
  box-only dual constraints were insufficient for that. Solver failures are
  reported instead of silently returning zero. Target-centered h-MED remains an
  explicitly labeled comparison oracle; it is not a general exact solver for
  classes bounded about their own unknown mean.
- QDS tail compression preserves positive mass, total count and empirical mean.
  Support/concentration ordering can change the association of seeded gamma
  draws while preserving the sampling law. Raw BDS/RDS retain exact source
  action traces; NPTS uses the constant-law correction below.
- Constant-valued Dirichlet laws return their exact support value after sampling
  weights. The old dot product could produce 1 +/- a few ulps for a point mass
  at 1, changing NPTS tie breaking across NumPy/BLAS versions. The independent
  historical reference adapter canonicalizes the same constant probability
  mixtures, and records this convention in the fixture. Only the bounded NPTS
  seed-42 trace changed when this correction was introduced; its old decisions
  depended on platform-specific rounding. All 62 generated traces agree under
  NumPy 1.26.3 and 2.2.6 with the explicit convention.
- SGB starts uniformly and uses a stable softmax. SAMBA requires transformed
  rewards in [0,1] and alpha in (0,1). Affine transformations affect learning,
  while reported reward statistics remain original observations.
- MOSS exposes fixed-horizon and anytime variants with a configurable confidence
  scale. Bayes-UCB uses an explicit posterior; its Gaussian default is flat,
  whereas the IDS snapshot used a proper prior. Their exact historical parameter
  choices are documented in the policy reference rather than silently inherited.
- The reward catalogue corrects Pareto/Lomax confusion, clipping versus
  conditioning, mixture variance and misspecified-tail moments. True splices
  and old contamination mixtures are distinguished in the distribution guide.

### Additional validation

[tools/generate_policy_reference.py](../tools/generate_policy_reference.py)
compiles selected inspected historical definitions without importing their
drivers or central policy implementations. Its checked-in fixture stores source
hashes and 62 traces for NPTS, BDS/RDS, generalized NPTS, vanilla bootstrap,
ReBoot/ReBootG, Gaussian IMED, SGB, scheduled SGB and SAMBA over bounded,
Gaussian and tied reward tapes. These match exactly under the documented
constant-law convention. Together with the existing
108 SDA cases there are 170 frozen source comparisons. Normal tests require
neither the external SGB folder nor Context.

Additional tests check confidence inversion, Bernoulli reduction of bounded
K-inf, exact one-point moment K-inf, mass-preserving empirical compression,
posterior draws, every reward law's moments, reward/support validation, stable
MED probabilities and softmax, SAMBA's simplex, short horizons, reset/replay,
component swapping and the JSON experiment driver.

The representative comparison in
`outputs/stationary-families-validation/` uses 2,000 pulls and 80 independent
seeds for seven problem/policy pairs (560 runs, 1,120,000 pulls). It covers
bounded NPTS/RDS/SGB and Gaussian flat-prior TS/IMED/RDS/SGB. Results and standard
errors are recorded in the [experiment guide](../experiments/stationary_families/README.md).
This validates the pipeline and provides a small comparison; it is not a claim
to reproduce every original figure.

## Extended objectives milestone

The full source audit, including the external SGB checkout, is recorded in
[policy_inventory.json](policy_inventory.json). It resolves every executable
policy entry point without importing the archives. New objective runners share
the scalar budget engine while preserving different comparators. Existing frozen
stationary traces remain unchanged. See [policy coverage](policy_coverage.md),
[extension assumptions](extensions.md), and [release validation](release.md).

## Setting-first policy packages and attribution

Implementations now follow the [policy catalog](policies/README.md): setting,
then family. `optimism` replaces the former `confidence` family. Examples:

| Previous import family | Canonical import family |
| --- | --- |
| `policies.confidence` | `policies.mab.optimism` |
| `policies.sampling.thompson` | `policies.mab.sampling.thompson` |
| `policies.sampling.dirichlet` | `policies.mab.sampling.dirichlet` |
| `policies.sampling.resampling` | `policies.mab.sampling.resampling` |
| `policies.divergence` | `policies.mab.divergence` |
| `policies.subsampling` | `policies.mab.subsampling` |
| `policies.policy_gradient` | `policies.mab.policy_gradient` |
| `policies.exploration` | `policies.mab.exploration` |
| `policies.nonstationary.LimitedMemorySDA` | `policies.mab.subsampling.LimitedMemorySDA` |
| `policies.risk.cvar` | `policies.risk.sampling`, `optimism`, or `subsampling` |
| `policies.extreme.maxima` | `policies.extreme.exploration`, `optimism`, `order_statistics`, or `subsampling` |
| `policies.nonstationary.forgetting` | `policies.nonstationary.optimism`, `sampling`, or `exploration` |
| `policies.nonstationary.detection` | `policies.nonstationary.optimism` |
| `policies.bayesian.ids` | `policies.bayesian.information` |
| `policies.bayesian.knowledge` | `policies.bayesian.optimism` or `knowledge_gradient` |
| `policies.linear.gaussian` | `policies.linear.sampling`, `optimism`, or `information` |
| `policies.revenue.allocation` | `policies.revenue.optimism`, `primal_dual`, or `exploration` |

All paths above are relative to `ezmab`. Previous imports reexport the
same class objects, including old implementation-module paths. Constructors,
configuration names and algorithm equations are unchanged by this organization.
New code should use the canonical setting packages. The root README links to
one README per setting, and the [bibliography](references.md) and
[BibTeX](references.bib) centralize sources. Citations distinguish published
algorithms from archived prototypes, adapters and altered rules.

## Package name

The distribution and import package are now `ezmab`, matching the `EZ_MAB`
repository. Replace `mab_library` with `ezmab` in Python imports and use
`ezmab[optimization]` for the optional solver dependency. Reinstall an editable
checkout with `python -m pip install -e '.[dev,optimization]'` to refresh its
distribution metadata. Policy names, constructors and JSON recipes are unchanged.
The earlier family paths remain supported under the `ezmab` namespace.

Saved reports in `docs/validation/` retain the original software names and source
hashes because they record experiments run before this rename. Newly saved
experiments identify the software as `ezmab`.
