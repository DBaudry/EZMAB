# Extended objectives and models

For individual policy citations and canonical imports, use the setting READMEs:
[CVaR](policies/risk/README.md), [extreme](policies/extreme/README.md),
[nonstationary](policies/nonstationary/README.md), [Bayesian](policies/bayesian/README.md),
[linear](policies/linear/README.md), and [revenue](policies/revenue/README.md).
The [global catalog](policies/README.md) explains attribution labels.

## CVaR

`lower_cvar(values, alpha, weights=None)` computes the mean of the worst alpha
probability mass, including partial atoms. Alpha=1 is the mean. Higher scores are
better. `CVaRBandit` calculates reference arm CVaRs without exposing them to a
policy. Finite, Gaussian and negative-exponential references are analytic; other
catalogue distributions use CDF quadrature. Supply `reference_values` when an
analytic reference is available or quadrature is unsuitable.

All bounded CVaR policies validate rewards against known support [0,1] by default.
`CVaRNPTS` adds an upper anchor of 1; `CVaRBootstrap` mixes a sampled empirical CVaR
with a Beta upper bonus. `CVaRThompsonSampling` requires the known finite support,
with positive Dirichlet concentrations. Brown-UCB, MARAB and CVaR-UCB retain their
separate confidence constructions; MARAB and CVaR-UCB take an explicit horizon.
`CVaRRBSDA(upper_bonus=False)` disables the archived upper bonus.

`run_cvar` reports cumulative arm-CVaR gaps. This is the archived **CVaR
pseudo-regret**, not the CVaR of the learner's entire reward sequence.

## Extreme rewards

`ExtremeBandit` accepts reward laws without requiring a finite mean. Its runner
records running maxima, including negative values. `ExtremeExploreThenCommit`
accepts a user statistic; the simple variant uses the maximum. `MoMaxETC` and
`QoMaxETC` use `batches × batch_size` real observations per arm, then compare the
median or selected quantile of batch maxima.

`MaxMedian` uses the ceil(n_arm / minimum_count)-th largest observation.
`ThresholdAscent` uses global top-reward thresholds and a Chernoff confidence
index. `ExtremeHunter` and `ExtremeETC` implement the archived second-order Pareto
index in log space, with explicit tail and confidence parameters. These are
Pareto-tail methods; passing arbitrary finite rewards does not establish their
statistical assumptions. Archived names N/r correspond to `exploration_pulls` and
`tail_fraction`. A theoretical delta can be calculated explicitly from horizon
and arm count; the default is .1.

`SMAX` compares maxima with the latest equally sized leader block. MoMax/QoMax-SDA
track **conceptual batch lengths separately from actual reward counts**, queue each
scalar pull, and can stop part-way through a batch. Undominated suffix maxima
replace full batch histories. Strictly decreasing rewards remain a worst case
for storage. Median MoMax is QoMax at quantile .5; no duplicate implementation
is maintained. Quantile tie breaking recomputes the current scores rather than
retaining stale cached statistics from the original tracker.

## Changing environments

`PiecewiseStationaryBandit([(0, first_arms), (1000, second_arms)])` changes before
pull 1,000 on a global zero-based clock. Unplayed arms change too. The runner
resets the clock and reports regret against the best arm **at each pull**.

Sliding-window TS/UCB retain the last `window` global pulls. Discounted methods
multiply **all** learning counts and sums by `discount` before adding the latest
observation. `policy.stats` always contains actual undiscounted observations;
`policy.learning` contains the forgetting statistics. Confidence functions and
budgets can be supplied independently. The maintained default confidence budget
is log(effective sample size), with a lower time bound of two. This fixes and
standardizes inconsistent archived time/discount formulas; explicit callbacks
can reproduce their exploration constants.

Gaussian forgetting TS defaults to unit observation variance and an improper
prior. Pass `posterior=BetaBernoulliPosterior()` for the archived bounded DTS/SW-TS
presets, or a proper Gaussian posterior to specify mu_0/sigma_0. Sliding-window
KL-UCB and discounted KL-UCB default to Bernoulli divergence, matching their
historical names; other models require an explicit divergence.

EXP3.S and restarted EXP3 validate bounded [0,1] rewards by default, maintain
stable log weights, and expose their sampling probabilities. Restart periods
count every pull. CUSUM-UCB resets a detected arm after a warmup reference period;
monitored UCB compares halves of a bounded reward window and resets all learning
state on detection. Neither erases audit counts.

`SlidingWindowSDA(diversity=True)` includes SW-LB-SDA's eligible-leader and
diversity rules. `diversity=False` gives the baseline, and
`random_blocks=True, diversity=False` gives SW-RB-SDA. Counts **and comparison
blocks** come from the same global window. Expired arms are forced safely.
`LimitedMemorySDA` keeps all-time counts/sums but only a configurable number of
recent per-arm rewards; it is a stationary memory-saving policy, not a change
detector. A nondecreasing memory schedule is recommended because discarded data
cannot be recovered.

## Bayesian information and knowledge gradient

`InformationDirectedSampling` separates the posterior, optimal-arm moments and
information-ratio allocation. `BernoulliIDS` uses predictive mutual information;
`GaussianVIDS` uses a variance surrogate. Default sampling uses 1,000 posterior
draws per decision. `method='grid'` uses explicit quadrature with configurable
`grid_size` and `grid_range`, mapping IDS_approx/VIDS_approx. Quadrature introduces
approximation error; highly concentrated or singular priors can need a finer grid
or sampling. Monte Carlo winner probabilities are estimates, not convergence
certificates.

The allocation optimizer minimizes `(p @ delta)**2 / (p @ information)` over
one/two-arm mixtures analytically. With zero information it selects minimum
expected regret; zero expected regret has zero ratio. Bernoulli variance IDS
uses a deterministic ratio by default, and Gaussian VIDS uses randomized
allocations, matching the source variants. `randomized` makes the choice explicit.
Optional `commit_threshold` reproduces the source's permanent learning-stop
heuristic. **It is disabled by default**, avoiding accidental commitment from a
small Monte Carlo sample.

IDS and GP-UCB require a proper prior. Gaussian defaults use N(0,1), independently
of the improper default for ordinary Gaussian TS. `GPUCB(tuned=.9)` maps tuned
GP-UCB. Gaussian/Bernoulli knowledge gradient uses an explicit horizon;
`optimized=True` preserves the respective **archived KG* approximation** and
finite zero-gap guards. It is not an exact solution of the optimized KG problem.

Ordinary TS and Bayes-UCB accept `initial_pulls=0` when the prior is proper,
covering the IDS repository's prior-start variants. Improper Gaussian TS keeps
initialization compulsory.

## Structured observations

`LinearGaussianBandit(features, theta)` generates rewards; policies receive only
the known action features. Linear policies share a Gaussian regression posterior,
so observing an arm teaches them about other arms through the features. Prior
precision, prior mean and observation variance are explicit. `LinearUCB` uses
ridge regularization. Linear TS, Bayes-UCB, GP-UCB (including tuned), and sampled
VIDS use the same posterior component. The movie-feature input is an ordinary
feature matrix; loading the archived MovieLens CSV files is an experiment concern.

`FiniteModelIDS(n_arms, likelihoods, outcomes, prior=None)` maintains a posterior
over a finite model set. The likelihood shape is models × arms × outcomes. Reward
outcomes must be finite and distinct because scalar rewards identify observations.
Information gain is computed exactly, impossible observations raise an error,
and model ties split optimal-arm mass symmetrically. `FiniteModelBandit` selects
one model for reward generation without exposing it to the policy.

## Revenue allocations

Revenue policies sample one arm from an explicit allocation and expose
`last_allocation`. Rewards must lie in [0,1]; minimum revenues are nonnegative,
with sum at most one. `RevenueBandit` checks the **reference** feasibility
`sum(lambda / mean) <= 1`; policies do not receive unknown means.

`MinimumRevenueAllocation` implements the archived `Fair` **sub-probability**
allocation. `FairRevenuePolicy` assigns the remaining probability to its bandit
rule. `RevenueEstimator` offers greedy, UCB/LCB and KL-UCB/LCB estimates. This is a
composable component rather than a standalone policy that returns incomplete
probabilities. `RevenueBanditPolicy` implements the pure bandit selection rule.
LagrangeBwK and BanditQ use their own allocation updates; the log-barrier simplex
solver is bracketed and checked through its optimality conditions. `LagrangeBwK`
defaults to the noncontextual covering instance of Slivkins et al.'s
LagrangeCBwLC framework, with EXP3.P, Hedge, and a time resource. `eta` sets the
Lagrangian radius; `delta` sets EXP3.P's confidence level (default `1/max(2,T)`).
`variant="archived"` explicitly retains the old fairbandits equations, including
their discrepancies. `BanditQ` retains the author's bandit-feedback equations
with `V=sqrt(T)`. See the [paper comparison](revenue-paper-audit.md) for formulas,
independent checks and finite-budget results. RevenueETC
keeps separate phase counts and estimates. AnytimeRevenueETC handles zero
constraints and zero-probability phases explicitly.

`run_revenue` reports per-arm cumulative realized revenue, target shortfall,
allocations, and a **signed feasible-oracle expected-reward gap**. Negative gaps
are valid if a learner earns more by violating targets; inspect shortfalls too.
It also reports cumulative expected revenue, its pathwise target shortfall,
cumulative per-round revenue shortfalls, and cumulative per-round excess regret.
Expected metrics use reference means only in evaluation. The paper's long-term
metrics put the positive part **after** averaging over repetitions; this differs
from averaging the pathwise `expected_revenue_shortfall`. The audit driver
reports both, with explicit names.
Finite-horizon experiments do not establish unconditional revenue guarantees.

## Extension points

Optimism policies accept a confidence component; TS/IDS take posterior models;
DS takes anchors/empirical representations; IMED/MED take mean or empirical
per-observation divergences. Forgetting statistics, linear posteriors, optimal-arm
moments and revenue estimators are separate reusable components.
`AffineDivergence()` gives Rademacher KL through a Bernoulli transform.
`BinarizedPolicy` can adapt a supplied inner policy, with raw rewards kept in logs;
`BinarizedIMED` is the archived bounded IMED preset. `IndexPolicy` and
`ForgettingIndexPolicy` expose callback-based selection frameworks. Arbitrary
callbacks require Python construction rather than JSON recipes.
