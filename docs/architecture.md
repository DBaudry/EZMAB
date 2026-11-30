# Architecture

The package separates true reward laws, policy assumptions, decisions and
experiment execution. NumPy and SciPy are runtime dependencies. CVXPY is an
optional extra used only by moment-constrained divergence optimization.
The `parallel` extra adds joblib for trajectory workers; `plot` adds Matplotlib.

| Module | Owns | Interface |
| --- | --- | --- |
| `distributions` | Reward laws, actual moments and support | `sample(rng,size=None)` |
| `environments` | Available arms and reward generation | `StationaryBandit.pull(arm,rng)` |
| `components` | Confidence functions, posterior models, divergences, anchors, empirical representations, constraints and schedules | Small callable protocols or immutable parameter objects |
| `policies` | Action rules and learned state | `select(rng)`, `update(arm,reward)`, `reset()` |
| `state` | Actual observed counts, sums and optional per-arm histories | `RunningStatistics`, `RewardHistory` |
| `simulation` | Pull budgets, random streams, logs, repetitions and result files | `run`, `run_repeated` |
| `configuration` | Explicit public constructors from JSON recipes | `build_policy`, `build_component`, `build_distribution` |
| `evaluation` | Metrics using reference model properties | `cumulative_pseudo_regret` |
| `plotting` | Monte Carlo curves, explicit error bands, distributions and figure styling | `plot_regret`, `plot_metric`, `plot_final`, `plot_allocation` |

The policy receives the number of arms and its explicit model assumptions. It
never receives the environment, true means or true reward-law parameters.
Changing the environment does not change the policy's Gaussian variance or
bounded support. The [assumption guide](algorithms.md) records those defaults; the
[policy catalog](policies/README.md) records papers and per-model attribution.

## Components

An index policy can use a confidence callable `(mean,count,budget)`. KL-UCB
can wrap a mean divergence; empirical KL-UCB wraps a history-based oracle.
IMED and MED share the divergence contract but implement different selections.
A posterior provides observation validation and draws from sufficient state;
Thompson sampling supplies the action rule. Dirichlet sampling combines an
anchor, empirical mass representation, and argmax or dueling selection rule.

The protocols are deliberately small. Components do not inherit the simulator
or inspect hidden environment properties. Concrete presets are convenient
defaults rather than mandatory model-family inheritance. Custom callables work
in direct Python usage; only named public presets can appear in JSON recipes.
Confidence and divergence components can be shared or supplied as an explicit
list per arm, covering known heteroscedastic Gaussian models without giving
policies access to their environment.

`configuration` recursively constructs explicit component/distribution recipes
from a fixed registry. It does not evaluate code or import arbitrary names.
For example, `{"policy":"KLUCB","parameters":{"divergence":
{"component":"BernoulliKL"}}}` records a Bernoulli model independently of
the configured environment. Effective recipes are saved beside trajectories.

## State and initialization

Counts and sums contain actual observations only. Prior concentrations and
anchors are separate parameters. Most confidence, TS, divergence and bootstrap
policies initialize each arm once. NPTS can start from anchor-only laws, SGB
and SAMBA start uniformly, and constrained DS explicitly defaults to 10 pulls
per arm. The simulator owns none of these rules.

Counts/sums use O(K) state. Policies requiring raw observations enable optional
O(T) per-arm histories. Gaussian TS and analytic KL policies do not store full
histories. Empirical K-inf, Dirichlet dueling, bootstrap, finite-support TS and
subsampling do. Quantile compression currently reduces the representation used
for a draw, not retained history. Limited-memory methods use separate bounded buffers rather than full histories.

Round-based policies plan a leader and all challengers from one snapshot and
queue the resulting pulls. `select` reads the next action; a successful matching
`update` consumes it. The simulator can therefore stop at any actual pull,
including within a round, without a special batched-action API.

## Execution and randomness

`run` validates arm counts and horizon, resets the policy, creates separate
reward/policy generators, and executes exactly the specified number of pulls.
Results retain actions, original rewards and cumulative pseudo-regret. A zero
horizon is valid. Reusing a policy in a new run starts a fresh experiment.
Policies clear all extra state in `reset`, including pending actions, caches,
preferences, probabilities, histories and Sobol sequence position.

Sampling uses explicit `numpy.random.Generator` instances, also passed to SciPy
as `random_state`. No implementation uses NumPy's global RNG. Reward and policy
streams are independent children of the run's SeedSequence. A policy-side
reward transform changes learning, while logs retain the actual reward.

Both repeated runners use a shared Monte Carlo executor: fresh policies and
copied environments (or environment factories) isolate each repetition.
`n_jobs=1` is serial; `-1` or a positive count selects joblib workers with a soft
process preference. Workers return results in repetition order. Child
seeds retain their prefix when the requested repetition count changes. Results
have axes `(repetition,pull)`, and expose mean regret, sample standard errors and
final summaries. A single repetition has undefined standard errors. All
trajectories remain available, so memory scales with repetitions times horizon.
The [Monte Carlo guide](monte_carlo.md) describes seed replay, process configuration
and memory overhead. Serial execution does not import joblib.

`save(new_directory,metadata=...)` writes numeric NPZ trajectories and JSON
recipes, seeds, software versions and package-source hash. Existing directories
are rejected. Factories and arbitrary callables cannot be reconstructed
automatically; experiment drivers supply their explicit settings.
`load_result` reads either repeated result type without executing recipes or
loading pickle. The [plotting helpers](plotting.md) accept results or saved
directories and import Matplotlib only when used.

## Package and extensions

Top-level imports remain convenient; family packages expose the same public
classes. The canonical hierarchy is setting first, then selection family: for example,
`policies.mab.optimism`, `policies.nonstationary.optimism`, and
`policies.risk.sampling`. Shared `components` remain independent of settings.
Tests use checked-in reward tapes and expected action/allocation sequences,
independent mathematical references, and property checks. Package installation,
documentation generation and tests use only repository files and declared
dependencies.

`examples/` contains small demonstrations. `experiments/` holds thin configured
drivers; 2,000 pulls and 80 independent repetitions are the standard reproduction
budget. Solver checks and automated smoke tests use smaller horizons.

Structured observations, allocation vectors, changing environments, CVaR and
extreme objectives use dedicated environments, policy state and comparators.

## Objective and structure extensions

`simulation.runner.collect` is the shared scalar pull-budget engine. Objective
runners own references and metrics: `run_cvar`, `run_extreme`,
`run_nonstationary` and `run_revenue`. They produce `ObjectiveResult`; repeated
runs retain named metric arrays in `ObjectiveRepeatedResult`. None of these
runners feeds reference parameters back to a policy.

Forgetting counts/sums are separate from audit statistics. Global-window
policies retain bounded `(arm,reward)` observations; discounted methods retain
only sufficient statistics. Limited-memory SDA has bounded per-arm buffers and
no full reward history. QoMax-SDA stores undominated suffix maxima and queues
actual observations separately from conceptual batch sizes.

IDS splits posterior moments, information gain, and allocation optimization.
Finite-model IDS computes predictive information exactly. Linear methods own a
shared Gaussian regression posterior and explicit action features. Allocation
policies expose the probability vector used for the selected arm; revenue
metrics record both reward and constraint shortfall. A sub-probability fair
allocation is a component, completed by a full policy before sampling.

Stationary implementations live in `policies/mab/`. The `risk/`, `extreme/`,
`nonstationary/`, `bayesian/`, `linear/` and `revenue/` settings subdivide by
selection family as appropriate: `optimism`, `sampling`, `subsampling`,
`information`, `primal_dual`, and other explicit rules. Confidence-based and
posterior-quantile methods share `optimism`. Limited-memory stationary SDA lives
in `mab/subsampling`; forgetting methods live in `nonstationary`.

Previous module paths are thin compatibility reexports of the canonical class
objects within the `ezmab` namespace. They contain no second implementations. Top-level imports, class names,
constructor signatures, JSON recipe names and algorithm behavior are preserved.
The setting READMEs and bibliography are generated offline from
`docs/policy_references.json`; tests require a reference record for every public
policy and verify both import paths. Research attribution distinguishes origins,
analyses, building blocks and local adaptations.
