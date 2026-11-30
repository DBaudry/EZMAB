# EZ MAB

A reusable Python library for the bandit algorithms developed across the historical
research repositories: stochastic MAB, CVaR, extreme rewards, changing environments,
information-directed sampling, linear and finite latent models, and revenue constraints.
The original snapshots remain unchanged in the locally ignored `Context/` folder.
The installed package runs independently of them.

## Install

The distribution and Python import are both named **`ezmab`**. Install from this
checkout with Python 3.10 or later:

```bash
python -m pip install -e '.[dev]'
python -m pytest
```

Runtime dependencies are NumPy and SciPy. Add `optimization` for CVXPY moment
constraints: `pip install -e '.[dev,optimization]'`.

```python
from ezmab import Bernoulli, BernoulliThompsonSampling, StationaryBandit, run

bandit = StationaryBandit([Bernoulli(.2), Bernoulli(.5), Bernoulli(.7)])
result = run(bandit, BernoulliThompsonSampling(3), horizon=2000, seed=42)
print(result.final_pseudo_regret)
```

Policies select one arm and update from its observed reward. Every runner resets
its policy, counts initialization within the pull budget, and uses separate reward
and decision random streams. Policy state is separate from returned trajectory logs.

Gaussian UCB, KL-UCB, IMED/MED and TS default to observation variance **1**.
Gaussian TS uses the **improper flat prior**. Bayesian IDS and GP-UCB require a
proper prior, defaulting to N(0,1). **Bounded NPTS and CVaR-NPTS default to anchor 1
and known support [0,1]**; configure both bounds and anchor for another interval.
For Bernoulli likelihoods use an explicit posterior/divergence or a named preset.

## Policy catalog and papers

The [policy catalog](docs/policies/README.md) links to a README for each setting,
with an entry for every one of the **101 public policies**. Entries give canonical
imports, originating papers, later analyses, model and prior qualifications, and
explicit labels for local variants. The [bibliography](docs/references.md) and
[BibTeX file](docs/references.bib) collect the references in one place.

## Objectives and policy families

| Problem | Environment / runner | Implementations |
| --- | --- | --- |
| Stationary expected reward | `StationaryBandit` / `run` | UCB/KL-UCB, IMED/MED, TS/NPTS, bootstrap, SDA/BESA/SSMC, SGB/SAMBA |
| Lower-tail reward CVaR | `CVaRBandit` / `run_cvar` | CVaR-NPTS, bootstrap, finite-support TS, Brown-UCB, MARAB, CVaR-UCB, CVaR-RB-SDA |
| Maximum observed reward | `ExtremeBandit` / `run_extreme` | ExtremeHunter/ETC, MoMax/QoMax ETC/SDA, SMAX, MaxMedian, ThresholdAscent |
| Changing expected rewards | `PiecewiseStationaryBandit` / `run_nonstationary` | Sliding-window/discounted TS and UCB/KL-UCB, EXP3.S, restarted EXP3, CUSUM, monitored UCB, SW-SDA |
| Bayesian information | `StationaryBandit` / `run` | IDS/VIDS by posterior sampling or quadrature, GP-UCB, knowledge gradient and archived KG* approximations |
| Shared linear parameter | `LinearGaussianBandit` / `run` | Linear TS, UCB, Bayes-UCB, GP-UCB and VIDS |
| Finite latent models | `FiniteModelBandit` / `run` | Exact finite-model IDS |
| Per-arm revenue targets | `RevenueBandit` / `run_revenue` | Fair allocation/bandit, LagrangeBwK, BanditQ, fixed-horizon and anytime revenue ETC |

```python
from ezmab import Bernoulli, CVaRBandit, CVaRNPTS, run_cvar

bandit = CVaRBandit([Bernoulli(.8), Bernoulli(.95)], alpha=.2)
result = run_cvar(bandit, CVaRNPTS(2, alpha=.2), horizon=2000, seed=42)
print(result.metrics['cvar_pseudo_regret'][-1])
```

CVaR averages the worst `alpha` mass of **rewards**, with fractional mass at the
quantile. Extreme results report running maxima; changing environments use dynamic
pseudo-regret. Revenue results include actual per-arm revenue and target shortfall.
[Examples and assumptions](docs/extensions.md) explain the comparators and required inputs.

## Organization

```text
src/ezmab/
  components/       # Confidence bounds, posteriors, divergences, anchors, information, allocations
  distributions/    # All historical reward families and mixtures
  environments/     # Reward generation, structured inputs, objective references
  policies/
    mab/             # Stationary independent-arm mean reward
      optimism/      # UCB, KL-UCB, Bayes-UCB, MOSS, robust/tuned indices
      sampling/      # thompson/, dirichlet/, resampling/
      divergence/    # IMED/MED and empirical/moment variants
      subsampling/   # SDA, BESA, SSMC and stationary limited-memory SDA
      policy_gradient/ # SGB and SAMBA
      exploration/   # Generic index rules, exploration and commitment
    risk/            # sampling/, optimism/, subsampling/
    extreme/         # exploration/, optimism/, order_statistics/, subsampling/
    nonstationary/   # optimism/, sampling/, adversarial/, exploration/, subsampling/
    bayesian/        # information/, optimism/, knowledge_gradient/
    linear/          # sampling/, optimism/, information/
    revenue/         # optimism/, primal_dual/, exploration/
  state/            # Actual observations, optional histories and suffix maxima
  simulation/       # Seeded pull engine, objective runners, repetitions and persistence
  evaluation/       # Mean regret and exact/numerical CVaR references
experiments/        # Reproducible, editable JSON configurations and drivers
examples/           # Small demonstrations
tests/             # Source and installed-wheel checks
docs/              # Architecture, assumptions, coverage and release work
tools/             # Source audits, reference fixtures and policy documentation generator
Context/            # Local historical snapshots, ignored by Git
outputs/            # Generated results, ignored by Git
```

Earlier policy family paths remain available under `ezmab` through compatibility
reexports. See the [package rename notes](docs/migration.md#package-name) for updating
older imports. New code can use
`ezmab.policies.mab.optimism` or, for example,
`ezmab.policies.nonstationary.optimism`. The setting comes first, then the
action rule. Shared statistical components avoid copying the library into each
extension. See [architecture](docs/architecture.md), [policy catalog](docs/policies/README.md),
[stationary assumptions](docs/algorithms.md), and [distributions](docs/distributions.md).

## Experiments and validation

```bash
python experiments/subsampling/run.py --output outputs/subsampling
python experiments/stationary_families/run.py --output outputs/stationary
python experiments/extensions/run.py --output outputs/extensions
```

The standard comparison budget is **2,000 pulls × 80 independent repetitions**.
Use `--horizon 30 --runs 2` for a smoke run. Results include numeric trajectories,
seeds, sample standard errors, recipes and software/source metadata. Use a new
output directory each time. The [extension driver](experiments/extensions/README.md)
supports filtering by objective or policy.

The [source inventory](docs/policy_coverage.md) maps **357 historical policy entry
points** to maintained policies, explicit variants, components or abstract interfaces.
The suite includes 170 frozen stationary traces and two allocation traces, tests of every public concrete
policy, analytic objective checks, numerical solver checks, and package installation
checks. [CI](.github/workflows/tests.yml) tests Python 3.10/3.13 and NumPy 1/2.
See [validation and release work](docs/release.md) for what has been run and what
remains before publishing a release.
