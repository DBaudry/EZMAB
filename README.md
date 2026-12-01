# Easy Multi-Armed Bandit Experiments

I started EZMAB by bringing together code from several of my papers. I wanted
something my students and collaborators could reuse, and I hope this can be useful more broadly!

Here are a few of the settings you can experiment with:

- **Stationary bandits** (i.e. the standard MAB) with policies designed to minimize regret.
- **Nonstationary bandits** with stochastic rewards whose distributions can
  change over time.
- **CVaR bandits** with policies that optimize the average reward in the lower
  tail of the distribution.
- **Extreme bandits** where the goal is to observe the largest reward within the
  pull budget.
- **Fair bandits** that maximize total reward subject to minimum expected
  revenue targets for each arm.

In the future, I'd like to extend some of these. For instance, by extending the CVaR setting to more general risk and performance measure, or by turning the Fair bandits part into a general constraints framework (BwK, bandits with linear constraints,...). I'd also like to add FTRL policies and a testbed for adversarial bandits in the future.

Within each setting, policies are grouped by general families of exploration/exploitation approaches. For instance, you'll find
UCB-style methods under `optimism`, and Thompson sampling and related methods
under `sampling`. Several standard policies default to Gaussian reward models.
You can choose other distributions and adjust the policy to match. For example,
KL-UCB can use a Bernoulli KL divergence for binary rewards.

My goal is to make it easier to go from a policy comparison to figures you can
use in a paper. You can run Monte Carlo simulations in parallel, save the
results, and plot them. Start with a basic policy comparison or a parallel run
that exports figures. [Stationary bandit example](examples/stationary.py)
· [Parallel Monte Carlo example](examples/monte_carlo.py)

Many thanks to Patrick Saux, Fabien Pesquerel, Yoan Russac, Romain Gautron,
Alexandre Filiot, Emilie Kaufmann, Odalric-Ambrym Maillard, and Hugo Richard for
their contributions to the repositories that EZMAB builds on.
[Detailed acknowledgments](#acknowledgments)

## Install

The distribution and Python import are both named **`ezmab`**. Install from this
checkout with Python 3.10 or later:

```bash
python -m pip install -e '.[parallel,plot]'
```

Core runtime dependencies are NumPy and SciPy. The optional `parallel` extra adds
joblib; `plot` adds Matplotlib. Add `optimization` for CVXPY moment constraints.
For development, install `pip install -e '.[dev,optimization]'` and run `pytest`.

## Monte Carlo experiments

Compare policies over **300 independent trajectories of 1,000 pulls**:

```python
from ezmab import Bernoulli, BernoulliThompsonSampling, StationaryBandit, UCB, run_repeated
from ezmab.plotting import plot_regret

bandit = StationaryBandit([Bernoulli(.2), Bernoulli(.5), Bernoulli(.7)])
factories = {"UCB": lambda: UCB(3), "TS": lambda: BernoulliThompsonSampling(3)}
results = {
    name: run_repeated(bandit, factory, horizon=1000, repetitions=300,
                       seed=42, n_jobs=-1)
    for name, factory in factories.items()
}
ax = plot_regret(results)  # Monte Carlo mean ± one standard error
ax.figure.savefig("regret.svg", bbox_inches="tight")
```

`n_jobs=1` runs serially; `-1` uses available CPUs; a positive integer sets the
worker count. Trajectory seeds and ordering stay the same across worker counts.
Each trajectory gets a fresh policy and a copied environment (or an environment
factory). Results retain all actions, rewards and metrics with axes
`(repetition, pull)`, and can be saved and loaded without rerunning experiments.
In standalone scripts, put process-parallel calls inside an
`if __name__ == "__main__":` guard.

The [Monte Carlo guide](docs/monte_carlo.md) covers objective runners, seed replay,
parallel configuration and memory. The [plotting guide](docs/plotting.md) covers
error bands, trajectory distributions, allocations and figure export.
For a complete comparison with saved results and SVG/PDF/PNG figures:

```bash
python examples/monte_carlo.py --runs 300 --horizon 1000 --jobs -1 \
  --output outputs/monte-carlo
```

Use `run(bandit, policy, horizon, seed=...)` for a single trajectory.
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
with an entry for every one of the **106 public policies**. Entries give canonical
imports, originating papers, later analyses, model and prior qualifications, and
explicit labels for local variants. The [bibliography](docs/references.md) and
[BibTeX file](docs/references.bib) collect the references in one place.

## Acknowledgments

Many thanks to the colleagues who helped implement the bandit policies brought
together in EZMAB.

- **Patrick Saux** for Dirichlet sampling policies.
- **Fabien Pesquerel** for fast IMED variants.
- **Yoan Russac** for nonstationary, linear, and extreme bandit policies.
- **Romain Gautron** for CVaR bandit policies.
- **Alexandre Filiot** for information-directed sampling (IDS).
- **Emilie Kaufmann** and **Odalric-Ambrym Maillard** for subsampling dueling
  algorithms (SDA).
- **Hugo Richard** for bandit policies with per-arm revenue constraints.

## Objectives and policy families

| Problem | Environment / runner | Implementations |
| --- | --- | --- |
| Stationary expected reward | `StationaryBandit` / `run` | UCB/KL-UCB, IMED/MED (empirical, fast, online, grid), TS/NPTS, bootstrap, SDA/BESA/SSMC, SGB/SAMBA |
| Lower-tail reward CVaR | `CVaRBandit` / `run_cvar` | CVaR-NPTS, bootstrap, finite-support TS, Brown-UCB, MARAB, CVaR-UCB, CVaR-RB-SDA |
| Maximum observed reward | `ExtremeBandit` / `run_extreme` | ExtremeHunter/ETC, MoMax/QoMax ETC/SDA, SMAX, MaxMedian, ThresholdAscent |
| Changing expected rewards | `PiecewiseStationaryBandit` / `run_nonstationary` | Sliding-window/discounted TS and UCB/KL-UCB, EXP3.S, restarted EXP3, CUSUM, monitored UCB, SW-SDA |
| Bayesian information | `StationaryBandit` / `run` | IDS/VIDS by posterior sampling or quadrature, GP-UCB, knowledge gradient and KG* approximations |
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
  distributions/    # Scalar reward families and mixtures
  environments/     # Reward generation, structured inputs, objective references
  policies/
    mab/             # Stationary independent-arm mean reward
      optimism/      # UCB, KL-UCB, Bayes-UCB, MOSS, robust/tuned indices
      sampling/      # thompson/, dirichlet/, resampling/
      divergence/    # IMED/MED, fast/online/grid and moment variants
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
  plotting.py       # Curves, uncertainty bands, final distributions and allocations
experiments/        # Reproducible, editable JSON configurations and drivers
examples/           # Small demonstrations
tests/             # Source and installed-wheel checks
docs/              # Architecture, assumptions, coverage and release work
tools/             # Policy documentation generator
outputs/            # Generated results, ignored by Git
```

Policy imports follow the setting and family, as in `ezmab.policies.mab.optimism`
and `ezmab.policies.nonstationary.optimism`. Policy classes are also available
directly from `ezmab`. Shared statistical components avoid copying the library
into each extension. See [architecture](docs/architecture.md), [policy catalog](docs/policies/README.md),
[stationary assumptions](docs/algorithms.md), and [distributions](docs/distributions.md).

## Experiments and validation

```bash
python experiments/validation/subsampling/run.py --jobs -1 --output outputs/subsampling
python experiments/validation/stationary_families/run.py --jobs -1 --output outputs/stationary
python experiments/validation/extensions/run.py --jobs -1 --output outputs/extensions
```

The standard comparison budget is **2,000 pulls × 80 independent repetitions**.
Use `--horizon 30 --runs 2` for a smoke run. Results include numeric trajectories,
seeds, sample standard errors, recipes and software/source metadata. Use a new
output directory each time. The [extension driver](experiments/validation/extensions/README.md)
supports filtering by objective or policy.

The suite checks every public concrete policy, 170 frozen stationary traces and
two allocation traces, analytic objective cases, numerical solvers, configuration
recipes and saved result replay. All test inputs and expected traces are included
in this repository. [CI](.github/workflows/tests.yml) tests Python 3.10/3.13 and
NumPy 1/2, including installed-wheel execution. See
[validation and release work](docs/release.md) for completed checks and remaining
release tasks. Policy attribution is collected in the [bibliography](docs/references.md).

## Paper reproductions

[Experiments](experiments/README.md) organizes nine paper suites with parallel
100-run review settings, portable aggregate statistics and explicit reproduction
limits. The older engineering examples live in `experiments/validation/`.

The [saved paper review](experiments/results/README.md) contains 100-run comparisons, figures and aggregated statistics. Read the [findings](experiments/results/FINDINGS.md) for confirmed checks, source inconsistencies and results that remain unverified.
