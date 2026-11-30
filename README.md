# MAB library

This workspace brings together past work on multi-armed bandits (MAB), with the aim of building one clean, reusable Python library. The original projects are collected in [Context](Context/README.md). They cover standard stochastic bandits, subsampling, Dirichlet and Thompson sampling, risk aversion, non-stationarity, extreme rewards, and revenue constraints.

The `mab_library` package provides the shared stationary bandit pipeline, the NPTS/Dirichlet family, confidence and divergence policies, Thompson and bootstrap sampling, subsampling, and SGB/SAMBA. The reward catalogue covers the distributions used across the historical projects. The original projects remain unchanged under `Context/`.

## Install and run

Use Python 3.10 or later. From the repository root, install the package and development dependencies in your Python environment:

```bash
python3 -m pip install -e '.[dev]'
python3 -m pytest
python3 examples/stationary.py --horizon 2000 --runs 20 --seed 42
```

NumPy and SciPy are runtime dependencies. The `dev` extra adds pytest; `optimization` adds CVXPY for moment-constrained K-inf solvers. Install both with `pip install -e '.[dev,optimization]'`. Tests are scoped to `tests/`, so historical scripts in `Context/` are not collected.

```python
from mab_library import Bernoulli, BernoulliThompsonSampling, StationaryBandit, run

environment = StationaryBandit([Bernoulli(0.2), Bernoulli(0.5), Bernoulli(0.7)])
policy = BernoulliThompsonSampling(environment.n_arms)
result = run(environment, policy, horizon=2000, seed=42)

print(result.total_reward)
print(result.final_pseudo_regret)
```

`run` starts a fresh experiment, resets policy state, and counts initialization pulls within the horizon. Its result contains the selected arms, observed rewards, and cumulative pseudo-regret. Separate random streams handle rewards and policy decisions.

Gaussian confidence, KL-UCB, IMED/MED and TS default to known observation variance **1**. Gaussian TS keeps the **improper flat prior**, with optional proper priors supplied explicitly. `Gaussian(mean,std)` takes a standard deviation; the policy's `observation_variance` is a variance.

**Bounded NPTS defaults to anchor 1 and known support [0,1]**. For another interval, configure both its support and upper anchor. This bounded assumption is separate from the Gaussian defaults.

```python
from mab_library import NPTS, KLUCB, IMED, RDS, SGB
from mab_library.components import BernoulliKL

npts = NPTS(3)  # anchor=1, support=[0,1]
bounded_ucb = KLUCB(3, divergence=BernoulliKL())
gaussian_imed = IMED(3)  # Gaussian divergence, variance=1
adaptive_dirichlet = RDS(3)
gradient = SGB(3, eta=0.1)
```

See [policies and assumptions](docs/algorithms.md), [reward distributions](docs/distributions.md), [architecture](docs/architecture.md), and [source mappings and corrections](docs/migration.md).

## Family comparison

The [stationary family experiment](experiments/stationary_families/README.md) records reward laws and nested policy components in JSON. It defaults to 2,000 pulls and 80 independent repetitions:

```bash
python3 experiments/stationary_families/run.py --output outputs/stationary-families
```

Use `--horizon 30 --runs 2` for a smoke run, or repeated `--policy ClassName` options to select policies. A representative seven-pair validation at the standard budget has been run; its configuration, trajectories and uncertainties are under `outputs/stationary-families-validation/` locally.

## Subsampling experiment

The [comparison experiment](experiments/subsampling/README.md) evaluates UCB, Thompson sampling, RB-SDA, and LB-SDA on Bernoulli and Gaussian settings from the original SDA project:

Use 2,000 pulls and 80 independent seeds as the standard reproduction budget. Automated checks and quick examples can use smaller budgets.

```bash
python3 experiments/subsampling/run.py --output outputs/subsampling-comparison
```

It saves the effective configuration, all trajectories, independent repetition seeds, mean regrets, sample standard errors, and software/source metadata. Use a new output directory for every run. `RBSDA` and `LBSDA` can also be passed directly to `run`, or to `run_repeated` through a policy factory. SDA histories are optional policy state, separate from simulation logs.

The migration is checked against 170 frozen historical traces, including 108 SDA and 62 NPTS/Dirichlet/bootstrap/IMED/gradient traces. RB-SDA preserves the original exclusive block-start range by default; `include_last_block=True` explicitly includes the final possible block. The [CI workflow](.github/workflows/tests.yml) runs source tests, small experiments, and installed-wheel tests on Python 3.10 and 3.13.

The catalogue below describes each historical project's proposed role in the central library; it does not imply that its current implementation is ready to import unchanged.

## Project catalogue

**Core source** means a candidate source for shared environments, distributions, policies, tracking, or experiment tools. **Extension** means a distinct algorithm family, objective, or problem setting that should build on that shared foundation. **Archive** means supporting research material or a duplicate implementation, with any unique examples retained separately.

| Project | Proposed role | Main contribution and migration decision |
| --- | --- | --- |
| [Sub-Sampling-Dueling-Algorithms-Neurips20](Context/Sub-Sampling-Dueling-Algorithms-Neurips20/README.md) | Core source | Focused SDA implementation: WR/RB/LB/IB/LDS variants, BESA, SSMC, bootstrap baselines, and frequentist/Bayesian experiments. Main reference for the original subsampling family. |
| [the_ultimate_npts](Context/the_ultimate_npts/README.md) | Core source | Broad stochastic-bandit library, NPTS, BDS/QDS/RDS, empirical information-divergence methods, robustness and misspecification experiments. Main reference for Dirichlet sampling. |
| [mab](Context/mab/README.md) | Core source + extreme-bandit extension | Shares the mean-reward algorithms of `the_ultimate_npts`, but adds extreme-bandit policies, maxima tracking, and extra distributions. Merge shared code once and retain the extreme extension. |
| [Information_Directed_Sampling](Context/Information_Directed_Sampling/README.md) | Extension: information-directed and structured bandits | IDS/VIDS, knowledge gradient, finite latent-model problems, and linear Gaussian bandits. Retain these distinct capabilities. |
| [LB-SDA](Context/LB-SDA/README.md) | Extension: limited memory and non-stationarity | LB-SDA-LM, SW-LB-SDA, changing environments, sliding windows, discounting, and change detection. Preferred implementation source for this family. |
| [Revenue_guaranteeing_bandits](Context/Revenue_guaranteeing_bandits/README.md) | Extension: revenue constraints | Allocation policies with per-arm revenue guarantees, fairness metrics, and constrained comparators. Uses a separate policy/environment API. |
| [cvar_bandits](Context/cvar_bandits/README.md) | Extension: risk-averse CVaR bandits | CVaR Thompson/Dirichlet sampling, CVaR-UCB baselines, CVaR regret, and tailored reward distributions. Implementation source for the risk extension. |
| [unified_MED_TS](Context/unified_MED_TS/README.md) | Extension: randomized MED/TS methods | Generic and distribution-specific MED, TS/NPTS variants, moment-constrained methods, and stochastic gradient bandit experiments. Retain the unique methods and examples. |
| [unifying-npts](Context/unifying-npts/README.md) | Extension: information-divergence and moment constraints | Explicit bounded/moment-constrained `K_inf` solvers, MED, constrained Dirichlet sampling, and KL-UCB prototypes. Compare with `unified_MED_TS` before choosing implementations. |
| [bandits_xp](Context/bandits_xp/README.md) | Archive: subsampling prototypes | Overlaps with the NeurIPS SDA repository, with extra exploratory samplers and regret-quantile notebooks. Extract unique material before retiring the duplicate library. |
| [lbsda_project](Context/lbsda_project/README.md) | Archive: duplicate LB-SDA implementation | Its four main Python modules are byte-for-byte identical to `LB-SDA`. Retain additional diagnostic notebooks and paper references. |
| [cvar_npts_v2](Context/cvar_npts_v2/README.md) | Archive: CVaR extension reference | Paper sources, algorithm descriptions, figures, and CSV tables; no Python implementation in the checked-out tree. |
| [xtrembandits](Context/xtrembandits/README.md) | Archive: extreme-bandit extension reference | Paper sources for QoMax methods, proofs, and figures; implementation is found in `mab/Extreme.py`. No Python implementation in this tree. |

## What is shared, and what differs

Most implementations repeat a template consisting of `GenericMAB`, `arms.py`, `tracker.py`, distribution-specific `*MAB.py` classes, and experiment/plotting helpers. Algorithms live as methods on the environment, and many contain their own full simulation loop. This couples policy decisions, reward generation, state, and evaluation.

There are concrete opportunities to consolidate:

- `LB-SDA/{MAB,arms,tracker,utils}.py` and `lbsda_project/Code/` contain identical versions of all four modules.
- `mab/MAB.py` and `the_ultimate_npts/code/MAB/MAB.py` differ only in imports. Fourteen distribution-wrapper files are also identical. Their arm distributions and trackers have meaningful differences, including extreme-reward support, so those files require comparison before merging.
- The original SDA code, `bandits_xp`, and `cvar_bandits` share much infrastructure, while adding different samplers or objectives.
- `unifying-npts` and `unified_MED_TS` explore the same general randomized-algorithm framework, but contain different solvers and policy variants.

The template does not cover everything. Linear and finite latent-model IDS problems have their own structures. Revenue-guaranteeing policies already expose `play()` and `update()` and can return allocation vectors rather than a single arm.

## Central structure and next extensions

The implemented structure separates policy mechanisms from statistical assumptions. Specialized objectives and structured problems will receive their own interfaces when migrated:

```text
src/mab_library/
    distributions/       # Reward laws, support, moments, explicit random generators
    environments/        # Stationary independent-arm problems
    components/          # Confidence, posteriors, divergences, anchors, constraints
    policies/
        confidence/      # UCB, KL-UCB, MOSS, Bayes-UCB, tuned/robust variants
        sampling/
            thompson/    # Conjugate TS, TS*, binarized TS
            dirichlet/   # NPTS, NPTS*, BDS/QDS/RDS, constrained variants
            resampling/  # Bootstrap TS, PHE, ReBoot
        divergence/      # IMED, MED, empirical and moment variants
        subsampling/     # SDA, BESA, SSMC
        policy_gradient/ # SGB, scheduled SGB, SAMBA
        exploration/     # Random and explore-then-commit
    state/               # Actual observed counts, sums, optional histories
    evaluation/          # Stationary mean pseudo-regret
    simulation/          # Execution, random streams, repetitions, result storage
    configuration.py     # Public constructors from JSON-compatible recipes
examples/                # Small demonstrations and selected notebooks
experiments/             # Paper-specific configurations and input-data references
tests/
docs/                    # Architecture, algorithm assumptions, source mapping
tools/                   # Reference-fixture generation and maintenance scripts
data/                    # Documented experiment inputs
outputs/                 # Ignored generated results and figures
Context/                 # Original research snapshots and provenance
```

The current policy interface selects one arm and receives its observed reward. True means stay available to evaluators. Future interfaces will account explicitly for allocations, SDA rounds with multiple pulls, and extreme-bandit batches: the experiment budget must count reward samples, not just policy calls.

Keep policy state separate from experiment logs so future limited-memory methods can limit their storage. Use explicit random generators and reproducible seeds for each run. Plotting and notebook tools remain outside runtime dependencies; optimization solvers remain optional.

## Migration order

1. Record algorithm variants, defaults, parameter conventions, source attribution, and small reference experiments. Similar names do not establish equivalent behavior.
2. Extract shared distributions, environments, state, simulation, and simple baselines from the core candidates. Establish meaningful checks for sampling, budgets, regret, and reproducibility.
3. The stationary SDA, Dirichlet, MED/TS and gradient families are now migrated, with frozen comparisons and documented corrections.
4. Add limited-memory/non-stationary, CVaR, extreme, IDS/knowledge-gradient, structured and revenue extensions through appropriate interfaces. Keep their objectives and comparators explicit.
5. Convert useful notebook logic into library functions and reproducible example configurations. Replace duplicate experiment and plotting helpers with shared tools.
6. Package the library, document its public API, and add installation and CI checks. Retain the source-to-module mapping for every migrated family.

## Material to keep outside the package

Exclude saved experiment outputs, generated figures, paper PDFs, LaTeX build products, caches, and duplicate library copies from the installed package. Keep paper references and useful notebooks discoverable through this catalogue. Separate input datasets from generated results: the DSSAT sample pickles in `the_ultimate_npts/code/` and the CVaR reference cache are inputs to existing workflows, so they need explicit replacements or data locations before those workflows can be reproduced without them.

The first candidates to omit as independent code sources are `cvar_npts_v2`, `xtrembandits`, and the duplicated modules in `lbsda_project`. Treat `bandits_xp` as a source of unique experiments and prototypes rather than another complete library. These are migration recommendations; the original snapshots remain here.

## Status of this inventory

The historical catalogue is based on inspection of Python source, notebook source cells, local paper sources, imports, and file comparisons. The new central package has its own tests and runnable example. Historical research experiments and test suites have not been executed. Existing license and attribution files remain with their projects, and the source mapping for the new slice is recorded in [docs/migration.md](docs/migration.md).
