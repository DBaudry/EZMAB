# Validation and release work

EZ MAB 0.2.0 provides 101 public concrete policy classes across seven settings.
The [policy catalog](policies/README.md) records assumptions, variants and links
to the [bibliography](references.md). Optional behavior is expressed through
explicit components and parameters.

Installation, documentation generation, examples, configured experiments and
tests use only the repository and declared dependencies. Test fixtures include
all reward inputs, seeds and expected actions or allocations. Optional CVXPY
checks require the `optimization` extra.

## Checks completed

| Check | Result |
| --- | --- |
| Python 3.10, NumPy 1.26.3, source | 1,180 tests passed |
| Python 3.10, NumPy 2.2.6, source | 1,180 tests passed |
| Installed wheel tested using the source distribution's tests | 1,180 tests passed |
| Frozen regression cases | 170 stationary action/reward cases and two allocation cases retained |
| Independent revenue checks | 600 BanditQ updates and 800 covering-game updates |
| Policy catalog | Every public policy has a reference record and import checks |
| Examples and comparison drivers | Small pull budgets exercise standard and extended objectives |
| Distribution contents | Runtime modules, type marker and required license notices; tests/docs/recipes included in the source distribution |

Tests cover exact pull budgets, partial queues, one-arm cases, resets, independent
random streams, posterior updates, CVaR fractional atoms, suffix maxima, forgetting,
change detection, IDS allocation, posterior moments, finite-model information,
linear parameter sharing, revenue metrics, solver optimality, JSON recipes and
saved result replay. Documentation checks validate local links and generated
policy entries.

## Representative comparisons

The standard comparison budget is 2,000 pulls × 80 independent repetitions.
[Extension results](validation/extension-summary.json) summarize seven example
configurations: CVaRNPTS, QoMaxSDA, sliding-window TS, Gaussian VIDS, linear TS,
finite-model IDS and BanditQ. The [revenue guide](revenue-paper-audit.md) explains
its separate [comparison results](validation/revenue-paper-audit.json).

Reports include software versions and implementation hashes. Experiment drivers
write full trajectories and parameters into a new output directory chosen by
the caller. Tests use short runs; longer comparisons assess finite-budget
behavior rather than reproducing every paper figure.

Revenue target shortfalls remain an application concern. In the first saved
revenue example, BanditQ has mean realized shortfall about 85 against a 100-unit
first-arm target. The default LagrangeBwK reduces expected shortfall on a problem
requiring 60% first-arm allocation, but still misses that requirement at this
budget. Evaluate application-specific tolerances alongside reward. Extreme
rewards also need suitable uncertainty reporting when their variance is infinite.

## Before publishing a release

1. Review model assumptions and implementation variants for the policies selected
   for deployment, including support bounds, Pareto tails, IDS integration, KG*
   approximations and revenue target feasibility.
2. Confirm CI on Python 3.10/3.13 and NumPy 1/2, including isolated-wheel tests.
   Only Python 3.10 is available in the local validation environment.
3. Settle the project-wide license and review the included third-party notices.
   Paper attribution and code licensing are maintained separately.
4. Review the public constructor and metric API, document a versioning policy,
   add a changelog, and automate tagged source/wheel builds before publishing.
5. Profile intended workloads. Stored histories, covariance solves, posterior
   sampling and convex optimization have different memory and runtime costs;
   the validation budget is not a scaling benchmark.
