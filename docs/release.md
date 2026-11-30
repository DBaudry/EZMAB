# Validation and release work

This is the 0.2.0 migration candidate. All historical executable policy families
are represented; the source inventory covers 357 entry points across eleven local
repositories and the external SGB checkout. The public catalogue has 101 concrete
policy classes, with additional behavior expressed through explicit components
and parameters. The original snapshots remain local and unchanged.

The subsequent [revenue paper audit](revenue-paper-audit.md) compares BanditQ
against the author's MATLAB equations and corrects the LagrangeBwK covering
adaptation. Its [comparison results](validation/revenue-paper-audit.json) use the
same 2,000-pull, 80-seed budget and preserve the original implementation as an
explicit archived variant.

The [policy attribution catalog](policies/README.md) now indexes all 101 policies
across seven settings and 56 references. Each setting has its own README, with
separate source roles and explicit historical variants. Model-specific TS entries
distinguish known variance and prior assumptions. Honda–Takemura's unknown-variance
Gaussian analysis is related work; that posterior is not currently implemented.

Canonical packages follow setting then family (`mab.optimism`,
`nonstationary.optimism`, `risk.sampling`, etc.). Previous imports reexport the
same class objects. A structural comparison against the preceding commit found
no changes to any of the 120 policy/helper class and function bodies, apart from
import paths. All 170 stationary reference traces remain frozen.

## Checks completed

| Check | Result |
| --- | --- |
| Python 3.10, NumPy 1.26.3, source | 1,539 tests passed |
| Python 3.10, NumPy 2.2.6, source | 1,539 tests passed |
| Installed wheel, NumPy 1.26.3, outside checkout | 1,539 tests passed |
| Installed wheel, NumPy 2.2.6, outside checkout | 1,539 tests passed |
| Historical references | All 170 stationary traces retained; two allocation traces added |
| Revenue paper references | 600 BanditQ updates against author equations; 800 covering-game updates against Slivkins' equations |
| Attribution and import compatibility | All 101 policies catalogued; canonical/previous imports agree; generated READMEs/BibTeX current; local documentation links resolve |
| Public policies | Every one of the 101 concrete classes executes with a compatible reward/model configuration |
| Source coverage audit | 357 mapped entry points; no unmapped methods, parse failures or additional notebook policy classes |
| Small comparison drivers | Subsampling, stationary families, and all 45 extension configurations |
| Wheel contents | All 149 Python modules match source; upstream BSD/MIT notices included; Context, tests and outputs excluded |
| Source distribution contents | All 149 runtime modules, complete fixtures/docs/recipes/tools, setting READMEs and BibTeX; Context/outputs excluded |
| Local archive integrity | All 1,787 non-Git Context files match the initial SHA256 snapshot |

Tests cover exact pull budgets, partial queues, one-arm cases, resets, independent
random streams, posterior updates, CVaR fractional atoms and endpoints, negative
maxima, suffix-maximum queries, global-window expiration, discounting, detection,
IDS mixture optimality against dense searches, analytic posterior moments, exact
finite-model mutual information, tiny-prior underflow, linear posterior sharing,
allocation simplex conditions, revenue references, recipes and saved result replay.
The large comparison inputs are deliberately modest: 2,000 pulls × 80 repetitions.

The extended implementations intentionally fix several archived errors, so they
are not all byte-for-byte action-trace replicas. Existing stationary reference
fixtures remain frozen. New extensions are checked against independent analytic
cases and mathematical invariants, plus configured experiments. See
[coverage and corrections](policy_coverage.md) and [assumptions](extensions.md).

## Representative comparisons

The extension driver runs seven representative configurations at the standard
budget: CVaRNPTS, QoMaxSDA, sliding-window Bernoulli TS, Gaussian VIDS, linear TS,
finite-model IDS and BanditQ. Full numeric trajectories, independent seeds,
standard errors, recipes and source hashes are saved locally under
`outputs/extensions-final-validation/`, which is intentionally ignored by Git.
The [checked-in summary](validation/extension-summary.json) records the source
hash, software versions and final metrics. A median/quantile summary is included
for extreme rewards; sample standard errors for the shape-1.5 Pareto scenario are
descriptive because its reward variance is infinite.

The revenue run is a concrete release concern: BanditQ receives about **15.0**
units on the first arm against a **100**-unit target, a mean shortfall of about
**85.0** at this budget. Its signed reward gap is negative because it allocates
more pulls to the more profitable arm. Two historical frozen allocation traces
verify BanditQ and the archived LagrangeBwK variant against the old equations.
The subsequent independent author-code comparison finds no BanditQ update error;
its shortfall remains. Correcting LagrangeBwK reduces expected first-arm
shortfall from about **41.1 to 28.2** on a separate problem requiring 60% allocation
to that arm. The corrections improve that case but do not eliminate its shortfall,
and the comparison does not show uniform improvement on every metric. Set and
test an application-specific constraint tolerance before deployment.

These runs validate execution and evaluation. They do not establish that one
method is uniformly better, reproduce every paper figure, or prove revenue
constraints over every finite horizon. Heavy-tailed maxima in particular need
careful uncertainty reporting.

## Before publishing a release

1. Review the documented corrections and model assumptions, especially lower-tail
   CVaR, Pareto-tail confidence, IDS quadrature/Monte Carlo approximations, KG*
   approximations, source SSMC shortcuts, and revenue target feasibility/finite-horizon shortfall. Add small
   independently reproduced paper cases for the methods selected for publication.
2. Confirm GitHub CI is green after this push, including Python 3.13 and its
   current NumPy/SciPy resolution. Only Python 3.10 was available locally. CI runs
   source and isolated-wheel tests plus all comparison smoke drivers. Private
   Actions results are not available through the current unauthenticated API.
3. Settle the project-wide license and review the new paper attribution catalog. Upstream BSD notices
   are included; the revenue source still names its copyright holder `TBD`.
   No blanket license has been assigned to all historical sources. Paper citations
   and code licensing are tracked separately.
4. Review the public constructor/metric API and document a versioning policy.
   Add a changelog and a tagged-release workflow to rebuild/check the sdist and wheel,
   then use a test package index before publishing to the intended registry.
5. Profile policies at the actual intended workload. Empirical/Dirichlet histories,
   dense linear covariance solves, posterior sampling and optional convex solvers
   have different costs. Choose supported defaults from measurements; the current
   2,000-pull validation budget is not a scaling benchmark.

Historical datasets, research notebooks, paper PDFs and generated experiment
outputs remain outside the distributable library. Movie-feature matrices and
empirical reward samples are explicit user/experiment inputs.
