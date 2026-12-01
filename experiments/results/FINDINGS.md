# Findings from the 100-run review

Read the [exhaustive assessment](REPORT.md) alongside these findings. Execution,
agreement at a table checkpoint, and confirmation of an asymptotic result are
separate conclusions. The standard review cap is 2,000 pulls, following the earlier
experiment budget. Eight selected configurations additionally reached their
published 10,000- or 20,000-pull horizons. Two additional full-horizon diagnostics audit an input inconsistency. `--paper-budget` restores every original
budget; most final paper regimes remain unverified here.

## Matched table checks

The numerical assessment uses the stated paper standard deviations and repetition
counts when available, with a descriptive three-combined-SE tolerance plus printed
rounding. It is not an equivalence test or a multiple-comparison guarantee.
[All 387 targets](numerical_checks.csv) retain their comparison status; missing
published uncertainty is explicit.

### CVaR: confidence-band convention identified

For the four-arm crop case at alpha=.2 and T=10,000, the original inputs match all
seven printed means and all 21 printed CVaRs. The primary
[CVaR-UCB Algorithm 1](../../docs/references.md#tamkin2019) clips the shifted CDF at
zero; the available synthetic companion code omits that operation. The library's
default already implements the clipped algorithm. Crop recipes now compare both
conventions explicitly and associate the published target with the primary one.

All values below are cumulative CVaR pseudo-regret in t/ha. The archives use kg/ha.

| Policy | Paper mean (printed SD) | Review mean ± MC SE | Review individual-trajectory SD |
| --- | ---: | ---: | ---: |
| U-UCB | 4867 (11) | 4858.0 ± 5.7 | 57.2 |
| CVaR-UCB, clipped | 1024 (17) | 977.7 ± 15.5 | 155.2 |
| B-CVTS | 202 (10) | 188.7 ± 7.2 | 71.9 |

The three means meet the descriptive tolerance; CVaR-UCB is close to its boundary.
The unclipped CVaR-UCB result is **1390.7 ± 13.9**, substantially farther from the
paper value. Clipping changes regret by **−413.0 ± 19.5 MC SE** under paired seeds.
The poor result was retained as a diagnostic rather than discarded.
[Curves and metadata](cvar_2021/dssat-main-four-alpha-0.2/T10000/metadata.json) record
both settings. The small-alpha mixture's table checkpoints at 1,000, 5,000 and
10,000 also meet the descriptive mean tolerance.

**The crop variance column is not reproduced.** The individual-run standard
deviations above differ substantially from the printed values. The paper's prose
mentions 64 trajectories, whereas captions and figure labels specify 1,040.
Different aggregation or uncertainty conventions are a plausible explanation;
the exact cause is unverified. The assessment preserves the table-caption count
and stated SD labels rather than silently reinterpreting them.

### Two additional discrepancies exposed by prefix checks

A shorter cumulative-regret prefix can expose a problem even when it cannot
confirm a later table value. Two such cases warranted further investigation.

**CVaR Table 12 has an input inconsistency.** The paper's fourth mixture problem
includes `(0,1)`; the companion script replaces that arm with `(.4,.45)`.
Dedicated 100-run B-CVTS checks at the full T=10,000 give:

| Input definition | Mean ± MC SE | Paper target |
| --- | ---: | ---: |
| Paper-described modes | 40.109 ± 1.478 | 21.2 |
| Companion-script modes | 21.564 ± 0.549 | 21.2 |

The companion input reproduces this row within the descriptive tolerance; the
paper-described input does not. This strongly suggests the table reflects the
script's different problem. Both are retained as explicit diagnostics. This check
covers alpha=.5; the other two alpha rows remain unverified at their full budgets.

**Fast-paper beta-50 / KL-UCB is not numerically reproduced.** Its correct-solver
2,000-pull mean is 32.445 ± .146, already above the printed 10,000-pull mean 19.2.
The companion solver's one-sided stopping rule is erroneous: on 1,000 zeros and
1,000 ones at t=2,000, it returns .625 instead of the converged .558293. Its
resulting divergence .032269 exceeds the permitted .006843. The
[deterministic counterexample](fast_nonparametric_2023/diagnostics/confidence-inversion.json)
is regenerated from the code. This concrete implementation difference is a likely
cause of the benchmark discrepancy; the library keeps the converged confidence
solver. Missing published variance and the shorter horizon prevent a formal
matched-horizon mean test here.

### SDA: one unresolved exponential TS entry

At T=20,000, 32 of the 33 final table entries across the selected Bernoulli,
Gaussian, clipped-Gaussian and exponential instances meet the descriptive tolerance.
The exception is **exponential instance 1 / TS**: **34.805 ± 2.043 MC SE** versus
**48.2** in the paper. Its sample SD is **20.43**, compared with the paper's **191.8**.
The archived and library posterior formulas agree: reciprocal Gamma with shape
N and scale 1/sum(rewards), after one initial pull per arm.

A 100-run sample can miss rare long recovery paths, making its empirical SE
optimistic. The large spread difference supports that possibility, but does not
establish the cause. This entry remains unresolved. It should be checked with a
larger, independently seeded diagnostic focused on this policy. The 16 early
Bayesian-table means have no published uncertainty; their values are saved without
claiming a formal agreement test.

### SGB: failure modes remain visible with 100 runs

Both main cases reached T=20,000. In the two-arm case, failure counts are
**0, 0, 2 and 18 / 100** at eta=.05, .1, .2 and .5. Every printed failure fraction
at 5,000, 10,000 and 20,000 lies inside its corresponding review Wilson 95% interval.
The [complete failure table](gradient_2025/two-arm-critical-rate/T20000/failure-table.md)
uses integer pull counts and replays the same stored seeds, verifying final counts
exactly; it adds no independent samples.

Zero observed failures has an upper Wilson limit around 3.7%, so it cannot verify
a published failure probability of .06%. The
[ten-arm histogram](gradient_2025/ten-arm-critical-rate/T20000/endpoint-diagnostics.svg)
shows the success/failure separation qualitatively. The reference markers and
Theorem 1 bound are explicit comparators; the shorter appendix runs do not establish
asymptotic exponents.

## Other paper findings and remaining limits

| Suite | Observation at the review budget | What remains unverified |
| --- | --- | --- |
| Limited memory | SW-LB-SDA has the lowest sample mean regret in all three changing environments: 97.8, 103.1 and 120.2. The stationary limited-memory variant is also exercised. | Change points rescale with the cap, so these are shorter environments. Original 10,000-pull figures and storage/performance tradeoffs need full-budget runs. |
| Dirichlet sampling | All support-bound, misspecification, empirical K-inf and quantile-condition cases execute. Prefix infinities are retained. The quadrature figures are deterministic. | Final regret rankings and asymptotic robustness are not confirmed at 2,000 pulls. The specified Gaussian-mixture variances disagree with the prose's claimed common variance; the manifest preserves the specified modes. |
| Extreme bandits | All eight problem instances run at two independently tuned horizons. All four suffix-storage means agree with the exact harmonic-number expectation within three empirical SEs. | The 50,000-pull proxy/dominance results and 100,000-pull storage display are not reproduced at their final budgets. The extra 100-sample forcing variant is still exploring at the cap; extreme quantiles remain noisy with 100 runs. |
| Randomized algorithms | All Gaussian, Bernoulli, Beta, runtime and transformed-moment comparisons execute, including the additional notebook moment diagnostic. | Original 5,000-pull conclusions and the additional 50,000-pull timing point remain unverified. The GM3 mode-order discrepancy is explicit. |
| Fast nonparametric | All fast, online, discretized, semi-bounded, no-duels and learning-rate cases execute. The qualitative no-duels contrast appears: it improves DSSAT regret (25.0 vs 59.9), but worsens the Bernoulli comparison (111.3 vs 60.3). | Original 10,000-pull tables and runtime claims remain unverified. Highest-mean leader ties, exact confidence inversion and transported FIMED tangents differ from parts of the numerical supplement; these choices are documented in the suite inventory. |
| Revenue constraints | All horizon-dependent settings are rerun for their effective budgets. Per-round and long-term quantities are stored separately; positive parts for long-term quantities follow Monte Carlo averaging. | The original 100,000-pull regret/feasibility curves and deployment-level constraint satisfaction are not established by these short runs. Corrected and published-experiment LagrangeBwK conventions remain separate. |

The [per-paper indexes](README.md) link every case's settings, statistics and figures.
The exhaustive assessment lists all shortened cases, rather than treating a short
successful execution as confirmation of a final paper display.

## Next verification priorities

1. Resolve the CVaR mixture input and crop uncertainty/replication-count conventions, and increase repetitions
   for the single unresolved exponential TS entry.
2. Run selected full-budget risk, nonstationary, Extreme and revenue cases before
   relying on asymptotic rankings or constraint guarantees. Keep the 100-run limit
   if desired, but use enough repetitions for claims about rare failures.
3. Run timing comparisons on an otherwise idle machine with a consistent worker
   allocation. These concurrent, instrumented wall times are not dedicated benchmarks.
4. Review the [release checklist](../../docs/release.md), including model assumptions,
   Python 3.13 CI, the public API and the project-wide license, before publishing a release.

[Provenance](PROVENANCE.md) explains the seeds, checkpoint recovery and explicitly
recorded reuse. No input dataset was substituted and no discrepancy was hidden.
