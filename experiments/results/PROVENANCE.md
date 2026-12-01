# Result provenance

These artifacts accompany the nine [paper suites](../README.md). Each stochastic
policy batch contains exactly 100 independently seeded trajectories. Deterministic
probability-quadrature figures are identified separately and are not counted as
independent trajectories in the assessment.

## Inputs and numerical code

The library implementation was committed in `a729fb1`; the finalized runners,
checkpoint support and crop conventions are in `b7fa440`. Every run records
software versions, the library implementation SHA-256, its compact input recipe,
a runner-source hash and a numerical-computation hash. The default numerical hash
is `6b61fa2de272ad702fca96e2f772d745da61840391175788fc509a80b04f1096`.
Crop-data and forced-batch variants additionally hash their preparation helpers
and relevant numeric inputs. Reporting changes do not change this numerical hash.

The original crop sample and the transformed crop sample are bundled as separate
lossless empirical laws in [data](../data/README.md). The original sample matches
all seven printed means and all 21 printed CVaRs after rounding. No external
repository, pickle loader or network access is required to rerun these suites.

## Seeds and parallel execution

A case/horizon seed derives from seed 42, the case identifier and the horizon.
The repetition engine then produces one recorded seed per independent trajectory.
Reward, decision and random-instance streams are separate. Policy batches share
trajectory seeds and random instances, allowing paired comparisons; this does not
promise identical arm-specific reward tapes. Worker counts and policy scheduling
do not change the recorded trajectory seeds.

Each policy's execution metadata records its executor and worker count. Several
paper suites ran concurrently, so wall-time curves include varying background
load and instrumentation. They are observations rather than reproductions of
published timing benchmarks.

## Recovery and explicitly recorded reuse

Runs were checkpointed after each complete policy batch. Interrupted batches were
restarted from their recorded seeds; completed batches were reused only after
checking inputs, numerical computation, software and archive integrity. Early
checkpoints received numerical hashes only after comparison with the committed
`a729fb1` computation. `verified_simulation_revision` records that verification.
The [checkpoint implementation](../checkpoint.py) describes those checks.

Two recipe refinements reused completed numeric batches and record the original
fingerprint in each affected policy's `reused_from` field:

- The first Fast-paper Bernoulli comparison was reduced to the six baselines
  used by its companion script. The closed-form Bernoulli IMED and KL-UCB entries
  cover their combined empirical/parametric labels. All six retained batches are
  unchanged. Empirical solvers and closed forms can resolve floating-point ties
  differently; no bitwise equivalence of their traces is asserted.
- Crop cases retain the completed unclipped CVaR-UCB batch under its explicit
  diagnostic label. The primary CVaR-UCB algorithm clips the CDF band at zero;
  that algorithm was added as a fourth policy and run with the same paired seeds.
  U-UCB and B-CVTS batches were retained unchanged. The unclipped result remains
  available, including the full-horizon discrepancy that motivated the check.

Neither refinement selects runs by their realized performance or adds duplicate
trajectories to an uncertainty calculation. The archive SHA-256 checksums cover
the final numeric files. Report and plot regeneration leaves those files intact.

## Statistical interpretation

The independent trajectory is the unit for standard deviations, standard errors,
paired comparisons and resampling. Pointwise trajectory quantiles describe path
variation; they are not confidence intervals for a Monte Carlo mean. Bootstrap
intervals for nonlinear revenue and Extreme statistics resample whole trajectories.

Published-table checks require the stated checkpoint and setting. Their
three-combined-SE tolerance includes printed rounding and is descriptive: it is
not an equivalence test or a multiple-comparison guarantee. Missing published
uncertainty is reported explicitly. At 100 repetitions, rare high-regret paths,
Extreme tails and 1%/99% quantiles can be poorly measured even when the empirical
standard error is small.

The [assessment](REPORT.md) lists every case and target status. The
[findings](FINDINGS.md) explain discrepancies and remaining limitations. A saved
short trajectory does not establish a paper's asymptotic rate or full-budget result.
