# A General Recipe for the Analysis of Randomized Multi-Armed Bandit Algorithms

[Bibliography](../../docs/references.md#recipe2023) · [Experiment index](../README.md) · [Explicit settings](config.json)

The default review run uses **100 independent repetitions**, parallel trajectories, and a **2,000-pull cap**. `--paper-budget` restores the original horizons. Changing horizons can change regimes; execution is not a claim that the published conclusions have been reproduced.

```bash
python experiments/randomized_2023/run.py --jobs -1
python experiments/randomized_2023/run.py --paper-budget --runs 100 --jobs -1 --output outputs/randomized_2023-paper
python experiments/randomized_2023/run.py --list
```

Use `--case CASE_ID` to select an experiment, `--horizon N` to change the review cap, `--resume` to reuse completed matching cases, and `--no-plots` to save statistics only. Workers receive explicit independent seeds. Existing mismatched outputs are never overwritten.

## Experiment inventory

Every row identifies its source display. Distribution illustrations and theoretical complexity tables are distinguished from Monte Carlo bandit comparisons. Several source displays can reuse the same trajectories.

| Case | Paper location | Original horizon | Policies |
| --- | --- | ---: | --- |
| `gaussian-1` | Section 6 Figure 1 | 5,000 | TS, TS*, MED |
| `gaussian-2` | Section 6 Figure 1 | 5,000 | TS, TS*, MED |
| `gaussian-3` | Section 6 Figure 1 | 5,000 | TS, TS*, MED |
| `gaussian-4` | Section 6 Figure 1 | 5,000 | TS, TS*, MED |
| `bernoulli-1` | Section 6 Figure 2 | 5,000 | TS, TS*, MED |
| `bernoulli-2` | Section 6 Figure 2 | 5,000 | TS, TS*, MED |
| `bernoulli-3` | Section 6 Figure 2 | 5,000 | TS, TS*, MED |
| `bernoulli-4` | Section 6 Figure 2 | 5,000 | TS, TS*, MED |
| `beta-1` | Section 6 Figure 4 | 5,000 | NPTS, NPTS*, MED |
| `beta-1-runtime` | Section 6 Table 1a | 5,000 | NPTS, NPTS* |
| `beta-2` | Section 6 Figure 4 | 5,000 | NPTS, NPTS*, MED |
| `beta-2-runtime` | Section 6 Table 1b | 5,000 | NPTS, NPTS* |
| `beta-3` | Section 6 Figure 4 | 5,000 | NPTS, NPTS*, MED |
| `beta-3-runtime` | Section 6 Table 1c | 5,000 | NPTS, NPTS* |
| `beta-4` | Section 6 Figure 4 | 5,000 | NPTS, NPTS*, MED |
| `beta-4-runtime` | Section 6 Table 1d | 5,000 | NPTS, NPTS* |
| `h-npts-gaussian` | Section 6 Figure 5 top left | 5,000 | HNPTS, RDS, TS |
| `h-npts-exponential-moment` | Companion experiment: Gaussian h-moment variant | 5,000 | HNPTS, RDS, TS |
| `h-npts-mixture-1` | Section 6 Figures 5–6 | 5,000 | HNPTS, RDS |
| `h-npts-mixture-2` | Section 6 Figures 5–6 | 5,000 | HNPTS, RDS |
| `h-npts-mixture-3` | Section 6 Figures 5–6 | 5,000 | HNPTS, RDS |
| `h-npts-mixture-4` | Section 6 Figures 5–6 | 5,000 | HNPTS, RDS |

## Qualifications and discrepancies

- `beta-1-runtime`: Instrumented per-trajectory times under parallel load; compare relative speed, not published milliseconds.
- `beta-2-runtime`: Instrumented per-trajectory times under parallel load; compare relative speed, not published milliseconds.
- `beta-3-runtime`: Instrumented per-trajectory times under parallel load; compare relative speed, not published milliseconds.
- `beta-4-runtime`: Instrumented per-trajectory times under parallel load; compare relative speed, not published milliseconds.
- `h-npts-exponential-moment`: Additional notebook diagnostic h(x)=exp(x²/8); not a separately numbered paper figure.
- `h-npts-mixture-1`: GM3 uses component order (-3,0,3), as in the supplied notebook. The prose orders these modes differently without reordering weights.
- `h-npts-mixture-2`: GM3 uses component order (-3,0,3), as in the supplied notebook. The prose orders these modes differently without reordering weights.
- `h-npts-mixture-3`: GM3 uses component order (-3,0,3), as in the supplied notebook. The prose orders these modes differently without reordering weights.
- `h-npts-mixture-4`: GM3 uses component order (-3,0,3), as in the supplied notebook. The prose orders these modes differently without reordering weights.

## Saved results

Each case/horizon produces `statistics.npz` and `metadata.json`, plus `curves.svg` when plotting is enabled. Arrays retain pointwise means, sample standard deviations/standard errors, nine trajectory quantiles, final per-run values and all run seeds. Recipe settings, original/effective budgets, software versions and source hashes are recorded. The parent writes a `summary.json` and `REPORT.md` containing execution failures and matched-horizon reference checks. See [the common methodology](../README.md).
