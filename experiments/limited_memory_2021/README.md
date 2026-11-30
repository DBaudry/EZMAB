# On Limited-Memory Subsampling Strategies for Bandits

[Bibliography](../../docs/references.md#limited2021) · [Experiment index](../README.md) · [Explicit settings](config.json)

The default review run uses **100 independent repetitions**, parallel trajectories, and a **2,000-pull cap**. `--paper-budget` restores the original horizons. Changing horizons can change regimes; execution is not a claim that the published conclusions have been reproduced.

```bash
python experiments/limited_memory_2021/run.py --jobs -1
python experiments/limited_memory_2021/run.py --paper-budget --runs 100 --jobs -1 --output outputs/limited_memory_2021-paper
python experiments/limited_memory_2021/run.py --list
```

Use `--case CASE_ID` to select an experiment, `--horizon N` to change the review cap, `--resume` to reuse completed matching cases, and `--no-plots` to save statistics only. Workers receive explicit independent seeds. Existing mismatched outputs are never overwritten.

## Experiment inventory

Every row identifies its source display. Distribution illustrations and theoretical complexity tables are distinguished from Monte Carlo bandit comparisons. Several source displays can reuse the same trajectories.

| Case | Paper location | Original horizon | Policies |
| --- | --- | ---: | --- |
| `stationary-memory` | Section 5 Figure 3; Table 1 storage discussion | 10,000 | LB-SDA, LB-SDA-LM, TS, kl-UCB |
| `bernoulli-changes` | Section 5 Figures 2/4 | 10,000 | SW-LB-SDA, SlidingWindowThompsonSampling, DiscountedThompsonSampling, SlidingWindowKLUCB, DiscountedKLUCB, CUSUMUCB, MonitoredUCB, EXP3S |
| `gaussian-changing-means` | Section 5 Figures 2/5 | 10,000 | SW-LB-SDA, SlidingWindowThompsonSampling, DiscountedThompsonSampling, SlidingWindowUCB, DiscountedUCB, UCB |
| `gaussian-changing-variance` | Section 5 Figures 2/6 | 10,000 | SW-LB-SDA, SlidingWindowThompsonSampling, DiscountedThompsonSampling, SlidingWindowUCB, DiscountedUCB, UCB |

## Qualifications and discrepancies

- `bernoulli-changes`: Change-point fractions rescale only in review mode. Paper text gives last sigma=.25; one notebook uses .5. This manifest follows the paper.
- `gaussian-changing-means`: Change-point fractions rescale only in review mode. Paper text gives last sigma=.25; one notebook uses .5. This manifest follows the paper.
- `gaussian-changing-variance`: Change-point fractions rescale only in review mode. Paper text gives last sigma=.25; one notebook uses .5. This manifest follows the paper.

## Saved results

Each case/horizon produces `statistics.npz` and `metadata.json`, plus `curves.svg` when plotting is enabled. Arrays retain pointwise means, sample standard deviations/standard errors, nine trajectory quantiles, final per-run values and all run seeds. Recipe settings, original/effective budgets, software versions and source hashes are recorded. The parent writes a `summary.json` and `REPORT.md` containing execution failures and matched-horizon reference checks. See [the common methodology](../README.md).
