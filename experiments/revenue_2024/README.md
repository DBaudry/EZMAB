# Multi-armed bandits with guaranteed revenue per arm

[Bibliography](../../docs/references.md#revenue2024) · [Experiment index](../README.md) · [Explicit settings](config.json)

The default review run uses **100 independent repetitions**, parallel trajectories, and a **2,000-pull cap**. `--paper-budget` restores the original horizons. Changing horizons can change regimes; execution is not a claim that the published conclusions have been reproduced.

```bash
python experiments/revenue_2024/run.py --jobs -1
python experiments/revenue_2024/run.py --paper-budget --runs 100 --jobs -1 --output outputs/revenue_2024-paper
python experiments/revenue_2024/run.py --list
```

Use `--case CASE_ID` to select an experiment, `--horizon N` to change the review cap, `--resume` to reuse completed matching cases, and `--no-plots` to save statistics only. Workers receive explicit independent seeds. Existing mismatched outputs are never overwritten.

## Experiment inventory

Every row identifies its source display. Distribution illustrations and theoretical complexity tables are distinguished from Monte Carlo bandit comparisons. Several source displays can reuse the same trajectories.

| Case | Paper location | Original horizon | Policies |
| --- | --- | ---: | --- |
| `sinha-instance` | Section 4.1 Figures 1/3; Appendix C Figure 4 | 100,000 | SGOC, DOC, SPOC, P-SGOC, BanditQ, LagrangeBwK corrected, LagrangeBwK paper experiment |
| `feasibility-0` | Appendix C Figure 2 | 100,000 | SGOC, DOC, SPOC, P-SGOC, BanditQ |
| `feasibility-0.1` | Appendix C Figure 2 | 100,000 | SGOC, DOC, SPOC, P-SGOC, BanditQ |
| `feasibility-0.5` | Appendix C Figure 2 | 100,000 | SGOC, DOC, SPOC, P-SGOC, BanditQ |
| `feasibility-0.9` | Appendix C Figure 2 | 100,000 | SGOC, DOC, SPOC, P-SGOC, BanditQ |

## Qualifications and discrepancies

- `sinha-instance`: Non-anytime policies are rerun for every horizon. Corrected and published-experiment LagrangeBwK conventions are distinguished.
- `feasibility-0`: Nonlinear long-term positive parts are taken AFTER averaging allocations across seeds; uncertainty uses a whole-trajectory bootstrap.
- `feasibility-0.1`: Nonlinear long-term positive parts are taken AFTER averaging allocations across seeds; uncertainty uses a whole-trajectory bootstrap.
- `feasibility-0.5`: Nonlinear long-term positive parts are taken AFTER averaging allocations across seeds; uncertainty uses a whole-trajectory bootstrap.
- `feasibility-0.9`: Nonlinear long-term positive parts are taken AFTER averaging allocations across seeds; uncertainty uses a whole-trajectory bootstrap.

## Saved results

Each case/horizon produces `statistics.npz` and `metadata.json`, plus `curves.svg` when plotting is enabled. Arrays retain pointwise means, sample standard deviations/standard errors, nine trajectory quantiles, final per-run values and all run seeds. Recipe settings, original/effective budgets, software versions and source hashes are recorded. The parent writes a `summary.json` and `REPORT.md` containing execution failures and matched-horizon reference checks. See [the common methodology](../README.md).
