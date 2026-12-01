# Does Stochastic Gradient really succeed for bandits?

[Bibliography](../../docs/references.md#sgb2025) · [Experiment index](../README.md) · [Explicit settings](config.json)

The default review run uses **100 independent repetitions**, parallel trajectories, and a **2,000-pull cap**. `--paper-budget` restores the original horizons. Changing horizons can change regimes; execution is not a claim that the published conclusions have been reproduced.

```bash
python experiments/gradient_2025/run.py --jobs -1
python experiments/gradient_2025/run.py --paper-budget --runs 100 --jobs -1 --output outputs/gradient_2025-paper
python experiments/gradient_2025/run.py --list
```

Use `--case CASE_ID` to select an experiment, `--horizon N` to change the review cap, `--resume` to recover matching completed policies and cases, and `--no-plots` to save statistics only. Workers receive explicit independent seeds. Existing mismatched outputs are never overwritten.

## Experiment inventory

Every row identifies its source display. Distribution illustrations and theoretical complexity tables are distinguished from Monte Carlo bandit comparisons. Several source displays can reuse the same trajectories.

| Case | Paper location | Original horizon | Policies |
| --- | --- | ---: | --- |
| `two-arm-critical-rate` | Section 4 Figure 1 | 20,000 | eta=0.05, eta=0.1, eta=0.2, eta=0.5 |
| `ten-arm-critical-rate` | Section 4 Figure 2 | 20,000 | eta=0.01, eta=0.02, eta=0.05, eta=0.1, eta=0.5 |
| `scheduled-gap-.05` | Appendix G.1 Figures 3–4 | 10,000 | eta=0.05, Horizon tuning, Anytime clip=0.1, Anytime clip=0.5, Paper formula horizon, Paper formula anytime clip=.1 |
| `scheduled-gap-.5` | Appendix G.1 Figures 3–4 | 10,000 | eta=0.5, Horizon tuning, Anytime clip=0.1, Anytime clip=0.5, Paper formula horizon, Paper formula anytime clip=.1 |
| `scheduled-five-arm-gap-.25` | Appendix G.1 Figures 3–4 | 10,000 | eta=0.1, Horizon tuning, Anytime clip=0.1, Anytime clip=0.5 |
| `policy-comparison-1` | Appendix G.2 Figures 5 | 10,000 | SGB, UCB, MED, TS, SAMBA |
| `policy-comparison-2` | Appendix G.2 Figures 5 | 10,000 | SGB, UCB, MED, TS, SAMBA |
| `policy-comparison-3` | Appendix G.2 Figures 6 | 10,000 | SGB, UCB, MED, TS, SAMBA |
| `policy-comparison-4` | Appendix G.2 Figures 6 | 10,000 | SGB, UCB, MED, TS, SAMBA |
| `asymptotic-slope-1` | Appendix G.3 Figures 7 | 100,000 | eta=0.05, eta=0.1, eta=0.2 |
| `asymptotic-slope-2` | Appendix G.3 Figures 8 | 100,000 | eta=0.05, eta=0.1, eta=0.2 |
| `asymptotic-slope-3` | Appendix G.3 Figures 8 | 100,000 | eta=0.025, eta=0.05, eta=0.1 |
| `asymptotic-slope-4` | Appendix G.3 Figures 9 | 100,000 | eta=0.0166667, eta=0.0333333, eta=0.0666667 |
| `asymptotic-slope-5` | Appendix G.3 Figures 9 | 100,000 | eta=0.0166667, eta=0.0333333, eta=0.0666667 |
| `samba-moments-1` | Appendix G.4 Figures 10 | 20,000 | SGB, SAMBA, TS |
| `samba-moments-2` | Appendix G.4 Figures 10 | 20,000 | SGB, SAMBA, TS |
| `samba-moments-3` | Appendix G.4 Figures 11 | 20,000 | SGB, SAMBA, TS |
| `samba-moments-4` | Appendix G.4 Figures 11 | 20,000 | SGB, SAMBA, TS |
| `samba-moments-5` | Appendix G.4 Figures 12 | 20,000 | SGB, SAMBA, TS |
| `bernoulli-versus-rademacher` | Appendix G.5 Figure 13 | 10,000 | Rademacher eta=.08 |
| `bernoulli-versus-rademacher-bernoulli` | Appendix G.5 Figure 13 | 10,000 | Bernoulli eta=.04 |

## Qualifications and discrepancies

- Scheduled two-arm examples include both the figure/notebook convention `sqrt(log(e+t)/(1+t))` and the appendix formula with K in the numerator. The five-arm example includes K in both sources.
- Policy comparisons use `SAMBA(alpha=gap/2)` as in the paper's prose. A notebook instead divides this value by `(1-gap/2)`.
- Asymptotic-slope cases need much longer horizons to assess the claimed logarithmic or polynomial regimes. Review curves alone do not establish those rates.

## Saved results

For the main two cases, saved `failure_sum` is the unscaled sum of
`(1-p_best)**2`; `post_convergence_sum` is the sum of `p_best * (p @ gaps)`.
These are sufficient statistics for the paper's decomposition, before its gap
normalization factors. The endpoint figure shows final regret distributions;
the assessment additionally compares the two-arm Figure 1 failure fraction at
T=20,000 when that full-horizon run is available. A 100-run sample cannot estimate
the smallest published failure probabilities precisely.

For the two main cases, `endpoint-diagnostics.svg` includes the mean and dashed
10–90% trajectory quantiles on a linear time axis. The two-arm plot adds the
explicit Theorem 1 bound for the smallest learning rate. The ten-arm histogram
adds the paper's inverse-learning-rate reference markers, calibrated from the
smallest-rate mean. Histograms use normalized empirical densities. These markers
are visual comparators rather than estimated asymptotic rates.

After the full two-arm T=20,000 case has completed, reproduce all three rows of
the Figure 1 failure table with:

```bash
python experiments/sgb_failure_table.py experiments/results --jobs -1
```

This replays the same stored seeds at T=5,000, 10,000 and 20,000, verifies the
final arm counts exactly, and saves `failure-table.npz`, JSON and Markdown.
It adds no independent samples. Integer pull counts avoid rounding errors at
the paper's regret threshold.

Each case/horizon produces `statistics.npz` and `metadata.json`, plus `curves.svg` when plotting is enabled. Arrays retain pointwise means, sample standard deviations/standard errors, nine trajectory quantiles, final per-run values and all run seeds. Recipe settings, original/effective budgets, software versions and source hashes are recorded. The parent writes a `summary.json` and `REPORT.md` containing execution failures and matched-horizon reference checks. See [the common methodology](../README.md).

[Saved review results](../results/gradient_2025/REPORT.md) · [Cross-paper findings](../results/FINDINGS.md)
