# Does Stochastic Gradient really succeed for bandits?

[Bibliography](../../docs/references.md#sgb2025) · [Experiment index](../README.md) · [Explicit settings](config.json)

The default review run uses **100 independent repetitions**, parallel trajectories, and a **2,000-pull cap**. `--paper-budget` restores the original horizons. Changing horizons can change regimes; execution is not a claim that the published conclusions have been reproduced.

```bash
python experiments/gradient_2025/run.py --jobs -1
python experiments/gradient_2025/run.py --paper-budget --runs 100 --jobs -1 --output outputs/gradient_2025-paper
python experiments/gradient_2025/run.py --list
```

Use `--case CASE_ID` to select an experiment, `--horizon N` to change the review cap, `--resume` to reuse completed matching cases, and `--no-plots` to save statistics only. Workers receive explicit independent seeds. Existing mismatched outputs are never overwritten.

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

- `scheduled-gap-.05`: Figure/notebook schedules use sqrt(log(e+t)/(1+t)) for K=2 and include K in the numerator for K=5. The appendix bullet formula includes K for all cases; both two-arm conventions are shown explicitly.
- `scheduled-gap-.5`: Figure/notebook schedules use sqrt(log(e+t)/(1+t)) for K=2 and include K in the numerator for K=5. The appendix bullet formula includes K for all cases; both two-arm conventions are shown explicitly.
- `scheduled-five-arm-gap-.25`: Figure/notebook schedules use sqrt(log(e+t)/(1+t)) for K=2 and include K in the numerator for K=5. The appendix bullet formula includes K for all cases; both two-arm conventions are shown explicitly.
- `policy-comparison-1`: SAMBA uses alpha=gap/2 per paper prose; a notebook instead divides this value by (1-gap/2).
- `policy-comparison-2`: SAMBA uses alpha=gap/2 per paper prose; a notebook instead divides this value by (1-gap/2).
- `policy-comparison-3`: SAMBA uses alpha=gap/2 per paper prose; a notebook instead divides this value by (1-gap/2).
- `policy-comparison-4`: SAMBA uses alpha=gap/2 per paper prose; a notebook instead divides this value by (1-gap/2).
- `asymptotic-slope-1`: Asymptotic slope checks are untested under a short review horizon; no logarithmic/polynomial regime claim is inferred from a smoke curve.
- `asymptotic-slope-2`: Asymptotic slope checks are untested under a short review horizon; no logarithmic/polynomial regime claim is inferred from a smoke curve.
- `asymptotic-slope-3`: Asymptotic slope checks are untested under a short review horizon; no logarithmic/polynomial regime claim is inferred from a smoke curve.
- `asymptotic-slope-4`: Asymptotic slope checks are untested under a short review horizon; no logarithmic/polynomial regime claim is inferred from a smoke curve.
- `asymptotic-slope-5`: Asymptotic slope checks are untested under a short review horizon; no logarithmic/polynomial regime claim is inferred from a smoke curve.

## Saved results

For the main two cases, saved `failure_sum` is the unscaled sum of
`(1-p_best)**2`; `post_convergence_sum` is the sum of `p_best * (p @ gaps)`.
These are sufficient statistics for the paper's decomposition, before its gap
normalization factors. The endpoint figure shows final regret distributions;
the assessment additionally compares the two-arm Figure 1 failure fraction at
T=20,000 when that full-horizon run is available. A 100-run sample cannot estimate
the smallest published failure probabilities precisely.

Each case/horizon produces `statistics.npz` and `metadata.json`, plus `curves.svg` when plotting is enabled. Arrays retain pointwise means, sample standard deviations/standard errors, nine trajectory quantiles, final per-run values and all run seeds. Recipe settings, original/effective budgets, software versions and source hashes are recorded. The parent writes a `summary.json` and `REPORT.md` containing execution failures and matched-horizon reference checks. See [the common methodology](../README.md).
