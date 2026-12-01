# From Optimality to Robustness: Adaptive Re-Sampling Strategies in Stochastic Bandits

[Bibliography](../../docs/references.md#dirichlet2021) · [Experiment index](../README.md) · [Explicit settings](config.json)

The default review run uses **100 independent repetitions**, parallel trajectories, and a **2,000-pull cap**. `--paper-budget` restores the original horizons. Changing horizons can change regimes; execution is not a claim that the published conclusions have been reproduced.

```bash
python experiments/dirichlet_2021/run.py --jobs -1
python experiments/dirichlet_2021/run.py --paper-budget --runs 100 --jobs -1 --output outputs/dirichlet_2021-paper
python experiments/dirichlet_2021/run.py --list
```

Use `--case CASE_ID` to select an experiment, `--horizon N` to change the review cap, `--resume` to recover matching completed policies and cases, and `--no-plots` to save statistics only. Workers receive explicit independent seeds. Existing mismatched outputs are never overwritten.

## Experiment inventory

Every row identifies its source display. Distribution illustrations and theoretical complexity tables are distinguished from Monte Carlo bandit comparisons. Several source displays can reuse the same trajectories.

| Case | Paper location | Original horizon | Policies |
| --- | --- | ---: | --- |
| `dssat-support-bounds` | Section 4 Figures 1–2; Appendix F.2 Figure 5–6 / Table 3 | 10,000 | UCB, Binarized TS, IMED, NPTS, UCB conservative, Binarized TS conservative, IMED conservative, NPTS conservative, BDS, RDS, QDS, RBSDA |
| `gaussian-mixture` | Appendix F.3 Figure 7 | 10,000 | RDS, QDS, KLUCB, IMED, GaussianThompsonSampling, RBSDA |
| `bds-sensitivity` | Appendix F.4 Figure 8 | 10,000 | rho=0.1, rho=1, rho=2, rho=4, rho=9.49122, rho=50 |
| `light-tail-robustness` | Appendix F.5 Figure 9 | 50,000 | Misspecified UCB, RDS log^0.5, R-UCB log^0.5, RDS log^1, R-UCB log^1, RDS log^2, R-UCB log^2 |
| `empirical-kinf-gaussian` | Appendix F.6 Figures 10–12 | 1,000,000 | K-inf diagnostic |
| `empirical-kinf-exponential` | Appendix F.6 Figures 10–12 | 1,000,000 | K-inf diagnostic |
| `empirical-kinf-bernoulli` | Appendix F.6 Figures 10–12 | 1,000,000 | K-inf diagnostic |
| `quantile-condition-gaussian` | Appendix E Figures 3–4 | deterministic grid | Quantile condition |
| `quantile-condition-exponential` | Appendix E Figures 3–4 | deterministic grid | Quantile condition |

## Qualifications and discrepancies

- `dssat-support-bounds`: Lossless empirical law from the available DSSAT samples; bound is ceil(max/100)*100 = 9300, as in the supplied script.
- `gaussian-mixture`: The supplied text says both total variances equal .5², but the specified mixture variances are 0.89 and 1.0584. Retain the specified modes and explicitly misspecified Gaussian proxy .25.
- `empirical-kinf-gaussian`: Independent prefix samples; compare empirical support bound to model K-inf. Inf values, if any, are retained, never silently dropped.
- `empirical-kinf-exponential`: Independent prefix samples; compare empirical support bound to model K-inf. Inf values, if any, are retained, never silently dropped.
- `empirical-kinf-bernoulli`: Independent prefix samples; compare empirical support bound to model K-inf. Inf values, if any, are retained, never silently dropped.

The quantile-condition cases are deterministic quadrature; their internal 2,000 grid budget is not a published time horizon. Empirical K-inf Figures 10–11 use 1,000 published replications at n=100, 1,000 and 10,000. The review uses 100 and retains those checkpoints when within budget. The exponential model divergence uses mean parameters; a companion plotting helper reverses that convention.

The robustness case follows Figure 9 (T=50,000, standard deviations 1 and 3); one companion script instead uses standard deviation 2 for the first arm.

## Saved results

Each case/horizon produces `statistics.npz` and `metadata.json`, plus `curves.svg` when plotting is enabled. Arrays retain pointwise means, sample standard deviations/standard errors, nine trajectory quantiles, final per-run values and all run seeds. Recipe settings, original/effective budgets, software versions and source hashes are recorded. The parent writes a `summary.json` and `REPORT.md` containing execution failures and matched-horizon reference checks. See [the common methodology](../README.md).

[Saved review results](../results/dirichlet_2021/REPORT.md) · [Cross-paper findings](../results/FINDINGS.md)
