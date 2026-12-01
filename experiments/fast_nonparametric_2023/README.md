# Fast Asymptotically Optimal Algorithms for Non-Parametric Stochastic Bandits

[Bibliography](../../docs/references.md#fast2023) · [Experiment index](../README.md) · [Explicit settings](config.json)

The default review run uses **100 independent repetitions**, parallel trajectories, and a **2,000-pull cap**. `--paper-budget` restores the original horizons. Changing horizons can change regimes; execution is not a claim that the published conclusions have been reproduced.

```bash
python experiments/fast_nonparametric_2023/run.py --jobs -1
python experiments/fast_nonparametric_2023/run.py --paper-budget --runs 100 --jobs -1 --output outputs/fast_nonparametric_2023-paper
python experiments/fast_nonparametric_2023/run.py --list
```

Use `--case CASE_ID` to select an experiment, `--horizon N` to change the review cap, `--resume` to recover matching completed policies and cases, and `--no-plots` to save statistics only. Workers receive explicit independent seeds. Existing mismatched outputs are never overwritten.

## Experiment inventory

Every row identifies its source display. Distribution illustrations and theoretical complexity tables are distinguished from Monte Carlo bandit comparisons. Several source displays can reuse the same trajectories.

| Case | Paper location | Original horizon | Policies |
| --- | --- | ---: | --- |
| `dssat` | Section 4 / Appendix F Figures 1–2/5–6, Tables 1/4–5 | 10,000 | UCB, NPTS, IMED, IMED-kl, OIMED, FIMED, kl-UCB, KL-UCB |
| `bernoulli-center` | Section 4 / Appendix F Figure 3 | 10,000 | UCB, NPTS, IMED / IMED-kl, OIMED, FIMED, kl-UCB / KL-UCB |
| `bernoulli-high` | Section 4 / Appendix F Figure 11 / Table 6 | 10,000 | UCB, NPTS, IMED / IMED-kl, OIMED, FIMED, kl-UCB / KL-UCB |
| `bernoulli-low` | Section 4 / Appendix F Figure 12 / Table 7 | 10,000 | UCB, NPTS, IMED / IMED-kl, OIMED, FIMED, kl-UCB / KL-UCB |
| `beta-5` | Section 4 / Appendix F Figures 13–14 / Table 8 | 10,000 | UCB, NPTS, IMED, IMED-kl, OIMED, FIMED, kl-UCB, KL-UCB |
| `beta-50` | Section 4 / Appendix F Figures 15–16 / Table 9 | 10,000 | UCB, NPTS, IMED, IMED-kl, OIMED, FIMED, kl-UCB, KL-UCB |
| `dssat-no-duels` | Section 4 Figure 4 | 10,000 | OIMED, OIMED no duels |
| `bernoulli-center-no-duels` | Section 4 Figure 4 | 10,000 | OIMED, OIMED no duels |
| `dssat-med-comparison` | Appendix F.4 Figures 17–19 / Tables 10–12 | 10,000 | IMED, MED, FIMED, FMED, OIMED, OMED |
| `dssat-learning-rates` | Appendix F.5 Figures 20–22 | 10,000 | OIMED r=0.01, OIMED r=0.05, OIMED r=0.1, OIMED r=0.5, OIMED r=1, OIMED r=5, OIMED r=10, OIMED r=50, OIMED r=100 |
| `bernoulli-center-med-comparison` | Appendix F.4 Figures 17–19 / Tables 10–12 | 10,000 | IMED, MED, FIMED, FMED, OIMED, OMED |
| `bernoulli-center-learning-rates` | Appendix F.5 Figures 20–22 | 10,000 | OIMED r=0.01, OIMED r=0.05, OIMED r=0.1, OIMED r=0.5, OIMED r=1, OIMED r=5, OIMED r=10, OIMED r=50, OIMED r=100 |
| `beta-5-med-comparison` | Appendix F.4 Figures 17–19 / Tables 10–12 | 10,000 | IMED, MED, FIMED, FMED, OIMED, OMED |
| `beta-5-learning-rates` | Appendix F.5 Figures 20–22 | 10,000 | OIMED r=0.01, OIMED r=0.05, OIMED r=0.1, OIMED r=0.5, OIMED r=1, OIMED r=5, OIMED r=10, OIMED r=50, OIMED r=100 |
| `negative-exponential` | Appendix F.3.1 Figure 7 | 10,000 | IMED, FIMED, OIMED |
| `truncated-gaussian-bounded` | Appendix F.3.1 Figure 8 | 10,000 | IMED, FIMED, OIMED |
| `truncated-gaussian-semi` | Appendix F.3.1 Figure 9 | 10,000 | IMED, FIMED, OIMED |
| `bernoulli-small-means` | Appendix F.3.1 Figure 10 | 10,000 | UCB, NPTS, IMED / IMED-kl, OIMED, FIMED, kl-UCB / KL-UCB |
| `dssat-discretization` | Appendix F.6 Figures 23–24 / Tables 13–14 | 10,000 | IMED 2 ticks, IMED 3 ticks, IMED 5 ticks, IMED 7 ticks, IMED 10 ticks, IMED 20 ticks, IMED |
| `beta-discretization` | Appendix F.6 Figures 23–24 / Tables 13–14 | 10,000 | IMED 2 ticks, IMED 3 ticks, IMED 5 ticks, IMED 7 ticks, IMED 10 ticks, IMED 20 ticks, IMED |
| `beta-50-learning-rates` | Appendix F.5 Figure 22 (right) | 10,000 | OIMED r=0.01, 0.05, 0.1, 0.5, 1, 5, 10, 50, 100 |

## Qualifications and discrepancies

The paper omits repetition counts for some panels. `paper_runs` records companion-script counts (50 for general comparisons, 500 for the DSSAT no-duels script, 1,500 for learning-rate sweeps) or a documented nominal default when unavailable. The review always uses 100; missing published variance remains unavailable.

- The numerical supplement supplies reference-mode online conventions. Leader ties follow the paper highest-mean rule; a helper in the companion code instead selects the smallest mean.
- Learning-rate sweeps follow figure labels r=.01,.05 rather than two accidentally copied r=.1 lambdas in the supplied scripts.

FIMED follows lower-tangent transport across changes in best-arm identity; the supplement refreshes all arms on those changes. The library solves KL confidence roots to convergence; the supplement contains a one-sided stopping test that can terminate early after overshooting. Queue order and random streams also differ. Reference mode selects the supplement’s portfolio and clipping conventions, rather than promising bitwise trajectory parity.

IMED-kl uses the Bernoulli KL divergence on the original empirical reward means. It is composed as `IMED(divergence=BernoulliKL())`; it does not draw extra binarization coins.

For the four Bernoulli comparisons, the six-policy grouping matches the companion scripts and the paper’s combined baseline table entries. Empirical K-inf equals Bernoulli KL on binary observations; the combined entries use the closed form. Numerical empirical solvers can break floating-point ties differently, so this is mathematical equivalence rather than a claim of bitwise trace parity. The general empirical algorithms remain separate on continuous rewards.

## Saved results

Each case/horizon produces `statistics.npz` and `metadata.json`, plus `curves.svg` when plotting is enabled. Arrays retain pointwise means, sample standard deviations/standard errors, nine trajectory quantiles, final per-run values and all run seeds. Recipe settings, original/effective budgets, software versions and source hashes are recorded. The parent writes a `summary.json` and `REPORT.md` containing execution failures and matched-horizon reference checks. See [the common methodology](../README.md).

The beta-50 empirical KL-UCB review prefix already exceeds the later printed table mean. A deterministic confidence-inversion counterexample is generated by `experiments/illustrate.py`: the companion loop can return an index outside its confidence budget. The library retains the converged solver. See the saved findings for this unreproduced benchmark entry.

[Saved review results](../results/fast_nonparametric_2023/REPORT.md) · [Cross-paper findings](../results/FINDINGS.md)
