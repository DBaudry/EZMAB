# Optimal Thompson Sampling strategies for support-aware CVaR bandits

[Bibliography](../../docs/references.md#cvar2021) · [Experiment index](../README.md) · [Explicit settings](config.json)

The default review run uses **100 independent repetitions**, parallel trajectories, and a **2,000-pull cap**. `--paper-budget` restores the original horizons. Changing horizons can change regimes; execution is not a claim that the published conclusions have been reproduced.

```bash
python experiments/cvar_2021/run.py --jobs -1
python experiments/cvar_2021/run.py --paper-budget --runs 100 --jobs -1 --output outputs/cvar_2021-paper
python experiments/cvar_2021/run.py --list
```

Use `--case CASE_ID` to select an experiment, `--horizon N` to change the review cap, `--resume` to recover matching completed policies and cases, and `--no-plots` to save statistics only. Workers receive explicit independent seeds. Existing mismatched outputs are never overwritten.

## Experiment inventory

Every row identifies its source display. Distribution illustrations and theoretical complexity tables are distinguished from Monte Carlo bandit comparisons. Several source displays can reuse the same trajectories.

| Case | Paper location | Original horizon | Policies |
| --- | --- | ---: | --- |
| `multinomial-1-alpha-0.1` | Appendix G.1.1; Table 5; Figures 3–8 | 10,000 | U-UCB, CVaR-UCB, M-CVTS |
| `multinomial-1-alpha-0.5` | Appendix G.1.1; Table 5; Figures 3–8 | 10,000 | U-UCB, CVaR-UCB, M-CVTS |
| `multinomial-1-alpha-0.9` | Appendix G.1.1; Table 5; Figures 3–8 | 10,000 | U-UCB, CVaR-UCB, M-CVTS |
| `multinomial-2-alpha-0.1` | Appendix G.1.1; Table 6; Figures 3–8 | 10,000 | U-UCB, CVaR-UCB, M-CVTS |
| `multinomial-2-alpha-0.5` | Appendix G.1.1; Table 6; Figures 3–8 | 10,000 | U-UCB, CVaR-UCB, M-CVTS |
| `multinomial-2-alpha-0.9` | Appendix G.1.1; Table 6; Figures 3–8 | 10,000 | U-UCB, CVaR-UCB, M-CVTS |
| `multinomial-3-alpha-0.1` | Appendix G.1.1; Table 7; Figures 3–8 | 10,000 | U-UCB, CVaR-UCB, M-CVTS |
| `multinomial-3-alpha-0.5` | Appendix G.1.1; Table 7; Figures 3–8 | 10,000 | U-UCB, CVaR-UCB, M-CVTS |
| `multinomial-3-alpha-0.9` | Appendix G.1.1; Table 7; Figures 3–8 | 10,000 | U-UCB, CVaR-UCB, M-CVTS |
| `multinomial-4-alpha-0.1` | Appendix G.1.1; Table 8; Figures 3–8 | 10,000 | U-UCB, CVaR-UCB, M-CVTS |
| `multinomial-4-alpha-0.5` | Appendix G.1.1; Table 8; Figures 3–8 | 10,000 | U-UCB, CVaR-UCB, M-CVTS |
| `multinomial-4-alpha-0.9` | Appendix G.1.1; Table 8; Figures 3–8 | 10,000 | U-UCB, CVaR-UCB, M-CVTS |
| `random-multinomial-alpha-0.1` | Section 4 Table 1 | 10,000 | U-UCB, CVaR-UCB, M-CVTS |
| `random-multinomial-alpha-0.5` | Section 4 Table 1 | 10,000 | U-UCB, CVaR-UCB, M-CVTS |
| `random-multinomial-alpha-0.9` | Section 4 Table 1 | 10,000 | U-UCB, CVaR-UCB, M-CVTS |
| `clipped-mixture-1-alpha-0.1` | Appendix G.1.2; Table 9; Figure 9 | 10,000 | U-UCB, CVaR-UCB, B-CVTS |
| `clipped-mixture-1-alpha-0.5` | Appendix G.1.2; Table 9; Figure 9 | 10,000 | U-UCB, CVaR-UCB, B-CVTS |
| `clipped-mixture-1-alpha-0.9` | Appendix G.1.2; Table 9; Figure 9 | 10,000 | U-UCB, CVaR-UCB, B-CVTS |
| `clipped-mixture-2-alpha-0.1` | Appendix G.1.2; Table 10; Figure 9 | 10,000 | U-UCB, CVaR-UCB, B-CVTS |
| `clipped-mixture-2-alpha-0.5` | Appendix G.1.2; Table 10; Figure 9 | 10,000 | U-UCB, CVaR-UCB, B-CVTS |
| `clipped-mixture-2-alpha-0.9` | Appendix G.1.2; Table 10; Figure 9 | 10,000 | U-UCB, CVaR-UCB, B-CVTS |
| `clipped-mixture-3-alpha-0.1` | Appendix G.1.2; Table 11; Figure 9 | 10,000 | U-UCB, CVaR-UCB, B-CVTS |
| `clipped-mixture-3-alpha-0.5` | Appendix G.1.2; Table 11; Figure 9 | 10,000 | U-UCB, CVaR-UCB, B-CVTS |
| `clipped-mixture-3-alpha-0.9` | Appendix G.1.2; Table 11; Figure 9 | 10,000 | U-UCB, CVaR-UCB, B-CVTS |
| `clipped-mixture-4-alpha-0.1` | Appendix G.1.2; Table 12; Figure 9 | 10,000 | U-UCB, CVaR-UCB, B-CVTS |
| `clipped-mixture-4-alpha-0.5` | Appendix G.1.2; Table 12; Figure 9 | 10,000 | U-UCB, CVaR-UCB, B-CVTS |
| `clipped-mixture-4-alpha-0.9` | Appendix G.1.2; Table 12; Figure 9 | 10,000 | U-UCB, CVaR-UCB, B-CVTS |
| `small-alpha-mixture` | Appendix G.1.2; Table 13 | 10,000 | U-UCB, CVaR-UCB, B-CVTS |
| `random-ten-mode-mixtures` | Section 4 Table 2; Appendix G.1.2 Table 14 | 40,000 | U-UCB, CVaR-UCB, B-CVTS |
| `dssat-main-four-alpha-0.05` | Section 4.2 Tables 3–4 / Figures 1–2; Appendix G.2 Tables 15–18 / Figures 10–17 | 10,000 | U-UCB, CVaR-UCB, B-CVTS, unclipped CVaR-UCB diagnostic |
| `dssat-main-four-alpha-0.2` | Section 4.2 Tables 3–4 / Figures 1–2; Appendix G.2 Tables 15–18 / Figures 10–17 | 10,000 | U-UCB, CVaR-UCB, B-CVTS, unclipped CVaR-UCB diagnostic |
| `dssat-main-four-alpha-0.8` | Section 4.2 Tables 3–4 / Figures 1–2; Appendix G.2 Tables 15–18 / Figures 10–17 | 10,000 | U-UCB, CVaR-UCB, B-CVTS, unclipped CVaR-UCB diagnostic |
| `dssat-appendix-seven-alpha-0.05` | Section 4.2 Tables 3–4 / Figures 1–2; Appendix G.2 Tables 15–18 / Figures 10–17 | 10,000 | U-UCB, CVaR-UCB, B-CVTS, unclipped CVaR-UCB diagnostic |
| `dssat-appendix-seven-alpha-0.2` | Section 4.2 Tables 3–4 / Figures 1–2; Appendix G.2 Tables 15–18 / Figures 10–17 | 10,000 | U-UCB, CVaR-UCB, B-CVTS, unclipped CVaR-UCB diagnostic |
| `dssat-appendix-seven-alpha-0.8` | Section 4.2 Tables 3–4 / Figures 1–2; Appendix G.2 Tables 15–18 / Figures 10–17 | 10,000 | U-UCB, CVaR-UCB, B-CVTS, unclipped CVaR-UCB diagnostic |
| `dssat-conservative-four-alpha-0.05` | Section 4.2 Tables 3–4 / Figures 1–2; Appendix G.2 Tables 15–18 / Figures 10–17 | 10,000 | U-UCB, CVaR-UCB, B-CVTS, unclipped CVaR-UCB diagnostic |
| `dssat-conservative-four-alpha-0.2` | Section 4.2 Tables 3–4 / Figures 1–2; Appendix G.2 Tables 15–18 / Figures 10–17 | 10,000 | U-UCB, CVaR-UCB, B-CVTS, unclipped CVaR-UCB diagnostic |
| `dssat-conservative-four-alpha-0.8` | Section 4.2 Tables 3–4 / Figures 1–2; Appendix G.2 Tables 15–18 / Figures 10–17 | 10,000 | U-UCB, CVaR-UCB, B-CVTS, unclipped CVaR-UCB diagnostic |
| `clipped-mixture-4-paper-modes-diagnostic` | Table 12 input consistency: paper-described modes, B-CVTS only | 10,000 | B-CVTS |
| `clipped-mixture-4-companion-modes-diagnostic` | Table 12 input consistency: companion-script modes, B-CVTS only | 10,000 | B-CVTS |

## Qualifications and discrepancies

- Synthetic cases use `clip_cdf=False` from the available companion code. Crop cases compare this convention with `clip_cdf=True`, as required by the primary CVaR-UCB Algorithm 1. The published crop values are compared to the clipped algorithm. Both retain the original paper horizon in the confidence index during shortened trajectories. The library default clips the CDF band.
- Multinomial experiment 4 follows the paper's q2/q4 ordering; an accompanying script reverses them.
- Random multinomials use support `[0,.1,...,1]` as in the experimental prose. The Table 1 caption omits zero.
- Clipped-mixture experiment 4 follows the paper's modes. The companion script replaces the `(0,1)` arm with `(.4,.45)`; two additional full-horizon diagnostics compare these inputs explicitly at alpha=.5. The corresponding table row agrees with the companion input, while the paper-described input gives substantially larger regret.

All nine crop cases use the bundled untransformed empirical sample. Its seven means and CVaRs at 5%, 20% and 80% match the paper’s printed values after rounding. The main four arms are days 57, 72, 87 and 102; the appendix adds days 117, 132 and 147. Known bounds are 10,000 kg/ha and 30,000 kg/ha for the conservative-bound case. Saved regrets are in kg/ha; divide by 1,000 for the paper’s t/ha tables.

The crop prose mentions 64 trajectories, whereas the table captions and saved
figure labels specify 1,040. Numerical target records retain the table-caption
count and its stated standard deviations; this publication inconsistency remains
explicit. The review uses exactly 100 independent trajectories per policy.

## Saved results

Each case/horizon produces `statistics.npz` and `metadata.json`, plus `curves.svg` when plotting is enabled. Arrays retain pointwise means, sample standard deviations/standard errors, nine trajectory quantiles, final per-run values and all run seeds. Recipe settings, original/effective budgets, software versions and source hashes are recorded. The parent writes a `summary.json` and `REPORT.md` containing execution failures and matched-horizon reference checks. See [the common methodology](../README.md).

[Saved review results](../results/cvar_2021/REPORT.md) · [Cross-paper findings](../results/FINDINGS.md)
