# Optimal Thompson Sampling strategies for support-aware CVaR bandits

[Bibliography](../../docs/references.md#cvar2021) · [Experiment index](../README.md) · [Explicit settings](config.json)

The default review run uses **100 independent repetitions**, parallel trajectories, and a **2,000-pull cap**. `--paper-budget` restores the original horizons. Changing horizons can change regimes; execution is not a claim that the published conclusions have been reproduced.

```bash
python experiments/cvar_2021/run.py --jobs -1
python experiments/cvar_2021/run.py --paper-budget --runs 100 --jobs -1 --output outputs/cvar_2021-paper
python experiments/cvar_2021/run.py --list
```

Use `--case CASE_ID` to select an experiment, `--horizon N` to change the review cap, `--resume` to reuse completed matching cases, and `--no-plots` to save statistics only. Workers receive explicit independent seeds. Existing mismatched outputs are never overwritten.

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
| `dssat-main-four-alpha-0.05` | Section 4.2 Tables 3–4 / Figures 1–2; Appendix G.2 Tables 15–18 / Figures 10–17 | 10,000 | U-UCB, CVaR-UCB, B-CVTS |
| `dssat-main-four-alpha-0.2` | Section 4.2 Tables 3–4 / Figures 1–2; Appendix G.2 Tables 15–18 / Figures 10–17 | 10,000 | U-UCB, CVaR-UCB, B-CVTS |
| `dssat-main-four-alpha-0.8` | Section 4.2 Tables 3–4 / Figures 1–2; Appendix G.2 Tables 15–18 / Figures 10–17 | 10,000 | U-UCB, CVaR-UCB, B-CVTS |
| `dssat-appendix-seven-alpha-0.05` | Section 4.2 Tables 3–4 / Figures 1–2; Appendix G.2 Tables 15–18 / Figures 10–17 | 10,000 | U-UCB, CVaR-UCB, B-CVTS |
| `dssat-appendix-seven-alpha-0.2` | Section 4.2 Tables 3–4 / Figures 1–2; Appendix G.2 Tables 15–18 / Figures 10–17 | 10,000 | U-UCB, CVaR-UCB, B-CVTS |
| `dssat-appendix-seven-alpha-0.8` | Section 4.2 Tables 3–4 / Figures 1–2; Appendix G.2 Tables 15–18 / Figures 10–17 | 10,000 | U-UCB, CVaR-UCB, B-CVTS |
| `dssat-conservative-four-alpha-0.05` | Section 4.2 Tables 3–4 / Figures 1–2; Appendix G.2 Tables 15–18 / Figures 10–17 | 10,000 | U-UCB, CVaR-UCB, B-CVTS |
| `dssat-conservative-four-alpha-0.2` | Section 4.2 Tables 3–4 / Figures 1–2; Appendix G.2 Tables 15–18 / Figures 10–17 | 10,000 | U-UCB, CVaR-UCB, B-CVTS |
| `dssat-conservative-four-alpha-0.8` | Section 4.2 Tables 3–4 / Figures 1–2; Appendix G.2 Tables 15–18 / Figures 10–17 | 10,000 | U-UCB, CVaR-UCB, B-CVTS |

## Qualifications and discrepancies

- CVaR-UCB uses clip_cdf=False and the original paper horizon in its confidence index, including during shortened trajectories. The library default clips the CDF band; the paper code does not.
- `multinomial-1-alpha-0.1`: q2/q4 in experiment 4 follows the paper; an accompanying script reverses their order.
- `multinomial-1-alpha-0.5`: q2/q4 in experiment 4 follows the paper; an accompanying script reverses their order.
- `multinomial-1-alpha-0.9`: q2/q4 in experiment 4 follows the paper; an accompanying script reverses their order.
- `multinomial-2-alpha-0.1`: q2/q4 in experiment 4 follows the paper; an accompanying script reverses their order.
- `multinomial-2-alpha-0.5`: q2/q4 in experiment 4 follows the paper; an accompanying script reverses their order.
- `multinomial-2-alpha-0.9`: q2/q4 in experiment 4 follows the paper; an accompanying script reverses their order.
- `multinomial-3-alpha-0.1`: q2/q4 in experiment 4 follows the paper; an accompanying script reverses their order.
- `multinomial-3-alpha-0.5`: q2/q4 in experiment 4 follows the paper; an accompanying script reverses their order.
- `multinomial-3-alpha-0.9`: q2/q4 in experiment 4 follows the paper; an accompanying script reverses their order.
- `multinomial-4-alpha-0.1`: q2/q4 in experiment 4 follows the paper; an accompanying script reverses their order.
- `multinomial-4-alpha-0.5`: q2/q4 in experiment 4 follows the paper; an accompanying script reverses their order.
- `multinomial-4-alpha-0.9`: q2/q4 in experiment 4 follows the paper; an accompanying script reverses their order.
- `random-multinomial-alpha-0.1`: Use [0,.1,...,1] per experimental prose; the Table 1 caption omits zero.
- `random-multinomial-alpha-0.5`: Use [0,.1,...,1] per experimental prose; the Table 1 caption omits zero.
- `random-multinomial-alpha-0.9`: Use [0,.1,...,1] per experimental prose; the Table 1 caption omits zero.
- `clipped-mixture-1-alpha-0.1`: Experiment 4 follows the paper modes; an early script instead includes (.4,.45).
- `clipped-mixture-1-alpha-0.5`: Experiment 4 follows the paper modes; an early script instead includes (.4,.45).
- `clipped-mixture-1-alpha-0.9`: Experiment 4 follows the paper modes; an early script instead includes (.4,.45).
- `clipped-mixture-2-alpha-0.1`: Experiment 4 follows the paper modes; an early script instead includes (.4,.45).
- `clipped-mixture-2-alpha-0.5`: Experiment 4 follows the paper modes; an early script instead includes (.4,.45).
- `clipped-mixture-2-alpha-0.9`: Experiment 4 follows the paper modes; an early script instead includes (.4,.45).
- `clipped-mixture-3-alpha-0.1`: Experiment 4 follows the paper modes; an early script instead includes (.4,.45).
- `clipped-mixture-3-alpha-0.5`: Experiment 4 follows the paper modes; an early script instead includes (.4,.45).
- `clipped-mixture-3-alpha-0.9`: Experiment 4 follows the paper modes; an early script instead includes (.4,.45).
- `clipped-mixture-4-alpha-0.1`: Experiment 4 follows the paper modes; an early script instead includes (.4,.45).
- `clipped-mixture-4-alpha-0.5`: Experiment 4 follows the paper modes; an early script instead includes (.4,.45).
- `clipped-mixture-4-alpha-0.9`: Experiment 4 follows the paper modes; an early script instead includes (.4,.45).
- **Blocked: `dssat-main-four-alpha-0.05`**: The exact CVaR-paper DSSAT reward samples are not present in the published fast-paper dataset. Their day-102 mean differs (paper 3586 versus available 3396.54 kg/ha). Do not substitute a different crop environment or infer it from reported moments.
- **Blocked: `dssat-main-four-alpha-0.2`**: The exact CVaR-paper DSSAT reward samples are not present in the published fast-paper dataset. Their day-102 mean differs (paper 3586 versus available 3396.54 kg/ha). Do not substitute a different crop environment or infer it from reported moments.
- **Blocked: `dssat-main-four-alpha-0.8`**: The exact CVaR-paper DSSAT reward samples are not present in the published fast-paper dataset. Their day-102 mean differs (paper 3586 versus available 3396.54 kg/ha). Do not substitute a different crop environment or infer it from reported moments.
- **Blocked: `dssat-appendix-seven-alpha-0.05`**: The exact CVaR-paper DSSAT reward samples are not present in the published fast-paper dataset. Their day-102 mean differs (paper 3586 versus available 3396.54 kg/ha). Do not substitute a different crop environment or infer it from reported moments.
- **Blocked: `dssat-appendix-seven-alpha-0.2`**: The exact CVaR-paper DSSAT reward samples are not present in the published fast-paper dataset. Their day-102 mean differs (paper 3586 versus available 3396.54 kg/ha). Do not substitute a different crop environment or infer it from reported moments.
- **Blocked: `dssat-appendix-seven-alpha-0.8`**: The exact CVaR-paper DSSAT reward samples are not present in the published fast-paper dataset. Their day-102 mean differs (paper 3586 versus available 3396.54 kg/ha). Do not substitute a different crop environment or infer it from reported moments.
- **Blocked: `dssat-conservative-four-alpha-0.05`**: The exact CVaR-paper DSSAT reward samples are not present in the published fast-paper dataset. Their day-102 mean differs (paper 3586 versus available 3396.54 kg/ha). Do not substitute a different crop environment or infer it from reported moments.
- **Blocked: `dssat-conservative-four-alpha-0.2`**: The exact CVaR-paper DSSAT reward samples are not present in the published fast-paper dataset. Their day-102 mean differs (paper 3586 versus available 3396.54 kg/ha). Do not substitute a different crop environment or infer it from reported moments.
- **Blocked: `dssat-conservative-four-alpha-0.8`**: The exact CVaR-paper DSSAT reward samples are not present in the published fast-paper dataset. Their day-102 mean differs (paper 3586 versus available 3396.54 kg/ha). Do not substitute a different crop environment or infer it from reported moments.

## Saved results

Each case/horizon produces `statistics.npz` and `metadata.json`, plus `curves.svg` when plotting is enabled. Arrays retain pointwise means, sample standard deviations/standard errors, nine trajectory quantiles, final per-run values and all run seeds. Recipe settings, original/effective budgets, software versions and source hashes are recorded. The parent writes a `summary.json` and `REPORT.md` containing execution failures and matched-horizon reference checks. See [the common methodology](../README.md).
