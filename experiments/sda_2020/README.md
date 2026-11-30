# Sub-sampling for Efficient Non-Parametric Bandit Exploration

[Bibliography](../../docs/references.md#sda2020) · [Experiment index](../README.md) · [Explicit settings](config.json)

The default review run uses **100 independent repetitions**, parallel trajectories, and a **2,000-pull cap**. `--paper-budget` restores the original horizons. Changing horizons can change regimes; execution is not a claim that the published conclusions have been reproduced.

```bash
python experiments/sda_2020/run.py --jobs -1
python experiments/sda_2020/run.py --paper-budget --runs 100 --jobs -1 --output outputs/sda_2020-paper
python experiments/sda_2020/run.py --list
```

Use `--case CASE_ID` to select an experiment, `--horizon N` to change the review cap, `--resume` to reuse completed matching cases, and `--no-plots` to save statistics only. Workers receive explicit independent seeds. Existing mismatched outputs are never overwritten.

## Experiment inventory

Every row identifies its source display. Distribution illustrations and theoretical complexity tables are distinguished from Monte Carlo bandit comparisons. Several source displays can reuse the same trajectories.

| Case | Paper location | Original horizon | Policies |
| --- | --- | ---: | --- |
| `bernoulli-1` | Section 5; Tables 1/6; Figure 1 for instance 3 | 20,000 | TS, PHE, BESA, SSMC, RB-SDA, WR-SDA, LB-SDA, LDS-SDA |
| `bernoulli-2` | Section 5; Tables 1/6; Figure 1 for instance 3 | 20,000 | TS, PHE, BESA, SSMC, RB-SDA, WR-SDA, LB-SDA, LDS-SDA |
| `bernoulli-3` | Section 5; Tables 1/6; Figure 1 for instance 3 | 20,000 | TS, PHE, BESA, SSMC, RB-SDA, WR-SDA, LB-SDA, LDS-SDA |
| `bernoulli-4` | Section 5; Tables 1/6; Figure 1 for instance 3 | 20,000 | TS, PHE, BESA, SSMC, RB-SDA, WR-SDA, LB-SDA, LDS-SDA |
| `gaussian-1` | Section 5; Tables 2/7; Figure 2 for instance 2 | 20,000 | TS, ReBoot, BESA, SSMC, RB-SDA, WR-SDA, LB-SDA, LDS-SDA |
| `gaussian-2` | Section 5; Tables 2/7; Figure 2 for instance 2 | 20,000 | TS, ReBoot, BESA, SSMC, RB-SDA, WR-SDA, LB-SDA, LDS-SDA |
| `gaussian-3` | Section 5; Tables 2/7; Figure 2 for instance 2 | 20,000 | TS, ReBoot, BESA, SSMC, RB-SDA, WR-SDA, LB-SDA, LDS-SDA |
| `clipped-gaussian-1` | Section 5; Tables 3/8; Appendix A.1 Figures 3–4 | 20,000 | Binarized TS, NPTS, PHE, BESA, SSMC, RB-SDA, WR-SDA, LB-SDA, LDS-SDA |
| `clipped-gaussian-2` | Section 5; Tables 3/8; Appendix A.1 Figures 3–4 | 20,000 | Binarized TS, NPTS, PHE, BESA, SSMC, RB-SDA, WR-SDA, LB-SDA, LDS-SDA |
| `clipped-gaussian-3` | Section 5; Tables 3/8; Appendix A.1 Figures 3–4 | 20,000 | Binarized TS, NPTS, PHE, BESA, SSMC, RB-SDA, WR-SDA, LB-SDA, LDS-SDA |
| `clipped-gaussian-4` | Section 5; Tables 3/8; Appendix A.1 Figures 3–4 | 20,000 | Binarized TS, NPTS, PHE, BESA, SSMC, RB-SDA, WR-SDA, LB-SDA, LDS-SDA |
| `bayesian-bernoulli` | Section 5; Table 4 | 20,000 | TS, IMED, SSMC, RB-SDA, WR-SDA, PHE |
| `bayesian-gaussian` | Section 5; Table 5 | 20,000 | TS, IMED, SSMC, RB-SDA, WR-SDA |
| `exponential-1` | Appendix A.2; Tables 9–10 | 20,000 | TS, IMED, BESA, SSMC, RB-SDA, WR-SDA, LB-SDA, LDS-SDA |
| `exponential-1-forced` | Appendix A.2; Tables 11 | 20,000 | RB-SDA, WR-SDA, LB-SDA, LDS-SDA |
| `exponential-2` | Appendix A.2; Tables 9–10 | 20,000 | TS, IMED, BESA, SSMC, RB-SDA, WR-SDA, LB-SDA, LDS-SDA |
| `exponential-2-forced` | Appendix A.2; Tables 11 | 20,000 | RB-SDA, WR-SDA, LB-SDA, LDS-SDA |
| `exponential-3` | Appendix A.2; Tables 9–10 | 20,000 | TS, IMED, BESA, SSMC, RB-SDA, WR-SDA, LB-SDA, LDS-SDA |
| `exponential-3-forced` | Appendix A.2; Tables 11 | 20,000 | RB-SDA, WR-SDA, LB-SDA, LDS-SDA |
| `exponential-4` | Appendix A.2; Tables 9–10 | 20,000 | TS, IMED, BESA, SSMC, RB-SDA, WR-SDA, LB-SDA, LDS-SDA |
| `exponential-4-forced` | Appendix A.2; Tables 11 | 20,000 | RB-SDA, WR-SDA, LB-SDA, LDS-SDA |
| `exponential-5` | Appendix A.2; Tables 9–10 | 20,000 | TS, IMED, BESA, SSMC, RB-SDA, WR-SDA, LB-SDA, LDS-SDA |
| `exponential-5-forced` | Appendix A.2; Tables 11 | 20,000 | RB-SDA, WR-SDA, LB-SDA, LDS-SDA |
| `exponential-6` | Appendix A.2; Tables 9–10 | 20,000 | TS, IMED, BESA, SSMC, RB-SDA, WR-SDA, LB-SDA, LDS-SDA |
| `exponential-6-forced` | Appendix A.2; Tables 11 | 20,000 | RB-SDA, WR-SDA, LB-SDA, LDS-SDA |

## Qualifications and discrepancies

- `clipped-gaussian-1`: Paper calls these truncated Gaussians, but defines clipping; no rejection sampling.
- `clipped-gaussian-2`: Paper calls these truncated Gaussians, but defines clipping; no rejection sampling.
- `clipped-gaussian-3`: Paper calls these truncated Gaussians, but defines clipping; no rejection sampling.
- `clipped-gaussian-4`: Paper calls these truncated Gaussians, but defines clipping; no rejection sampling.
- `exponential-1`: sqrt(log(1+round)) forced exploration when enabled; the +1 convention is explicit.
- `exponential-1-forced`: sqrt(log(1+round)) forced exploration when enabled; the +1 convention is explicit.
- `exponential-2`: sqrt(log(1+round)) forced exploration when enabled; the +1 convention is explicit.
- `exponential-2-forced`: sqrt(log(1+round)) forced exploration when enabled; the +1 convention is explicit.
- `exponential-3`: sqrt(log(1+round)) forced exploration when enabled; the +1 convention is explicit.
- `exponential-3-forced`: sqrt(log(1+round)) forced exploration when enabled; the +1 convention is explicit.
- `exponential-4`: sqrt(log(1+round)) forced exploration when enabled; the +1 convention is explicit.
- `exponential-4-forced`: sqrt(log(1+round)) forced exploration when enabled; the +1 convention is explicit.
- `exponential-5`: sqrt(log(1+round)) forced exploration when enabled; the +1 convention is explicit.
- `exponential-5-forced`: sqrt(log(1+round)) forced exploration when enabled; the +1 convention is explicit.
- `exponential-6`: sqrt(log(1+round)) forced exploration when enabled; the +1 convention is explicit.
- `exponential-6-forced`: sqrt(log(1+round)) forced exploration when enabled; the +1 convention is explicit.

## Saved results

Each case/horizon produces `statistics.npz` and `metadata.json`, plus `curves.svg` when plotting is enabled. Arrays retain pointwise means, sample standard deviations/standard errors, nine trajectory quantiles, final per-run values and all run seeds. Recipe settings, original/effective budgets, software versions and source hashes are recorded. The parent writes a `summary.json` and `REPORT.md` containing execution failures and matched-horizon reference checks. See [the common methodology](../README.md).
