# Efficient Algorithms for Extreme Bandits

[Bibliography](../../docs/references.md#extreme2022) · [Experiment index](../README.md) · [Explicit settings](config.json)

The default review run uses **100 independent repetitions**, parallel trajectories, and a **2,000-pull cap**. `--paper-budget` restores the original horizons. Changing horizons can change regimes; execution is not a claim that the published conclusions have been reproduced.

```bash
python experiments/extreme_2022/run.py --jobs -1
python experiments/extreme_2022/run.py --paper-budget --runs 100 --jobs -1 --output outputs/extreme_2022-paper
python experiments/extreme_2022/run.py --list
```

Use `--case CASE_ID` to select an experiment, `--horizon N` to change the review cap, `--resume` to reuse completed matching cases, and `--no-plots` to save statistics only. Workers receive explicit independent seeds. Existing mismatched outputs are never overwritten.

## Experiment inventory

Every row identifies its source display. Distribution illustrations and theoretical complexity tables are distinguished from Monte Carlo bandit comparisons. Several source displays can reuse the same trajectories.

| Case | Paper location | Original horizon | Policies |
| --- | --- | ---: | --- |
| `extreme-1` | Section 5 / Appendix D.3 Figure 5; Tables 3–4 | 50,000 | ThresholdAscent, ExtremeHunter, ExtremeETC, MaxMedian, QoMax-ETC q=0.5, QoMax-SDA q=0.5, QoMax-ETC q=0.9, QoMax-SDA q=0.9 |
| `extreme-2` | Section 5 / Appendix D.3 Figure 6; Tables 5–6 | 50,000 | ThresholdAscent, ExtremeHunter, ExtremeETC, MaxMedian, QoMax-ETC q=0.5, QoMax-SDA q=0.5, QoMax-ETC q=0.9, QoMax-SDA q=0.9 |
| `extreme-3` | Section 5 / Appendix D.3 Figure 7; Tables 7–8 | 50,000 | ThresholdAscent, ExtremeHunter, ExtremeETC, MaxMedian, QoMax-ETC q=0.5, QoMax-SDA q=0.5, QoMax-ETC q=0.9, QoMax-SDA q=0.9 |
| `extreme-4` | Section 5 / Appendix D.3 Figure 8; Tables 9–10 | 50,000 | ThresholdAscent, ExtremeHunter, ExtremeETC, MaxMedian, QoMax-ETC q=0.5, QoMax-SDA q=0.5, QoMax-ETC q=0.9, QoMax-SDA q=0.9 |
| `extreme-5` | Section 5 / Appendix D.3 Figure 9; Tables 11–12 | 50,000 | ThresholdAscent, ExtremeHunter, ExtremeETC, MaxMedian, QoMax-ETC q=0.5, QoMax-SDA q=0.5, QoMax-ETC q=0.9, QoMax-SDA q=0.9 |
| `extreme-6` | Section 5 / Appendix D.3 Figure 10; Tables 13–14 | 50,000 | ThresholdAscent, ExtremeHunter, ExtremeETC, MaxMedian, QoMax-ETC q=0.5, QoMax-SDA q=0.5, QoMax-ETC q=0.9, QoMax-SDA q=0.9 |
| `extreme-7` | Section 5 / Appendix D.3 Figure 11; Tables 15–16 | 50,000 | ThresholdAscent, ExtremeHunter, ExtremeETC, MaxMedian, QoMax-ETC q=0.5, QoMax-SDA q=0.5, QoMax-ETC q=0.9, QoMax-SDA q=0.9 |
| `extreme-8` | Section 5 / Appendix D.3 Figure 12; Tables 17–18 | 50,000 | ThresholdAscent, ExtremeHunter, ExtremeETC, MaxMedian, QoMax-ETC q=0.5, QoMax-SDA q=0.5, QoMax-ETC q=0.9, QoMax-SDA q=0.9 |
| `suffix-storage-pareto1` | Appendix D.1 Figure 4 | 100,000 | Suffix maxima |
| `suffix-storage-pareto3` | Appendix D.1 Figure 4 | 100,000 | Suffix maxima |
| `suffix-storage-exponential` | Appendix D.1 Figure 4 | 100,000 | Suffix maxima |
| `suffix-storage-gaussian` | Appendix D.1 Figure 4 | 100,000 | Suffix maxima |

## Qualifications and discrepancies

- `extreme-1`: Every ETC horizon is a fresh simulation, never a prefix of a differently tuned ETC run. Proxy extreme regret must be computed from an across-trajectory quantile, not a mean maximum.
- `extreme-2`: Every ETC horizon is a fresh simulation, never a prefix of a differently tuned ETC run. Proxy extreme regret must be computed from an across-trajectory quantile, not a mean maximum.
- `extreme-3`: Every ETC horizon is a fresh simulation, never a prefix of a differently tuned ETC run. Proxy extreme regret must be computed from an across-trajectory quantile, not a mean maximum.
- `extreme-4`: Every ETC horizon is a fresh simulation, never a prefix of a differently tuned ETC run. Proxy extreme regret must be computed from an across-trajectory quantile, not a mean maximum.
- `extreme-5`: Every ETC horizon is a fresh simulation, never a prefix of a differently tuned ETC run. Proxy extreme regret must be computed from an across-trajectory quantile, not a mean maximum.
- `extreme-6`: Every ETC horizon is a fresh simulation, never a prefix of a differently tuned ETC run. Proxy extreme regret must be computed from an across-trajectory quantile, not a mean maximum.
- `extreme-7`: Every ETC horizon is a fresh simulation, never a prefix of a differently tuned ETC run. Proxy extreme regret must be computed from an across-trajectory quantile, not a mean maximum.
- `extreme-8`: Every ETC horizon is a fresh simulation, never a prefix of a differently tuned ETC run. Proxy extreme regret must be computed from an across-trajectory quantile, not a mean maximum.

## Saved results

Each case/horizon produces `statistics.npz` and `metadata.json`, plus `curves.svg` when plotting is enabled. Arrays retain pointwise means, sample standard deviations/standard errors, nine trajectory quantiles, final per-run values and all run seeds. Recipe settings, original/effective budgets, software versions and source hashes are recorded. The parent writes a `summary.json` and `REPORT.md` containing execution failures and matched-horizon reference checks. See [the common methodology](../README.md).
