# Efficient Algorithms for Extreme Bandits

[Bibliography](../../docs/references.md#extreme2022) · [Experiment index](../README.md) · [Explicit settings](config.json)

The default review run uses **100 independent repetitions**, parallel trajectories, and a **2,000-pull cap**. `--paper-budget` restores the original horizons. Changing horizons can change regimes; execution is not a claim that the published conclusions have been reproduced.

```bash
python experiments/extreme_2022/run.py --jobs -1
python experiments/extreme_2022/run.py --paper-budget --runs 100 --jobs -1 --output outputs/extreme_2022-paper
python experiments/extreme_2022/run.py --list
```

Use `--case CASE_ID` to select an experiment, `--horizon N` to change the review cap, `--resume` to recover matching completed policies and cases, and `--no-plots` to save statistics only. Workers receive explicit independent seeds. Existing mismatched outputs are never overwritten.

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
| `extreme-6-forced-batches` | Appendix D.3.1 additional forced-exploration comparison | 50,000 | QoMax-SDA q=.5/.9, minimum 100 samples per batch |

## Qualifications and discrepancies

- Every ETC horizon is a fresh simulation with its own horizon-dependent tuning.
- Proxy extreme regret uses an across-trajectory quantile calibrated to the dominant arm's expected maximum. Average maximum reward is retained as a separate metric.
- `extreme-6-forced-batches` implements the additional forcing experiment: `max(100, log(round)**1.5)` is 100 throughout the published horizon range. At 2,000 pulls the policy is still in its forced exploration phase; this short run cannot establish the paper's eventual improvement.

## Saved results

Each case/horizon produces `statistics.npz` and `metadata.json`, plus `curves.svg` when plotting is enabled. Arrays retain pointwise means, sample standard deviations/standard errors, nine trajectory quantiles, final per-run values and all run seeds. Recipe settings, original/effective budgets, software versions and source hashes are recorded. The parent writes a `summary.json` and `REPORT.md` containing execution failures and matched-horizon reference checks. See [the common methodology](../README.md).

[Saved review results](../results/extreme_2022/REPORT.md) · [Cross-paper findings](../results/FINDINGS.md)
