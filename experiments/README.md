# Paper experiments

These suites reconstruct the numerical experiments in nine papers. Each folder
contains an inventory with figure/table locations, an explicit JSON manifest and
a parallel Python runner. The workshop crop-management paper and coalition paper
are excluded by choice. References are collected in the [bibliography](../docs/references.md).

| Paper | Suite |
| --- | --- |
| Sub-sampling for Efficient Non-Parametric Bandit Exploration (2020) | [SDA](sda_2020/README.md) |
| Optimal Thompson Sampling strategies for support-aware CVaR bandits (2021) | [CVaR](cvar_2021/README.md) |
| On Limited-Memory Subsampling Strategies for Bandits (2021) | [Limited memory](limited_memory_2021/README.md) |
| From Optimality to Robustness: Adaptive Re-Sampling Strategies in Stochastic Bandits (2021) | [Dirichlet sampling](dirichlet_2021/README.md) |
| Efficient Algorithms for Extreme Bandits (2022) | [Extreme bandits](extreme_2022/README.md) |
| A General Recipe for the Analysis of Randomized Multi-Armed Bandit Algorithms (2023, v3) | [Randomized algorithms](randomized_2023/README.md) |
| Fast Asymptotically Optimal Algorithms for Non-Parametric Stochastic Bandits (2023) | [Fast nonparametric algorithms](fast_nonparametric_2023/README.md) |
| Multi-armed bandits with guaranteed revenue per arm (2024) | [Revenue constraints](revenue_2024/README.md) |
| Does Stochastic Gradient really succeed for bandits? (2025) | [Stochastic gradients](gradient_2025/README.md) |

The earlier small comparisons live in [validation](validation/README.md).
They are engineering checks rather than paper reproductions.

The **[saved review](results/README.md)** contains the results, figures and integrity checks. Start with its [findings](results/FINDINGS.md) for the numerical discrepancies and reproduction limits.

## Run

Install from the checkout with `pip install -e '.[parallel,plot]'`, then:

```bash
python experiments/run_all.py --runs 100 --jobs -1
python experiments/randomized_2023/run.py --case gaussian-1 --runs 100 --jobs 4
python experiments/fast_nonparametric_2023/run.py --paper-budget --jobs -1 --output outputs/fast-full
```

The default review cap is 2,000 pulls; use `--paper-budget` for the published
horizons. A horizon grid launches fresh experiments at every horizon, including
fresh tuning for ETC and other horizon-dependent methods. Nonstationary change
points rescale with the cap, so those reduced environments differ from the paper.
`--case` can be repeated in a paper runner; `--paper` can be repeated in `run_all.py`.
`--resume` reuses completed policies, including those in an interrupted case,
when recipes, budgets, seeds, numerical computation, input data and software match.
An unfinished policy restarts its trajectory batch. Numeric archives and metadata
are replaced atomically, and archive checksums detect damaged checkpoints.
Reporting-only changes can reuse matching numerical computations. Use a new output
directory when numerical code or inputs change.

New runs default to `outputs/papers/`, which Git ignores. The checked-in
`experiments/results/` folder is the saved review. Use `--output` to choose another
destination, and `--resume` when continuing matching checkpoints.

Trajectories run in separate joblib processes. Suites and policies are scheduled
sequentially to avoid nested process pools. `--jobs 1` is serial; `--jobs -1` uses
the available CPUs. Random instances use a third seed stream, separate from
policy and reward randomness. Different policies receive the same instance and
root trajectory seeds; this does not imply identical arm-specific reward tapes.

## Statistics and assessment

Each case/horizon saves `metadata.json`, `statistics.npz` and `curves.svg`.
The paper output also contains `summary.json` and `REPORT.md`. The archive contains
numeric arrays only and is loaded with `allow_pickle=False`:

```python
import numpy as np
with np.load("experiments/results/randomized_2023/gaussian-1/T2000/statistics.npz",
             allow_pickle=False) as data:
    t = data["steps"]
    mean = data["p0::pseudo_regret::mean"]
    se = data["p0::pseudo_regret::se"]
```

Policy indices and labels are in the metadata. For each metric, arrays retain
the mean, sample standard deviation, standard error, nine trajectory quantiles
(1, 5, 10, 25, 50, 75, 90, 95, 99%), and all final per-run values. Checkpoints
combine linear/logarithmic grids with explicit table horizons. Full paths are
discarded after collecting checkpoint metrics. Final per-run values support
table uncertainty and paired comparisons. Intermediate cross-time covariance
is not retained; simultaneous confidence bands require rerunning with additional
trajectory storage. Undefined or infinite estimates remain in NPZ; their JSON
summaries use `null`.

CVaR curves show mean and 5–95% trajectory quantiles; other review curves use 10–90%. These bands describe path variability
and are **not confidence intervals for the mean**. Numerical targets transcribed
from tables are checked only at matched horizons. When published standard
deviations and repetition counts are available, reports give a descriptive
three-combined-standard-error comparison plus rounding tolerance. This is not an
equivalence test or a multiple-comparison guarantee. Missing published uncertainty
is reported explicitly. A reduced-horizon result cannot confirm a final paper value.

CVaR regret uses exact distribution CVaRs, including clipping atoms. Revenue
long-term positive parts are taken after averaging expected allocations across
trajectories, with whole-trajectory bootstrap intervals. Extreme proxy regret is
computed from the across-run quantile calibrated to the dominant arm's expected
maximum; this is distinct from average maximum reward. With 100 repetitions,
heavy tails and rare failures may remain poorly measured. Runtime curves measure
instrumented trajectories under concurrent load, so absolute paper timings cannot
be reproduced across hardware and implementations.

The quantile-condition appendix figures are deterministic quadrature, not random
bandit trajectories. Storage diagnostics compare suffix-record counts with harmonic
numbers. Empirical K-inf diagnostics retain infinite estimates at small sample sizes.
Distribution drawings and theoretical complexity tables do not require Monte Carlo;
their source definitions and limitations are listed in the paper inventories.

After running suites, regenerate the cross-paper assessment and distribution /
endpoint figures without rerunning trajectories:

```bash
python experiments/assess.py experiments/results
python experiments/illustrate.py experiments/results
```

The [table target index](paper_targets.json) records transcribed published means,
standard deviations where supplied, repetition counts and units. The assessment
exports every target's comparison status and paired review-budget regret
differences. It also writes `final_statistics.csv`, including vector coordinates,
trajectory quantiles and available bootstrap intervals, and rebuilds per-paper
indexes across selectively launched runs. Endpoint histograms use saved final per-run regrets; the SGB slope
overlays use the conjectured logarithmic slope with a fitted vertical offset and
are visual comparisons, not fitted exponent estimates.

## Data

Two distinct lossless numeric [DSSAT empirical datasets](data/README.md) are bundled: the original CVaR sample and the transformed sample used by the Dirichlet / Fast suites. Their means and tail statistics differ, so each suite selects its own dataset. No suite imports another repository or downloads files at runtime.
