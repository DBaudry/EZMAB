# Experiment examples

These scripts show how to configure and run EZMAB on setups from the papers.
Each suite has a Python runner and editable JSON recipes. For examples organized
by library feature, see the [validation drivers](validation/README.md).

| Paper | Example |
| --- | --- |
| Sub-sampling for Efficient Non-Parametric Bandit Exploration (2020) | [SDA](sda_2020/README.md) |
| Optimal Thompson Sampling strategies for support-aware CVaR bandits (2021) | [CVaR](cvar_2021/README.md) |
| On Limited-Memory Subsampling Strategies for Bandits (2021) | [Limited memory](limited_memory_2021/README.md) |
| From Optimality to Robustness: Dirichlet Sampling Strategies in Stochastic Bandits (2021) | [Dirichlet sampling](dirichlet_2021/README.md) |
| Efficient Algorithms for Extreme Bandits (2022) | [Extreme bandits](extreme_2022/README.md) |
| A General Recipe for the Analysis of Randomized Multi-Armed Bandit Algorithms (2023, v3) | [Randomized algorithms](randomized_2023/README.md) |
| Fast Asymptotically Optimal Algorithms for Non-Parametric Stochastic Bandits (2023) | [Fast nonparametric algorithms](fast_nonparametric_2023/README.md) |
| Multi-armed bandits with guaranteed revenue per arm (2024) | [Revenue constraints](revenue_2024/README.md) |
| Does Stochastic Gradient really succeed for bandits? (2025) | [Stochastic gradients](gradient_2025/README.md) |

## Run a case

From the checkout, install the library with `python -m pip install -e '.[parallel,plot]'`.
Start with a short run of one case.

```bash
python experiments/randomized_2023/run.py --list
python experiments/randomized_2023/run.py --case gaussian-1 \
  --horizon 200 --runs 5 --jobs 1 --output outputs/gaussian-example
```

- `--case` selects a case from the recipe and can be repeated.
- `--horizon` caps the recipe horizon. Without overrides, the runners use a
  2,000-pull cap and 100 repetitions per policy.
- `--paper-budget` uses the full horizons configured in the recipe. Set
  `--runs` separately to change the number of repetitions. The runner retunes
  policies marked for horizon tuning and scales nonstationary change points
  with the effective horizon.
- `--jobs 1` runs serially. Use `--jobs -1` or a positive worker count for
  parallel trajectories with joblib.
- `--no-plots` saves numeric results without generating figures. Install the
  `plot` extra to generate the default SVG figures.
- `--resume` reuses completed policy batches when their settings, seeds and
  numerical implementation match. An unfinished batch restarts.

## Find your results

Use an output directory under `outputs/` so Git ignores the whole run. The
default for a single suite is `outputs/papers/<suite>/`. Each case and horizon
has a `metadata.json`, `statistics.npz` and `final.csv`, plus `curves.svg` when
plotting is enabled. The suite report uses the [published targets](paper_targets.json)
for comparisons at matching checkpoints.

The runner saves checkpoint statistics and final per-run values. To keep full
trajectories for your own experiment, use the library's repeated-run API.
[Monte Carlo guide](../docs/monte_carlo.md)

For a collection stored under `outputs/papers/`, generate an assessment and
additional figures from saved statistics.

```bash
python experiments/assess.py outputs/papers
python experiments/illustrate.py outputs/papers
```

The [DSSAT datasets](data/README.md) are bundled inputs for the crop examples.
