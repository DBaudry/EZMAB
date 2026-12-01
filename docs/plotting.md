# Plotting Monte Carlo experiments

Install `pip install -e '.[plot]'` for Matplotlib. Import helpers from
`ezmab.plotting`. They return Matplotlib axes, accept `ax=...` for subplot
layouts, and leave display and export to the caller. Styling uses an accessible
color palette, distinct line styles, light horizontal grids and readable labels.
Helpers restore global Matplotlib settings after use.

## Regret and named metrics

```python
from pathlib import Path

from ezmab.plotting import plot_regret

ax = plot_regret({"UCB": ucb_result, "TS": ts_result}, title="Bernoulli bandit")
output = Path("outputs")
output.mkdir(exist_ok=True)
ax.figure.savefig(output / "regret.svg", bbox_inches="tight")
```

The mapping values can also be saved result directories from the
[Monte Carlo example](../examples/monte_carlo.py).

```python
ax = plot_regret({
    "UCB": "outputs/monte-carlo/UCB",
    "TS": "outputs/monte-carlo/BernoulliThompsonSampling",
})
```

Use `plot_metric(results, "cvar_pseudo_regret")` for CVaR,
`"dynamic_pseudo_regret"` for changing environments, or `"running_maximum"` for
extreme rewards. All results also support `"rewards"` and `"cumulative_reward"`.
Vector metrics such as revenue shortfall require `arm=0` (zero-based); values are
not silently summed across arms. Each point summarizes independent repetitions
at that pull; it does not average over time.

| `band` | Meaning | Center |
| --- | --- | --- |
| `"se"` (default) | Mean ± one sample standard error, using `ddof=1` and dividing by √repetitions | Mean |
| `"ci"` | Student-t confidence interval for the mean at each pull; `confidence=.95` by default | Mean |
| `"std"` | Mean ± one sample standard deviation of trajectories | Mean |
| `"quantile"` | Empirical trajectory quantiles, `quantiles=(.1,.9)` by default | Mean or median |
| `None` | Center only | Mean or median |

Confidence intervals are **pointwise**, not simultaneous bands over the horizon.
They use independent trajectories and a finite-variance approximation; they do
not automatically justify comparisons between policies. One repetition has no
estimated sampling uncertainty, so helpers omit its band. No values are clipped
or smoothed. Quantile and standard deviation bands describe variation between
trajectories, rather than uncertainty in the Monte Carlo mean.

For extreme rewards with heavy tails, the mean and its standard error may be
unstable or mathematically undefined. A useful descriptive view is:

```python
from ezmab.plotting import plot_metric

ax = plot_metric(extreme_results, "running_maximum",
                 statistic="median", band="quantile", quantiles=(.1,.9))
```

## Individual trajectories, final distributions and allocation

```python
from ezmab.plotting import plot_trajectories, plot_final, plot_allocation

plot_trajectories(ts_result, max_trajectories=20)
plot_final({"UCB": ucb_result, "TS": ts_result})
plot_allocation(ts_result, n_arms=3)
```

The trajectory view selects evenly spaced repetition indices, drawing its mean
or median over **all** repetitions. The final-value view shows median/quartiles,
1.5-IQR whiskers, and all repetition points with deterministic horizontal jitter.
It also accepts `metric=...` and `arm=...`. `points=False` uses standard boxplot
outlier markers instead of all points.

Allocation curves are the mean cumulative empirical pull fractions calculated
from actions. Specify the total number of arms, including any never pulled.
They differ from the probability vectors used by revenue policies at each pull;
plot those with `plot_metric(results, "allocations", arm=...)`.

## Layout and export

```python
from pathlib import Path

import matplotlib.pyplot as plt
from ezmab.plotting import paper_style, plot_regret, plot_final

output = Path("outputs")
output.mkdir(exist_ok=True)
with paper_style():
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), layout="constrained")
    plot_regret(results, ax=axes[0], band="ci", title="Mean regret")
    plot_final(results, ax=axes[1], title="Final regret distribution")
    fig.savefig(output / "comparison.pdf")
    fig.savefig(output / "comparison.png", dpi=200)
plt.close(fig)
```

SVG and PDF preserve vector curves; PNG is convenient for previews. Use
`MPLBACKEND=Agg` in headless jobs. To plot a configured driver's saved output,
point the example CLI at **one problem directory**, containing its policy folders:

```bash
python examples/plot_results.py outputs/stationary/bounded --output outputs/regret.svg
python examples/plot_results.py outputs/cvar/lower-tail --metric cvar_pseudo_regret --output outputs/cvar.svg
python examples/plot_results.py outputs/extensions/pareto-maxima --metric running_maximum \
  --statistic median --band quantile --output outputs/maxima.pdf
```

The [complete example](../examples/monte_carlo.py) saves trajectories and a
two-panel comparison in SVG, PDF and PNG. See the [Monte Carlo guide](monte_carlo.md)
for parallel execution, reproducibility and memory costs.
