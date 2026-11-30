# Extension comparisons

The configuration covers lower-tail CVaR, extreme rewards, changing environments,
independent Bayesian policies, linear and finite latent models, and minimum-revenue
allocations. Every run counts actual reward samples, including partial SDA batches.

```bash
python experiments/validation/extensions/run.py --output outputs/extensions
python experiments/validation/extensions/run.py --horizon 30 --runs 2 --output outputs/extensions-smoke
python experiments/validation/extensions/run.py --policy CVaRNPTS --policy QoMaxSDA --output outputs/selected-extensions
```

Defaults are **2,000 pulls × 80 independent repetitions**. Use `--objective cvar`
(or `extreme`, `nonstationary`, `mean`, `linear`, `finite_model`, `revenue`) to
filter problems. Policy filters can be repeated. A configuration can include one
recipe per policy class per problem; use separate problem names for variants.
The environment's change points are fractions of the effective horizon, so smoke
runs still include a switch.

Use `--jobs 4` or `--jobs -1` for parallel independent trajectories, after
installing `ezmab[parallel]`. All objective runners share the same deterministic
execution backend; worker count does not change the result. See the
[Monte Carlo guide](../../../docs/monte_carlo.md). The [plotting helpers](../../../docs/plotting.md)
read saved results directly, including vector metrics with an explicit arm:

```bash
python examples/plot_results.py outputs/extensions/lower-tail --metric cvar_pseudo_regret \
  --output outputs/cvar-regret.svg
python examples/plot_results.py outputs/extensions/pareto-maxima --metric running_maximum \
  --statistic median --band quantile --output outputs/extreme-maxima.pdf
```

Each problem/policy directory contains numeric `trajectories.npz` and
`metadata.json`: recipes, independent seeds, software versions, source hash, and
objective settings. The parent records the effective configuration and final
means/sample standard errors. Existing output directories are refused.

CVaR is the average of the **worst alpha mass of rewards**, including partial
atoms. Its pseudo-regret compares arm CVaRs. Extreme results report running maxima,
not mean-reward regret. Changing environments use dynamic pseudo-regret. Revenue
results record allocations, per-arm received revenue, shortfall, and a **signed**
reward gap to a feasible stationary allocation: an unconstrained learner can
exceed that comparator while violating its revenue targets.

These are executable validation scenarios, not claims to reproduce every paper
figure. In particular, heavy-tailed maxima have large Monte Carlo uncertainty;
compare distributions of maxima as well as their means before drawing conclusions.
