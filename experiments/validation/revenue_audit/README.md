# Revenue paper comparison

Compare LagrangeBwK with and without normalized covering-game updates,
and BanditQ on three fixed Bernoulli problems:

```bash
python experiments/validation/revenue_audit/run.py --output outputs/revenue-comparison
```

Defaults are 2,000 pulls, 80 repetitions, seed 42. Each policy receives the same
seed list, with separate policy and reward random streams. Output includes
portable trajectories, parameters, source/software hashes, standard errors and
paired differences. Existing output directories are rejected.

Add `--jobs 4` or `--jobs -1` for trajectory workers (`ezmab[parallel]`), preserving
all seeds and paired comparisons. See the [Monte Carlo guide](../../../docs/monte_carlo.md)
and [plotting guide](../../../docs/plotting.md). Revenue vector metrics require an arm:

```bash
python examples/plot_results.py outputs/revenue-comparison/uniform-infeasible \
  --metric expected_revenue_shortfall --arm 0 --output outputs/revenue-shortfall.svg
```

Expected revenue uses reference means only for evaluation. Pathwise shortfalls,
per-round metrics and the paper's long-term metrics are reported separately;
the latter apply positive parts after averaging across seeds.

See [the audit](../../../docs/revenue-paper-audit.md) for the equations,
metric definitions and limitations, and
[the saved comparison](../../../docs/validation/revenue-paper-audit.json) for results.
