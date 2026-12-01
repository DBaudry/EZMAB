# On Limited-Memory Subsampling Strategies for Bandits

Compare policies on a piecewise-stationary Bernoulli bandit. Short runs rescale the change points with the horizon.

From the repository root, run a small example with:

```bash
python experiments/limited_memory_2021/run.py --case bernoulli-changes \
  --horizon 200 --runs 5 --jobs 1 --output outputs/limited_memory_2021-example
```

Run the script with `--list` to see the available cases. Add `--paper-budget`
for the recipe's full horizons and set `--runs` for the desired number of
repetitions. Use a fresh output directory for a different budget.

[Paper](../../docs/references.md#limited2021) · [Settings](config.json) · [Run options](../README.md)
