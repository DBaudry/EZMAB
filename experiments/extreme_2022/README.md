# Efficient Algorithms for Extreme Bandits

Compare policies that aim to collect the largest reward. The runner tunes horizon-dependent policies separately at each horizon.

From the repository root, run a small example with:

```bash
python experiments/extreme_2022/run.py --case extreme-1 \
  --horizon 200 --runs 5 --jobs 1 --output outputs/extreme_2022-example
```

Run the script with `--list` to see the available cases. Add `--paper-budget`
for the recipe's full horizons and set `--runs` for the desired number of
repetitions. Use a fresh output directory for a different budget.

[Paper](../../docs/references.md#extreme2022) · [Settings](config.json) · [Run options](../README.md)
