# A General Recipe for the Analysis of Randomized Multi-Armed Bandit Algorithms

Compare Thompson sampling, TS★ and MED on Gaussian arms.

From the repository root, run a small example with:

```bash
python experiments/randomized_2023/run.py --case gaussian-1 \
  --horizon 200 --runs 5 --jobs 1 --output outputs/randomized_2023-example
```

Run the script with `--list` to see the available cases. Add `--paper-budget`
for the recipe's full horizons and set `--runs` for the desired number of
repetitions. Use a fresh output directory for a different budget.

[Paper](../../docs/references.md#recipe2023) · [Settings](config.json) · [Run options](../README.md)
