# Does Stochastic Gradient really succeed for bandits?

Compare SGB learning rates on a two-arm bandit.

From the repository root, run a small example with:

```bash
python experiments/gradient_2025/run.py --case two-arm-critical-rate \
  --horizon 200 --runs 5 --jobs 1 --output outputs/gradient_2025-example
```

Run the script with `--list` to see the available cases. Add `--paper-budget`
for the recipe's full horizons and set `--runs` for the desired number of
repetitions. Use a fresh output directory for a different budget.

[Paper](../../docs/references.md#sgb2025) · [Settings](config.json) · [Run options](../README.md)
