# Multi-armed bandits with guaranteed revenue per arm

Compare policies with per-arm revenue constraints on the Sinha instance.

From the repository root, run a small example with:

```bash
python experiments/revenue_2024/run.py --case sinha-instance \
  --horizon 200 --runs 5 --jobs 1 --output outputs/revenue_2024-example
```

Run the script with `--list` to see the available cases. Add `--paper-budget`
for the recipe's full horizons and set `--runs` for the desired number of
repetitions. Use a fresh output directory for a different budget.

[Paper](../../docs/references.md#revenue2024) · [Settings](config.json) · [Run options](../README.md)
