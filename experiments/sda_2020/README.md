# Sub-sampling for Efficient Non-Parametric Bandit Exploration

Compare Thompson sampling and subsampling policies on a Bernoulli bandit.

From the repository root, run a small example with:

```bash
python experiments/sda_2020/run.py --case bernoulli-1 \
  --horizon 200 --runs 5 --jobs 1 --output outputs/sda_2020-example
```

Run the script with `--list` to see the available cases. Add `--paper-budget`
for the recipe's full horizons and set `--runs` for the desired number of
repetitions. Use a fresh output directory for a different budget.

[Paper](../../docs/references.md#sda2020) · [Settings](config.json) · [Run options](../README.md)
