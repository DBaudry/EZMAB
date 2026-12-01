# Fast Asymptotically Optimal Algorithms for Non-Parametric Stochastic Bandits

Compare empirical, fast and online divergence policies with other baselines on Bernoulli arms.

From the repository root, run a small example with:

```bash
python experiments/fast_nonparametric_2023/run.py --case bernoulli-center \
  --horizon 200 --runs 5 --jobs 1 --output outputs/fast_nonparametric_2023-example
```

Run the script with `--list` to see the available cases. Add `--paper-budget`
for the recipe's full horizons and set `--runs` for the desired number of
repetitions. Use a fresh output directory for a different budget.

[Paper](../../docs/references.md#fast2023) · [Settings](config.json) · [Run options](../README.md)
