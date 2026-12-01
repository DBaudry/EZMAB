# From Optimality to Robustness: Adaptive Re-Sampling Strategies in Stochastic Bandits

Compare Dirichlet sampling and Gaussian baselines on Gaussian mixture rewards.

From the repository root, run a small example with:

```bash
python experiments/dirichlet_2021/run.py --case gaussian-mixture \
  --horizon 200 --runs 5 --jobs 1 --output outputs/dirichlet_2021-example
```

Run the script with `--list` to see the available cases. Add `--paper-budget`
for the recipe's full horizons and set `--runs` for the desired number of
repetitions. Use a fresh output directory for a different budget.

[Paper](../../docs/references.md#dirichlet2021) · [Settings](config.json) · [Run options](../README.md)
