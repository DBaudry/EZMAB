# Optimal Thompson Sampling strategies for support-aware CVaR bandits

Compare M-CVTS and UCB baselines on five randomized multinomial arms.

From the repository root, run a small example with:

```bash
python experiments/cvar_2021/run.py --case random-multinomial-alpha-0.1 \
  --horizon 200 --runs 5 --jobs 1 --output outputs/cvar_2021-example
```

Run the script with `--list` to see the available cases. Add `--paper-budget`
for the recipe's full horizons and set `--runs` for the desired number of
repetitions. Use a fresh output directory for a different budget.

[Paper](../../docs/references.md#cvar2021) · [Settings](config.json) · [Run options](../README.md)
