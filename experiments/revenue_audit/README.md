# Revenue paper comparison

Run the archived LagrangeBwK adaptation, its corrected covering implementation,
and BanditQ on three fixed Bernoulli problems:

```bash
python experiments/revenue_audit/run.py --output outputs/revenue-comparison
```

Defaults are 2,000 pulls, 80 repetitions, seed 42. Each policy receives the same
seed list, with separate policy and reward random streams. Output includes
portable trajectories, parameters, source/software hashes, standard errors and
paired before/after differences. Existing output directories are rejected.

Expected revenue uses reference means only for evaluation. Pathwise shortfalls,
per-round metrics and the paper's long-term metrics are reported separately;
the latter apply positive parts after averaging across seeds.

See [the audit](../../docs/revenue-paper-audit.md) for the exact paper versions,
equations, provenance and limitations, and
[the saved comparison](../../docs/validation/revenue-paper-audit.json) for results.
