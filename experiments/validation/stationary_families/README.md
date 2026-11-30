# Stationary policy families

This comparison runs the migrated NPTS, Dirichlet dueling, KL-UCB, IMED/MED,
Thompson and gradient policies through the shared simulator. The configuration
sets **2,000 pulls and 80 independent repetitions**, with separate bounded and
Gaussian problems and explicit policy assumptions.

```bash
python3 experiments/validation/stationary_families/run.py --output outputs/stationary-families
```

Add `--jobs 4` or `--jobs -1` for parallel trajectories (`ezmab[parallel]`).
Worker count does not change trajectories or seeds. See the
[Monte Carlo guide](../../../docs/monte_carlo.md) and [plotting guide](../../../docs/plotting.md).
For example, plot saved bounded results without rerunning policies:

```bash
python examples/plot_results.py outputs/stationary-families/bounded \
  --output outputs/bounded-regret.svg
```

The default bounded NPTS recipe explicitly records **anchor 1, support [0,1]**.
Gaussian TS records observation variance 1 and **improper prior precision 0**.
Bernoulli KL-UCB receives a Bernoulli divergence; Gaussian KL-UCB/IMED/MED use
their default unit-variance Gaussian divergences. These assumptions are not
inferred from the environment.

Recipes select public constructors, nested components and reward laws; there is
no expression evaluation or dynamic module loading. See [config.json](config.json)
and [the component architecture](../../../docs/architecture.md).

For a small smoke run or a selected comparison:

```bash
python3 experiments/validation/stationary_families/run.py --horizon 30 --runs 2 \
  --output outputs/stationary-families-smoke
python3 experiments/validation/stationary_families/run.py --policy NPTS --policy IMED \
  --policy GaussianThompsonSampling --policy RDS --policy SGB \
  --output outputs/stationary-families-validation
```

Each output directory contains the effective JSON configuration, a summary and
per-policy numeric trajectories, child seeds, sample standard errors, explicit
model recipes, software versions and package-source hash. Existing directories
are rejected. Filters are recorded in the effective configuration. Policies
are compared with the same parent seed, which does not imply a shared per-arm
reward tape after their decisions differ.

The optional CVXPY moment solvers are tested on small analytic cases and short
trajectories. They are deliberately absent from this routine comparison because
they solve an optimization problem at many policy decisions. This experiment
checks execution and comparative behavior; it does not reproduce a particular
paper's full figure or establish performance guarantees.

The local `outputs/stationary-families-validation/` run completed with seed 42,
2,000 pulls and 80 repetitions per pair:

| Problem | Policy | Mean final pseudo-regret | Standard error |
| --- | --- | ---: | ---: |
| Bounded | NPTS | 9.023 | 0.338 |
| Bounded | RDS | 26.123 | 0.277 |
| Bounded | SGB | 50.205 | 1.658 |
| Gaussian | GaussianThompsonSampling | 40.361 | 3.321 |
| Gaussian | IMED | 39.191 | 1.945 |
| Gaussian | RDS | 48.547 | 1.558 |
| Gaussian | SGB | 56.232 | 2.178 |

That is 560 independent policy runs and 1,120,000 executed pulls. The full
18-pair default configuration is covered by a shorter automated smoke test.
