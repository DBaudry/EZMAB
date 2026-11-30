# Stationary subsampling comparison

Compare UCB, Thompson sampling, RB-SDA and LB-SDA on two fully specified problems:

| Problem | Arm means | Additional parameters |
| --- | --- | --- |
| Bernoulli | 0.9, 0.8 | Binary rewards |
| Gaussian | 0.0, 0.5 | Standard deviations 1.0, 1.0 |

## Run

After installing the package, run from the repository root:

```bash
python experiments/validation/subsampling/run.py --output outputs/subsampling-comparison
```

The [configuration](config.json) specifies 2,000 pulls, 80 independent repetitions,
seed 42 and no forced exploration. For a smoke check:

```bash
python experiments/validation/subsampling/run.py --horizon 60 --runs 2 --seed 42 \
  --output outputs/subsampling-small
```

`--config` selects another JSON configuration; `--horizon`, `--runs` (or
`--repetitions`) and `--seed` override its run settings. Use a fresh output
directory for each invocation.

Add `--jobs 4` or `--jobs -1` to parallelize independent trajectories after
installing `ezmab[parallel]`. Seeds and results are identical to serial execution.
See the [Monte Carlo guide](../../../docs/monte_carlo.md) and
[plotting helpers](../../../docs/plotting.md). To plot a saved problem:

```bash
python examples/plot_results.py outputs/subsampling-comparison/bernoulli_two_arms \
  --output outputs/subsampling-regret.svg
```

UCB uses exploration scale 1 for Bernoulli rewards and the largest specified
standard deviation for Gaussian rewards. Gaussian TS receives the specified
observation variances. SDA methods accept forced-exploration settings `none` and
`sqrt_log`. `rb_include_last_block=true` includes the final valid leader block;
the default is false.

## Results and reproducibility

The output contains the effective `config.json`, a `summary.json` with means and
sample standard errors, and a subdirectory for each problem/policy pair. Each
pair has `metadata.json` and `trajectories.npz`. The numeric arrays contain
`actions`, `rewards`, `pseudo_regret` and `run_seeds`, with trajectories indexed
by `(repetition,pull)`. Load a pair with `ezmab.load_result(directory)` or inspect
the arrays directly with `np.load(path,allow_pickle=False)`.

Metadata records parameters, seeds, software versions and an implementation
hash. All policies receive the same repetition seeds, with separate reward and
decision streams. Different actions can produce different per-arm reward tapes.
Sample standard errors use `ddof=1`; one repetition has undefined uncertainty.
Recorded seeds and parameters allow individual repetitions to be replayed.

## Regression cases

The [checked-in fixture](../../../tests/fixtures/subsampling_reference.json) contains
108 frozen action/reward cases for Bernoulli, Gaussian and tied rewards, three
exploration settings, and complete or partial rounds. Each case includes its
inputs and expected outputs and executes directly against the installed package.
