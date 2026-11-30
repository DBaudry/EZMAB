# Stationary subsampling comparison

This experiment compares UCB, Thompson sampling, RB-SDA, and LB-SDA on one Bernoulli and one Gaussian problem. The arm parameters come from the first Bernoulli and Gaussian settings in the historical [NeurIPS 2020 driver](../../Context/Sub-Sampling-Dueling-Algorithms-Neurips20/__main__.py). The run sizes here are a small reproducible comparison, rather than the complete paper experiments.

## Run

After installing the package, run from the repository root:

```bash
python3 experiments/subsampling/run.py --output outputs/subsampling-comparison
```

The [configuration](config.json) specifies 2,000 pulls, 80 independent repetitions, seed 42, no forced exploration, and the historical RB block range. This is the standard budget for reproduction experiments. Automated checks use smaller budgets. A smaller check is:

```bash
python3 experiments/subsampling/run.py --horizon 60 --runs 2 --seed 42 \
    --output outputs/subsampling-small
```

Use a fresh output directory for each invocation. Existing directories are rejected. `--config` selects another JSON configuration; `--horizon`, `--runs` (or `--repetitions`), and `--seed` override its run settings.

Supported reward models are Bernoulli probabilities and Gaussian means/standard deviations. UCB uses exploration scale 1 for Bernoulli rewards and the largest specified standard deviation for Gaussian rewards. Gaussian Thompson sampling receives the specified observation variances. Both SDA methods accept the named forced-exploration settings `none` and `sqrt_log`; set `rb_include_last_block` to true only when intentionally changing the historical RB sampler.

## Results and reproducibility

The output directory contains:

```text
config.json                             # Effective configuration, including overrides
summary.json                            # Final means and standard errors for all methods
bernoulli_two_arms/
    ucb/metadata.json
    ucb/trajectories.npz
    thompson/...
    rb_sda/...
    lb_sda/...
gaussian_two_arms/...
```

Each NPZ contains numeric `actions`, `rewards`, and cumulative `pseudo_regret` arrays with axes `(repetition, pull)`, plus `run_seeds`. JSON metadata records the problem, policy settings, parent and repetition seeds, final summary, Python/NumPy/package versions, and a hash of the package's Python source. Load trajectories using `np.load(path, allow_pickle=False)`.

Repetitions use independent child seeds. All policies receive the same list of repetition seeds, but different action sequences do not yield identical per-arm reward histories. Sample standard errors use `ddof=1`; uncertainty is undefined for one repetition and is saved as JSON null. An individual repetition can be replayed by passing its recorded seed to `run` with the recorded environment and policy parameters.

The earlier validation run used 2,000 pulls, 20 repetitions, and seed 42 with the same problem and policy settings. It produced these mean final pseudo-regrets (standard errors in parentheses); these are not results from the new 80-repetition default:

| Problem | UCB | Thompson sampling | RB-SDA | LB-SDA |
| --- | --- | --- | --- | --- |
| Bernoulli means [0.9, 0.8] | 37.50 (2.07) | 7.40 (1.27) | 5.24 (0.77) | 7.28 (0.94) |
| Gaussian means [0, 0.5], stds [1, 1] | 25.57 (2.09) | 15.35 (2.15) | 17.73 (2.37) | 17.12 (2.64) |

These two cases demonstrate the comparison workflow; they do not establish an overall ranking of the methods. Results may differ across incompatible numerical-library versions; the generated metadata identifies the local implementation and environment.

## Historical validation

The test suite includes 108 frozen action/reward traces generated from the original RB-SDA and LB-SDA methods, tracker, and leader helper. Cases cover Bernoulli, Gaussian, and tied rewards; three exploration settings; and complete/partial rounds. The generator adapts only the legacy RNG calls to the policy Generator and supplies fixed per-arm rewards, allowing direct decisions to be compared independently of reward sampling changes.

The fixture is checked in under [tests/fixtures](../../tests/fixtures/subsampling_reference.json), so normal tests and wheel tests require no `Context/` checkout. To regenerate it from the unchanged historical sources for review:

```bash
python3 tools/generate_sda_reference.py --output /tmp/subsampling_reference.json
```

The generator records source hashes and executes only selected inspected definitions; it does not run historical imports or experiment drivers. See the [migration record](../../docs/migration.md) for preserved rules and intentional changes.
