# Monte Carlo experiments

The unit of parallel work is a complete trajectory: a fresh policy learns from
one independent reward stream for a fixed number of pulls. Policies are compared
in the parent process, while trajectories for each policy run across workers.
Both repeated runners default to serial execution and accept `n_jobs=1`, `-1`
(all available CPUs), or a positive worker count. Install the optional backend
with `pip install -e '.[parallel]'`.

## Stationary expected reward

```python
from ezmab import Bernoulli, BernoulliThompsonSampling, StationaryBandit, run_repeated

def main():
    bandit = StationaryBandit([Bernoulli(.3), Bernoulli(.5), Bernoulli(.7)])
    result = run_repeated(
        bandit, lambda: BernoulliThompsonSampling(3),
        horizon=1000, repetitions=300, seed=42, n_jobs=4,
    )
    print(result.summary())
    result.save("outputs/ts", metadata={
        "policy": "BernoulliThompsonSampling", "means": [.3, .5, .7],
    })

if __name__ == "__main__":
    main()
```

Each call to the policy factory must return a fresh policy. An environment
instance is deep-copied for each repetition, including in serial execution, so
mutable arms and environment clocks cannot leak between trajectories. For custom
environments that cannot be deep-copied, pass a zero-argument factory instead:
`run_repeated(lambda: make_bandit(), make_policy, 1000, 300, n_jobs=4)`.
The factory must construct a fresh environment each time. Custom policies and
arms should draw all randomness from the supplied generator.

## Other objectives

The same backend supports CVaR, extreme rewards, changing environments and revenue
constraints, using their respective objective runners:

```python
from ezmab import Bernoulli, CVaRBandit, CVaRNPTS, run_cvar, run_objective_repeated

result = run_objective_repeated(
    run_cvar,
    CVaRBandit([Bernoulli(.8), Bernoulli(.95)], alpha=.2),
    lambda: CVaRNPTS(2, alpha=.2),
    horizon=1000, repetitions=300, seed=42, n_jobs=4,
)
mean = result.mean("cvar_pseudo_regret")
se = result.standard_error("cvar_pseudo_regret")
```

Put process-parallel calls inside a `__main__` guard in scripts. Interactive
notebooks can call the runners directly. The default process backend serializes
lambda factories and locally defined Python classes. Exceptions in workers are
raised in the caller. Linear and finite-model environments use `run_repeated`
for mean-reward regret; Bayesian policies use the runner for their environment.

## Randomness and replay

A root `SeedSequence(seed)` assigns a child seed to each repetition before any
work is submitted. Each single-trajectory runner then splits its seed into
independent reward and policy streams. Results are collected in repetition order.
For deterministic custom components using these streams, serial and parallel
execution give identical actions, rewards and metrics on the same software stack.

Changing `repetitions` preserves the existing prefix. Running the same call twice
repeats the same trajectories; it does not generate a new independent batch.
Use a different root seed for a separate experiment. Identical root seeds across
policies do **not** provide common per-arm reward tapes once actions differ.
Floating-point behavior and random generators can change between dependency
versions; saved software metadata records the implementation used.

```python
from ezmab import load_result, run

saved = load_result("outputs/ts")
single = run(bandit, BernoulliThompsonSampling(3), saved.horizon,
             seed=int(saved.run_seeds[17]))
```

`load_result` reads either repeated result type, including existing schema 1
files. Files contain numeric NPZ arrays and JSON metadata; loading does not
execute recipes or deserialize pickle. Supply explicit policy/environment
parameters when saving: arbitrary factories cannot be reconstructed automatically.
The metadata records requested workers, effective workers and executor, alongside
seeds, software versions and package-source hash. Existing result directories are
rejected to avoid overwriting runs.

## Performance and memory

Parallel execution defaults to joblib's process backend. Worker startup and
serialization cost can outweigh the gain for tiny experiments; use one worker
for smoke checks. Pool reuse reduces startup costs across repeated comparisons.
Available CPUs account for joblib's operating-system CPU limits, and the number
of workers is capped by the repetition count.

The backend remains configurable. For expensive linear algebra, for example:

```python
from joblib import parallel_config

with parallel_config(backend="loky", inner_max_num_threads=1):
    result = run_repeated(bandit, make_policy, 1000, 300, n_jobs=4)
```

Avoid nesting another process pool around a runner with `n_jobs=-1`. Choose
either parallel problem/policy comparisons or parallel repetitions. A caller can
override the backend using `parallel_config`; Python-heavy policy loops generally
benefit from processes. Threaded custom factories must also avoid shared state.

Full trajectories remain in memory. A stationary result uses roughly
`24 × repetitions × horizon` bytes for its three main arrays: about 7.2 MB for
300 × 1,000, plus seeds and execution overhead. Objective results may include
several arrays with an additional arm axis. Each worker also holds its own policy
history and environment. Results are consumed as an ordered stream into output
arrays; worker transport can buffer completed trajectories. This API does not
yet provide disk-backed arrays or summary-only execution.

## Configured experiments

All four drivers accept `--jobs`, with the same trajectory-level execution:

```bash
python experiments/validation/subsampling/run.py --runs 300 --horizon 1000 --jobs 4 --output outputs/subsampling
python experiments/validation/stationary_families/run.py --runs 300 --horizon 1000 --jobs 4 --output outputs/stationary
python experiments/validation/extensions/run.py --runs 300 --horizon 1000 --jobs 4 --objective cvar --output outputs/cvar
python experiments/validation/revenue_audit/run.py --runs 300 --horizon 1000 --jobs 4 --output outputs/revenue
```

Workers return numeric trajectories; the parent writes result files and summaries.
See the [plotting guide](plotting.md) to compare saved experiments.
