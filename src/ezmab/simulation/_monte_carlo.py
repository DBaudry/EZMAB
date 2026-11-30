"""Shared, ordered Monte Carlo execution for all objectives."""

from copy import deepcopy

import numpy as np

from .._validation import integer


def _simulate(runner, environment, policy_factory, horizon, seed):
    # Isolate mutable arms and environment clocks even in serial execution.
    is_instance = hasattr(environment, "pull") and not isinstance(environment, type)
    fresh = deepcopy(environment) if is_instance else environment()
    return runner(fresh, policy_factory(), horizon, seed=int(seed))


def repetitions(runner, environment, policy_factory, horizon, count, seed, n_jobs):
    """Return seeds, execution metadata and an ordered stream of results."""
    horizon = integer(horizon, "horizon")
    count = integer(count, "repetitions", minimum=1)
    seed = integer(seed, "seed")
    n_jobs = integer(n_jobs, "n_jobs", minimum=-1)
    if n_jobs == 0:
        raise ValueError("n_jobs must be -1 or a positive integer")
    if not callable(policy_factory):
        raise TypeError("policy_factory must be callable")
    if not hasattr(environment, "pull") and not callable(environment):
        raise TypeError("environment must be a bandit or a factory returning one")
    seeds = np.array(
        [
            s.generate_state(1, dtype=np.uint64)[0]
            for s in np.random.SeedSequence(seed).spawn(count)
        ],
        dtype=np.uint64,
    )
    workers = 1
    if n_jobs != 1:
        try:
            from joblib import Parallel, delayed, effective_n_jobs
        except ImportError as exc:
            raise ImportError(
                "Parallel experiments require joblib: pip install 'ezmab[parallel]'"
            ) from exc
        workers = min(count, effective_n_jobs(n_jobs))
    execution = {
        "n_jobs": n_jobs,
        "workers": workers,
        "executor": "serial" if workers == 1 else "joblib",
    }
    if workers == 1:
        results = (
            _simulate(runner, environment, policy_factory, horizon, s) for s in seeds
        )
    else:
        # A soft preference lets callers override the backend with parallel_config.
        # Consume results in submission order without explicitly retaining and
        # stacking a second full collection of trajectories in the parent.
        results = Parallel(
            n_jobs=workers,
            prefer="processes",
            return_as="generator",
            pre_dispatch="n_jobs",
        )(
            delayed(_simulate)(runner, environment, policy_factory, horizon, s)
            for s in seeds
        )
    return seeds, execution, results
