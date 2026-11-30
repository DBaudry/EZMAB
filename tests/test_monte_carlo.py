"""Independent trajectories must be replayable across execution backends."""

import builtins
import importlib.util
import json
import os
from pathlib import Path

import numpy as np
import pytest
from joblib import parallel_config

from ezmab import Bernoulli, NPTS, StationaryBandit, UCB, load_result, run_repeated
from ezmab.configuration import build_policy
from ezmab.simulation import run_objective_repeated

ROOT = Path(__file__).resolve().parents[1]


def extension_driver():
    spec = importlib.util.spec_from_file_location(
        "mc_extensions", ROOT / "experiments/validation/extensions/run.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize("n_jobs", [2, -1])
def test_parallel_stationary_matches_serial_seed_prefix_and_saved_replay(
    tmp_path, n_jobs
):
    env = StationaryBandit([Bernoulli(0.3), Bernoulli(0.7)])
    serial = run_repeated(env, lambda: NPTS(2), 35, 3, seed=51)
    parallel = run_repeated(env, lambda: NPTS(2), 35, 4, seed=51, n_jobs=n_jobs)
    for key in ("actions", "rewards", "pseudo_regret", "run_seeds"):
        np.testing.assert_array_equal(getattr(serial, key), getattr(parallel, key)[:3])
    loaded = load_result(parallel.save(tmp_path / "saved"))
    for key in ("actions", "rewards", "pseudo_regret", "run_seeds"):
        np.testing.assert_array_equal(getattr(loaded, key), getattr(parallel, key))
    assert loaded.execution == parallel.execution
    assert parallel.execution["n_jobs"] == n_jobs


def test_parallel_really_executes_in_worker_processes():
    from ezmab.simulation import ObjectiveResult

    def runner(env, policy, horizon, *, seed):
        return ObjectiveResult(
            np.zeros(horizon, dtype=int),
            np.zeros(horizon),
            {"worker_pid": np.full(horizon, os.getpid())},
            "worker",
            seed,
            {},
        )

    result = run_objective_repeated(runner, lambda: None, lambda: None, 2, 4, n_jobs=2)
    assert np.all(result.metrics["worker_pid"] != os.getpid())
    assert result.execution["workers"] == 2


@pytest.mark.parametrize(
    "problem",
    json.loads((ROOT / "experiments/validation/extensions/config.json").read_text())["problems"],
    ids=lambda p: p["name"],
)
def test_all_objective_settings_match_serial_and_round_trip(tmp_path, problem):
    driver = extension_driver()
    env, runner = driver.environment(problem, 16)
    if runner is driver.run:
        runner = driver.mean_runner
    recipe = dict(problem["policies"][-1])
    factory = lambda: build_policy(recipe, env.n_arms)
    serial = run_objective_repeated(runner, env, factory, 16, 3, seed=19)
    parallel = run_objective_repeated(runner, env, factory, 16, 3, seed=19, n_jobs=2)
    loaded = load_result(parallel.save(tmp_path / "saved"))
    assert loaded.objective == serial.objective
    assert loaded.settings == serial.settings
    for key in ("actions", "rewards", "run_seeds"):
        np.testing.assert_array_equal(getattr(serial, key), getattr(parallel, key))
        np.testing.assert_array_equal(getattr(loaded, key), getattr(parallel, key))
    for key in serial.metrics:
        np.testing.assert_array_equal(serial.metrics[key], parallel.metrics[key])
        np.testing.assert_array_equal(loaded.metrics[key], parallel.metrics[key])
    if hasattr(env, "time"):
        assert env.time == 0


@pytest.mark.parametrize("n_jobs", [1, 2])
def test_mutable_arms_are_isolated_and_factory_is_supported(n_jobs):
    class CountingArm:
        mean = 0.5

        def __init__(self):
            self.count = 0

        def sample(self, rng):
            self.count += 1
            return self.count

    env = StationaryBandit([CountingArm()])
    factory = lambda: UCB(1)
    copied = run_repeated(env, factory, 5, 3, n_jobs=n_jobs)
    constructed = run_repeated(
        lambda: StationaryBandit([CountingArm()]), factory, 5, 3, n_jobs=n_jobs
    )
    np.testing.assert_array_equal(copied.rewards, np.tile(np.arange(1, 6), (3, 1)))
    np.testing.assert_array_equal(copied.rewards, constructed.rewards)
    assert env.arms[0].count == 0


def test_backend_can_be_overridden_by_caller():
    env = StationaryBandit([Bernoulli(0.5)])
    with parallel_config(backend="threading"):
        result = run_repeated(env, lambda: UCB(1), 5, 2, n_jobs=2)
    np.testing.assert_array_equal(result.actions, np.zeros((2, 5)))


@pytest.mark.parametrize(
    "value,error",
    [(0, ValueError), (-2, ValueError), (True, TypeError), (1.5, TypeError)],
)
def test_invalid_worker_count_fails_before_simulation(value, error):
    with pytest.raises(error, match="n_jobs"):
        run_repeated(
            StationaryBandit([Bernoulli(1)]), lambda: UCB(1), 1, 2, n_jobs=value
        )


def test_worker_errors_reach_the_caller():
    def broken():
        raise ValueError("a meaningful policy error")

    with pytest.raises(ValueError, match="meaningful policy error"):
        run_repeated(StationaryBandit([Bernoulli(1)]), broken, 3, 2, n_jobs=2)


def test_serial_needs_no_joblib_and_parallel_error_explains_extra(monkeypatch):
    real_import = builtins.__import__

    def without_joblib(name, *args, **kwargs):
        if name == "joblib":
            raise ImportError("not installed")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", without_joblib)
    env = StationaryBandit([Bernoulli(1)])
    run_repeated(env, lambda: UCB(1), 2, 2)
    with pytest.raises(ImportError, match=r"ezmab\[parallel\]"):
        run_repeated(env, lambda: UCB(1), 2, 2, n_jobs=2)


def test_legacy_result_and_corruption_checks(tmp_path):
    result = run_repeated(StationaryBandit([Bernoulli(1)]), lambda: UCB(1), 0, 1)
    directory = result.save(tmp_path / "saved")
    path = directory / "metadata.json"
    metadata = json.loads(path.read_text())
    metadata.pop("execution")
    path.write_text(json.dumps(metadata))
    assert load_result(directory).execution == {}
    metadata["run_seeds"] = [0]
    path.write_text(json.dumps(metadata))
    with pytest.raises(ValueError, match="run_seeds"):
        load_result(directory)
    metadata["schema_version"] = 999
    path.write_text(json.dumps(metadata))
    with pytest.raises(ValueError, match="schema"):
        load_result(directory)
