"""Repetition seeds, uncertainty estimates, and saved experiment integrity."""

import json

import numpy as np
import pytest

from ezmab import Bernoulli, LBSDA, StationaryBandit, UCB, run, run_repeated


def test_repetition_seeds_reproduce_individual_runs_and_stay_stable_when_extended():
    environment = StationaryBandit([Bernoulli(0.3), Bernoulli(0.7)])
    first = run_repeated(environment, lambda: LBSDA(2), 40, 3, seed=15)
    longer = run_repeated(environment, lambda: LBSDA(2), 40, 4, seed=15)
    np.testing.assert_array_equal(first.run_seeds, longer.run_seeds[:3])
    np.testing.assert_array_equal(first.actions, longer.actions[:3])
    assert len(set(first.run_seeds)) == 3
    for repetition, seed in enumerate(first.run_seeds):
        single = run(environment, LBSDA(2), 40, seed=int(seed))
        np.testing.assert_array_equal(first.actions[repetition], single.actions)
        np.testing.assert_array_equal(first.rewards[repetition], single.rewards)
        np.testing.assert_array_equal(first.pseudo_regret[repetition], single.pseudo_regret)


def test_mean_and_sample_standard_error_have_the_correct_axes():
    environment = StationaryBandit([Bernoulli(0.3), Bernoulli(0.7)])
    result = run_repeated(environment, lambda: UCB(2), 40, 4, seed=0)
    expected_mean = result.pseudo_regret.sum(axis=0) / 4
    expected_se = np.sqrt(((result.pseudo_regret - expected_mean) ** 2).sum(axis=0) / (3 * 4))
    np.testing.assert_allclose(result.mean_pseudo_regret, expected_mean)
    np.testing.assert_allclose(result.standard_error_pseudo_regret, expected_se)
    assert result.summary()["mean_final_pseudo_regret"] == pytest.approx(expected_mean[-1])
    assert result.summary()["final_pseudo_regret_standard_error"] == pytest.approx(expected_se[-1])


@pytest.mark.parametrize("repetitions", [1, 3])
def test_zero_horizon_and_single_repetition_uncertainty(repetitions):
    result = run_repeated(StationaryBandit([Bernoulli(1)]), lambda: UCB(1), 0, repetitions)
    assert result.actions.shape == (repetitions, 0)
    assert result.mean_pseudo_regret.shape == (0,)
    assert result.summary()["mean_final_pseudo_regret"] == 0
    assert result.summary()["mean_total_reward"] == 0
    se = result.summary()["final_pseudo_regret_standard_error"]
    assert se is None if repetitions == 1 else se == 0


def test_single_repetition_does_not_claim_zero_uncertainty():
    result = run_repeated(StationaryBandit([Bernoulli(1)]), lambda: UCB(1), 4, 1)
    assert np.all(np.isnan(result.standard_error_pseudo_regret))
    assert result.summary()["total_reward_standard_error"] is None


def test_saved_arrays_and_metadata_recover_the_experiment(tmp_path):
    result = run_repeated(StationaryBandit([Bernoulli(0.4)]), lambda: UCB(1), 10, 2, seed=9)
    directory = result.save(tmp_path / "result", metadata={"policy": "UCB", "means": [0.4]})
    with np.load(directory / "trajectories.npz", allow_pickle=False) as arrays:
        for key in ("actions", "rewards", "pseudo_regret", "run_seeds"):
            np.testing.assert_array_equal(arrays[key], getattr(result, key))
    metadata = json.loads((directory / "metadata.json").read_text())
    assert metadata["experiment"] == {"policy": "UCB", "means": [0.4]}
    assert metadata["seed"] == 9
    assert metadata["run_seeds"] == [int(seed) for seed in result.run_seeds]
    assert metadata["summary"] == result.summary()
    assert metadata["trajectory_axes"] == ["repetition", "pull"]
    assert len(metadata["software"]["implementation_sha256"]) == 64
    assert isinstance(metadata["software"]["ezmab"], str)
    with pytest.raises(FileExistsError):
        result.save(directory)


def test_unserializable_metadata_is_rejected_before_creating_files(tmp_path):
    result = run_repeated(StationaryBandit([Bernoulli(1)]), lambda: UCB(1), 0, 1)
    directory = tmp_path / "invalid"
    with pytest.raises(ValueError):
        result.save(directory, metadata={"invalid": np.nan})
    assert not directory.exists()


@pytest.mark.parametrize("repetitions,error", [(0, ValueError), (-1, ValueError), (1.2, TypeError)])
def test_invalid_repetition_counts(repetitions, error):
    with pytest.raises(error):
        run_repeated(StationaryBandit([Bernoulli(1)]), lambda: UCB(1), 1, repetitions)
