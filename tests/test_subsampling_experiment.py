"""The comparison driver records effective settings and recoverable results."""

import json
from pathlib import Path
import runpy
import sys

import numpy as np
import pytest

DRIVER = Path(__file__).resolve().parents[1] / "experiments/validation/subsampling/run.py"


def test_driver_saves_overrides_all_policies_and_consistent_summaries(
    tmp_path, monkeypatch
):
    output = tmp_path / "comparison"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            str(DRIVER),
            "--horizon",
            "15",
            "--runs",
            "2",
            "--seed",
            "5",
            "--jobs",
            "2",
            "--output",
            str(output),
        ],
    )
    runpy.run_path(str(DRIVER), run_name="__main__")
    config = json.loads((output / "config.json").read_text())
    assert (config["horizon"], config["repetitions"], config["seed"]) == (15, 2, 5)
    summaries = json.loads((output / "summary.json").read_text())
    assert len(summaries) == 8
    assert {summary["policy"] for summary in summaries} == {
        "ucb",
        "thompson",
        "rb_sda",
        "lb_sda",
    }
    for summary in summaries:
        directory = output / summary["problem"] / summary["policy"]
        metadata = json.loads((directory / "metadata.json").read_text())
        with np.load(directory / "trajectories.npz", allow_pickle=False) as arrays:
            assert arrays["actions"].shape == (2, 15)
            assert summary["mean_final_pseudo_regret"] == pytest.approx(
                arrays["pseudo_regret"][:, -1].mean()
            )
        assert metadata["seed"] == 5
        assert metadata["execution"]["n_jobs"] == 2
        assert metadata["summary"]["horizon"] == 15
    with pytest.raises(SystemExit) as error:
        runpy.run_path(str(DRIVER), run_name="__main__")
    assert error.value.code == 2


def test_driver_rejects_mismatched_gaussian_parameters_before_writing(
    tmp_path, monkeypatch
):
    config = tmp_path / "config.json"
    default = json.loads(DRIVER.with_name("config.json").read_text())
    default["problems"] = [
        {
            "name": "invalid",
            "distribution": "gaussian",
            "means": [0, 1],
            "stds": [1],
        }
    ]
    config.write_text(json.dumps(default))
    output = tmp_path / "comparison"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            str(DRIVER),
            "--config",
            str(config),
            "--output",
            str(output),
        ],
    )
    with pytest.raises(SystemExit) as error:
        runpy.run_path(str(DRIVER), run_name="__main__")
    assert error.value.code == 2
    assert not output.exists()
