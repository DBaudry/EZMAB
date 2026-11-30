"""Exercise the full configured driver, persistence and recipe construction."""

import importlib.util
import json
from pathlib import Path
import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]


def driver():
    spec = importlib.util.spec_from_file_location(
        "extensions_driver", ROOT / "experiments/validation/extensions/run.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize("n_jobs", [1, 2])
def test_all_extension_recipes_and_outputs(tmp_path, n_jobs):
    config = json.loads((ROOT / "experiments/validation/extensions/config.json").read_text())
    config.update(horizon=12, runs=2)
    results = driver().execute(config, tmp_path / "results", n_jobs=n_jobs)
    assert len(results) == sum(len(p["policies"]) for p in config["problems"])
    for result in results:
        directory = tmp_path / "results" / result["problem"] / result["policy"]
        with np.load(directory / "trajectories.npz", allow_pickle=False) as stored:
            assert stored["actions"].shape == (2, 12)
        metadata = json.loads((directory / "metadata.json").read_text())
        assert metadata["software"]["implementation_sha256"]
        assert metadata["execution"]["n_jobs"] == n_jobs
        assert metadata["experiment"]["policy"]["policy"] == result["policy"]
    with pytest.raises(FileExistsError):
        driver().execute(config, tmp_path / "results")
    with pytest.raises(ValueError, match="no configured"):
        driver().execute(config, tmp_path / "absent", selected_policies=["Missing"])
    assert not (tmp_path / "absent").exists()
