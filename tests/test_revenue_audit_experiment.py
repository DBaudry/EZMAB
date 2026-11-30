"""The independent revenue comparison is reproducible and has explicit metrics."""

import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]


def driver():
    spec = importlib.util.spec_from_file_location(
        "revenue_audit", ROOT / "experiments/validation/revenue_audit/run.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize("n_jobs", [1, 2])
def test_revenue_audit_driver_outputs_and_aggregate_metrics(tmp_path, n_jobs):
    module = driver()
    output = tmp_path / "audit"
    report = module.execute(output, horizon=12, runs=2, seed=42, n_jobs=n_jobs)
    assert len(report["results"]) == 9
    assert len(report["paired_changes"]) == 3
    assert json.loads((output / "summary.json").read_text()) == report
    for row in report["results"]:
        location = output / row["problem"] / row["policy"]
        with np.load(location / "trajectories.npz", allow_pickle=False) as data:
            assert data["actions"].shape == (2, 12)
            mean_received = data["cumulative_expected_revenue"][:, -1].mean(axis=0)
        violation = np.maximum(
            0, 12 * np.array(row["minimum_revenues"]) - mean_received
        )
        np.testing.assert_allclose(
            row["paper_aggregate_metrics"]["long_term_revenue_violation_per_arm"],
            violation,
        )
        metadata = json.loads((location / "metadata.json").read_text())
        assert metadata["software"] == report["software"]
        assert metadata["execution"]["n_jobs"] == n_jobs
    with pytest.raises(FileExistsError):
        module.execute(output, horizon=12, runs=2)


def test_paper_long_term_metrics_apply_positive_part_after_seed_average():
    summary = {
        "means": [0.2, 0.7],
        "minimum_revenues": [0.05, 0.1],
        "mean_allocation": [0.25, 0.75],
        "final_metrics": {"cumulative_expected_revenue": {"mean": [100, 1050]}},
    }
    metrics = driver().paper_aggregate_metrics(summary, 2000)
    assert metrics["long_term_revenue_violation"] == 0
    assert metrics["long_term_excess_regret"] == 0
