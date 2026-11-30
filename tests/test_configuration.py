"""Recipes preserve explicit assumptions and reject unknown executable names."""

import importlib.util
import json
from pathlib import Path
import subprocess
import sys

import pytest

from ezmab import GaussianThompsonSampling, NPTS, KLUCB
from ezmab.components import BernoulliKL
from ezmab.configuration import build_component, build_distribution, build_policy


def test_nested_components_and_qualified_defaults_are_constructed():
    p = build_policy(
        {"policy": "KLUCB", "parameters": {"divergence": {"component": "BernoulliKL"}}},
        2,
    )
    assert isinstance(p, KLUCB)
    assert isinstance(p.confidence.divergence, BernoulliKL)
    ts = build_policy({"policy": "GaussianThompsonSampling"}, 2)
    assert isinstance(ts, GaussianThompsonSampling)
    assert ts.posterior.prior_precision == 0
    npts = build_policy({"policy": "NPTS"}, 2)
    assert isinstance(npts, NPTS)
    assert npts.anchor.value == npts.support.upper == 1
    mixture = build_distribution(
        {
            "distribution": "Mixture",
            "parameters": {
                "components": [
                    {"distribution": "Dirac", "parameters": {"value": 1}},
                    {"distribution": "Dirac", "parameters": {"value": 3}},
                ]
            },
        }
    )
    assert mixture.mean == 2


@pytest.mark.parametrize(
    "builder,spec",
    [
        (build_component, {"component": "__import__"}),
        (build_component, {"component": "Posterior"}),
        (build_distribution, {"distribution": "Unknown"}),
        (build_distribution, {"distribution": "Gaussian", "code": "anything"}),
        (lambda x: build_policy(x, 2), {"policy": "Policy"}),
        (lambda x: build_policy(x, 2), {"policy": "UCB", "parameters": {"n_arms": 1}}),
    ],
)
def test_recipe_registry_rejects_unknown_names_and_extra_fields(builder, spec):
    with pytest.raises(ValueError):
        builder(spec)


def test_configured_family_driver_runs_all_recipes_and_records_effective_defaults(
    tmp_path,
):
    root = Path(__file__).resolve().parents[1]
    output = tmp_path / "families"
    result = subprocess.run(
        [
            sys.executable,
            str(root / "experiments/validation/stationary_families/run.py"),
            "--horizon",
            "10",
            "--runs",
            "2",
            "--jobs",
            "2",
            "--output",
            str(output),
        ],
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr
    summaries = json.loads((output / "summary.json").read_text())
    assert len(summaries) == 18
    assert all(s["horizon"] == 10 and s["repetitions"] == 2 for s in summaries)
    npts = json.loads((output / "bounded/NPTS/metadata.json").read_text())
    assert npts["experiment"]["policy"]["parameters"]["anchor"] == 1
