"""The checked-in source inventory must resolve to maintained public objects."""

import ast
import hashlib
import importlib.util
import json
from pathlib import Path
import inspect
import pytest
from mab_library import policies, components

ROOT = Path(__file__).resolve().parents[1]
INVENTORY = json.loads((ROOT / "docs/policy_inventory.json").read_text())


@pytest.mark.parametrize(
    "entry",
    INVENTORY["policy_entry_points"],
    ids=lambda r: f"{r['source']}:{r['class']}.{r['method']}",
)
def test_every_historical_entry_point_has_a_public_implementation(entry):
    namespace = components if entry["kind"] == "component" else policies
    assert entry["target"] in namespace.__all__
    assert inspect.isclass(getattr(namespace, entry["target"]))
    if entry["kind"] != "abstract":
        assert not inspect.isabstract(getattr(namespace, entry["target"]))


def test_inventory_covers_current_historical_python_and_notebook_sources():
    if not (ROOT / "Context").exists():
        pytest.skip(
            "Historical snapshots are intentionally excluded from the published repository"
        )
    spec = importlib.util.spec_from_file_location(
        "inventory", ROOT / "tools/inventory_policies.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    actual, errors, notebooks = module.scan(ROOT / "Context")
    expected = [
        entry
        for entry in INVENTORY["policy_entry_points"]
        if entry["source"].startswith("Context/")
    ]
    assert actual == expected
    assert not errors and not notebooks
    assert not INVENTORY["parse_failures"]
    assert not INVENTORY["notebook_policy_entry_points"]


def test_inventory_explicitly_includes_every_historical_repository_with_code():
    repos = {
        entry["source"].split("/")[1] for entry in INVENTORY["policy_entry_points"]
    }
    assert repos == {
        "unifying-npts",
        "unified_MED_TS",
        "mab",
        "the_ultimate_npts",
        "Sub-Sampling-Dueling-Algorithms-Neurips20",
        "Information_Directed_Sampling",
        "LB-SDA",
        "lbsda_project",
        "Revenue_guaranteeing_bandits",
        "cvar_bandits",
        "bandits_xp",
        "SGB",
    }
