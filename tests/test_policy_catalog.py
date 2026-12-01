"""Check policy attribution and the documented import hierarchy."""

import importlib
import importlib.util
import inspect
import json
from pathlib import Path
import re

import pytest

import ezmab
from ezmab import policies

ROOT = Path(__file__).resolve().parents[1]
DATA = json.loads((ROOT / "docs/policy_references.json").read_text(encoding="utf-8"))


def test_catalog_covers_every_public_concrete_policy_once():
    public = {
        name
        for name in policies.__all__
        if inspect.isclass(getattr(policies, name))
        and issubclass(getattr(policies, name), policies.Policy)
        and not inspect.isabstract(getattr(policies, name))
    }
    names = [entry["name"] for entry in DATA["policies"]]
    assert len(names) == len(set(names))
    assert set(names) == public


def test_policy_source_tree_groups_families_under_settings():
    root = Path(policies.__file__).parent
    settings = {setting["id"] for setting in DATA["settings"]}

    def public_packages(directory):
        return {
            path.name
            for path in directory.iterdir()
            if not path.name.startswith("_") and (path / "__init__.py").is_file()
        }

    assert public_packages(root) == settings
    for setting in settings:
        families = {
            entry["family"].split(".")[0]
            for entry in DATA["policies"]
            if entry["setting"] == setting
        }
        directory = root / setting
        assert public_packages(directory) == families
        assert all(p.name.startswith("_") for p in directory.glob("*.py"))


@pytest.mark.parametrize("entry", DATA["policies"], ids=lambda p: p["name"])
def test_documented_setting_and_family_imports(entry):
    name = entry["name"]
    cls = getattr(policies, name)
    assert cls.__module__ == entry["module"]
    setting = "ezmab.policies." + entry["setting"]
    family = setting + "." + entry["family"]
    assert entry["module"].rsplit(".", 1)[0] == family
    for module_name in (setting, family, entry["module"]):
        assert getattr(importlib.import_module(module_name), name) is cls
    assert getattr(ezmab, name) is cls


def test_every_policy_and_variant_has_resolvable_references():
    settings = {s["id"] for s in DATA["settings"]}
    references = DATA["references"]
    used = set()
    for entry in DATA["policies"]:
        assert entry["setting"] in settings
        assert entry["description"] and entry["references"]
        for reference in entry["references"]:
            assert reference["role"]
            assert reference["key"] in references
            used.add(reference["key"])
        for variant in entry["variants"]:
            assert variant["name"] and variant["relationship"] and variant["notes"]
            assert variant["references"]
            assert set(variant["references"]) <= references.keys()
            used.update(variant["references"])
    for item in DATA["related_work"]:
        assert item["references"] and item["notes"]
        assert set(item["references"]) <= references.keys()
        used.update(item["references"])
    assert used == references.keys()
    for key, reference in references.items():
        assert re.fullmatch(r"[a-z][a-z0-9]+", key)
        assert reference["authors"] and reference["title"] and reference["venue"]
        assert 1900 <= reference["year"] <= int(DATA["verified_on"][:4])
        assert reference["url"].startswith(("https://", "http://"))


def test_generated_policy_readmes_and_bibliography_are_current():
    spec = importlib.util.spec_from_file_location(
        "policy_docs", ROOT / "tools/generate_policy_docs.py"
    )
    generator = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(generator)
    for path, expected in generator.render_all(DATA).items():
        assert path.read_text(encoding="utf-8") == expected, str(path)
    for entry in DATA["policies"]:
        readme = ROOT / "docs/policies" / entry["setting"] / "README.md"
        assert f"\n## {entry['name']}\n" in readme.read_text(encoding="utf-8")


def test_repository_documentation_links_resolve():
    # Local documentation links must resolve in a packaged source tree.
    paths = [ROOT / "README.md", ROOT / "THIRD_PARTY_NOTICES.md"]
    paths.extend((ROOT / "docs").rglob("*.md"))
    paths.extend((ROOT / "experiments").rglob("README.md"))
    for path in paths:
        for target in re.findall(r"\]\(([^)]+)\)", path.read_text(encoding="utf-8")):
            if target.startswith(("http://", "https://", "#")):
                continue
            file_target = target.split("#", 1)[0]
            assert (path.parent / file_target).exists(), (path, target)
