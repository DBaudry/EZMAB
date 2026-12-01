"""Exercise paper recipes and the compact statistical pipeline."""

import importlib
import json
from pathlib import Path
import sys

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
MODELS = importlib.import_module("experiments._models")
RUNNER = importlib.import_module("experiments._runner")
MANIFESTS = [
    json.loads(p.read_text())
    for p in sorted((ROOT / "experiments").glob("*/config.json"))
]
CASES = [
    (paper["id"], case)
    for paper in MANIFESTS
    for case in paper["cases"]
    if not case.get("blocked")
]


def test_nine_paper_manifests_have_distinct_cases_and_complete_budgets():
    assert len(MANIFESTS) == 9
    for paper in MANIFESTS:
        assert paper["citation"]
        assert len({c["id"] for c in paper["cases"]}) == len(paper["cases"])
        for case in paper["cases"]:
            assert (
                case["locator"] and case["paper_horizon"] > 0 and case["paper_runs"] > 0
            )
            assert len({p["label"] for p in case["policies"]}) == len(case["policies"])
            for recipe in case["policies"]:
                policy = MODELS.make_policy(recipe, case["problem"], 30)
                assert policy.n_arms == MODELS.arm_count(case["problem"])


@pytest.mark.parametrize("paper,case", CASES, ids=[f"{p}/{c['id']}" for p, c in CASES])
def test_every_runnable_paper_recipe_executes(paper, case):
    from experiments.crops import prepare_case

    case = prepare_case(case)
    if case["problem"].get("preparation") == "qomax-forced-100":
        from experiments.variants import prepare_forced_qomax

        case = prepare_forced_qomax(case)
    steps = RUNNER.checkpoints(8)
    for recipe in case["policies"]:
        policy = MODELS.make_policy(recipe, case["problem"], 8)
        result = RUNNER._trajectory(case["problem"], policy, 8, seed=42, steps=steps)
        assert result
        assert all(len(value) == len(steps) for value in result.values())
        assert all(not np.any(np.isnan(value)) for value in result.values())


def test_bundled_crop_data_is_lossless_and_checksums_match():
    import hashlib

    data = ROOT / "experiments/data"
    meta = json.loads((data / "dssat.json").read_text())
    assert (
        hashlib.sha256((data / "dssat.npz").read_bytes()).hexdigest()
        == meta["data_sha256"]
    )
    laws = MODELS.dssat_data()
    for i, (values, counts) in enumerate(laws):
        assert counts.sum() == 1_000_000
        assert counts.dtype.kind in "iu" and np.all(counts > 0)
        assert np.all(np.diff(values) > 0)
        assert values @ counts / counts.sum() == pytest.approx(meta["means"][i])


def test_compact_runner_parallel_matches_serial_and_does_not_overwrite(tmp_path):
    case = next(
        c for p, c in CASES if p == "randomized_2023" and c["id"] == "gaussian-1"
    )
    serial = RUNNER.run_case(
        case, tmp_path / "serial", horizon=20, runs=3, n_jobs=1, plots=False
    )
    parallel = RUNNER.run_case(
        case, tmp_path / "parallel", horizon=20, runs=3, n_jobs=2, plots=False
    )
    assert serial["complete"] and parallel["complete"]
    with np.load(tmp_path / "serial/statistics.npz") as a, np.load(
        tmp_path / "parallel/statistics.npz"
    ) as b:
        assert a.files == b.files
        for key in a.files:
            if "elapsed_seconds" not in key:
                np.testing.assert_array_equal(a[key], b[key])
    assert (tmp_path / "serial/final.csv").exists()
    with pytest.raises(FileExistsError):
        RUNNER.run_case(case, tmp_path / "serial", horizon=20, runs=3, plots=False)
    reused = RUNNER.run_case(
        case, tmp_path / "serial", horizon=20, runs=3, resume=True, plots=False
    )
    assert reused["fingerprint"] == serial["fingerprint"]
    import shutil
    from experiments.assess import assess

    shutil.copytree(tmp_path / "serial", tmp_path / "randomized_2023/gaussian-1/T20")
    report = assess(tmp_path)
    assert report["counts"]["trajectories"] == 9
    assert not report["execution_failures"]
    assert (tmp_path / "numerical_checks.csv").exists()
    import csv

    with (tmp_path / "final_statistics.csv").open() as handle:
        endpoints = list(csv.DictReader(handle))
    label = case["policies"][0]["label"]
    pulls = [
        float(r["mean"])
        for r in endpoints
        if r["policy"] == label and r["metric"] == "pull_counts"
    ]
    assert sum(pulls) == pytest.approx(20)
    regret = next(
        r for r in endpoints if r["policy"] == label and r["metric"] == "pseudo_regret"
    )
    with np.load(tmp_path / "serial/statistics.npz") as data:
        assert float(regret["q50"]) == np.median(
            data["p0::pseudo_regret::final_values"]
        )
    pending = dict(serial, horizon=21, complete=False, policies=[])
    pending_dir = tmp_path / "randomized_2023/gaussian-1/T21"
    pending_dir.mkdir()
    RUNNER.write_json(pending_dir / "metadata.json", pending)
    partial_report = assess(tmp_path)
    assert partial_report["counts"]["case_status"]["incomplete"] == 1
    assert not partial_report["execution_failures"]


def test_analytic_crop_cvar_includes_clipped_atoms():
    import ezmab
    from ezmab.evaluation.risk import distribution_cvar

    law = ezmab.Mixture(
        [ezmab.ClippedGaussian(0.2, 0.1), ezmab.ClippedGaussian(0.7, 0.1)], [0.4, 0.6]
    )
    for alpha in [0.001, 0.1, 0.5, 1.0]:
        assert MODELS.clipped_mixture_cvar(law, alpha) == pytest.approx(
            distribution_cvar(law, alpha), abs=2e-7
        )


def test_extreme_oracle_has_correct_closed_form_and_quantile():
    from experiments._diagnostics import extreme_oracle

    expected, q = extreme_oracle(
        json.dumps({"distribution": "Exponential", "parameters": {"scale": 2}}), 10
    )
    assert expected == pytest.approx(2 * sum(1 / n for n in range(1, 11)))
    assert q == pytest.approx((1 - np.exp(-expected / 2)) ** 10)
    expected, q = extreme_oracle(
        json.dumps({"distribution": "Pareto", "parameters": {"shape": 2}}), 1
    )
    assert expected == pytest.approx(2.0)
    assert q == pytest.approx(0.75)


def test_quantile_transform_preserves_model_divergence_reference():
    from experiments._diagnostics import _quantile_condition

    for model, target in [("gaussian", 0.5), ("exponential", np.log(1.5) - 1 / 3)]:
        data = _quantile_condition(model, 10)
        np.testing.assert_allclose(data["model_kinf"], target)
        assert np.all(np.diff(data["kinf_vary_rho"]) <= 1e-8)


def test_sgb_schedule_conventions_and_cvar_confidence_budget():
    case = next(
        c for p, c in CASES if p == "gradient_2025" and c["id"] == "scheduled-gap-.05"
    )
    policies = {
        r["label"]: MODELS.make_policy(r, case["problem"], 2000)
        for r in case["policies"]
    }
    assert policies["Horizon tuning"].eta == pytest.approx(
        np.sqrt(np.log(np.e + 2000) / 2001)
    )
    assert policies["Paper formula horizon"].eta == pytest.approx(
        np.sqrt(2 * np.log(2000) / 2000)
    )
    cvar = next(
        c for p, c in CASES if p == "cvar_2021" and c["id"] == "small-alpha-mixture"
    )
    policy = MODELS.make_policy(cvar["policies"][1], cvar["problem"], 2000)
    assert policy.horizon == 10000 and not policy.clip_cdf
    from scipy.integrate import quad
    from experiments.benchmarks import sgb_two_arm_bound

    eta, gap = 0.05, 0.1
    c_eta = quad(lambda u: 2 * (1 - u) * np.exp(2 * eta * u), 0, 1)[0]
    expected = np.log1p(4 * eta * gap * 20000) / (2 * eta) + gap / (
        2 * eta * (gap - eta * c_eta)
    )
    assert sgb_two_arm_bound([20000], gap, eta)[0] == pytest.approx(expected)
    with pytest.raises(ValueError, match="requires"):
        sgb_two_arm_bound([20000], gap, 0.5)
    from experiments.benchmarks import confidence_inversion_diagnostic

    diagnostic = confidence_inversion_diagnostic()
    assert diagnostic["converged_divergence"] == pytest.approx(diagnostic["level"])
    assert diagnostic["companion_divergence"] > 4 * diagnostic["level"]


def test_published_targets_resolve_to_real_cases_and_policy_labels():
    papers = {p["id"]: {c["id"]: c for c in p["cases"]} for p in MANIFESTS}
    targets = json.loads((ROOT / "experiments/paper_targets.json").read_text())[
        "targets"
    ]
    for r in targets:
        case = papers[r["paper"]][r["case"]]
        assert r["policy"] in {p["label"] for p in case["policies"]}
        assert r["horizon"] <= case["paper_horizon"] and r["runs"] > 0


def test_paper_cvar_index_and_clipped_default_are_distinct(monkeypatch):
    from ezmab import CVaRUCB

    module = importlib.import_module("ezmab.policies.risk.optimism.cvar")
    captured = []
    monkeypatch.setattr(
        module,
        "_random_argmax",
        lambda values, rng: captured.append(values.copy()) or 0,
    )
    for clip in [False, True]:
        policy = CVaRUCB(1, alpha=0.1, horizon=10000, clip_cdf=clip)
        policy.update(0, 0.2)
        policy.select(np.random.default_rng(42))
    epsilon = np.sqrt(np.log(2 * 10000**2) / 2)
    assert captured[0][0] == pytest.approx(1 + 0.8 * (epsilon - 1) / 0.1)
    assert captured[1][0] == 1.0


def test_finite_cvar_lower_bound_matches_closed_forms():
    from experiments.benchmarks import finite_cvar_kinf
    from ezmab.components import BernoulliKL, BoundedKinf

    x, p = np.array([0.0, 1.0]), np.array([0.2, 0.8])
    assert finite_cvar_kinf(x, p, 0.8, 0.5) == pytest.approx(BernoulliKL()(0.8, 0.9))
    assert finite_cvar_kinf(x, p, 0.9, 1.0) == pytest.approx(BernoulliKL()(0.8, 0.9))
    assert finite_cvar_kinf(x, p, 0.5, 0.5) == 0.0


def test_partial_checkpoint_retries_only_failed_policy(tmp_path, monkeypatch):
    case = next(
        c for p, c in CASES if p == "randomized_2023" and c["id"] == "gaussian-1"
    )
    original = RUNNER.make_policy

    def broken(recipe, problem, horizon):
        if recipe["label"] == "TS*":
            raise RuntimeError("Injected worker failure")
        return original(recipe, problem, horizon)

    monkeypatch.setattr(RUNNER, "make_policy", broken)
    first = RUNNER.run_case(
        case, tmp_path / "case", horizon=15, runs=2, n_jobs=1, plots=False
    )
    assert not first["complete"]
    with np.load(tmp_path / "case/statistics.npz") as data:
        before = {
            k: data[k]
            for k in data.files
            if k.startswith("p0::") or k.startswith("p2::")
        }
    calls = []

    def fixed(recipe, problem, horizon):
        calls.append(recipe["label"])
        return original(recipe, problem, horizon)

    monkeypatch.setattr(RUNNER, "make_policy", fixed)
    final = RUNNER.run_case(
        case, tmp_path / "case", horizon=15, runs=2, n_jobs=1, plots=False, resume=True
    )
    assert final["complete"] and calls == ["TS*", "TS*"]
    with np.load(tmp_path / "case/statistics.npz") as data:
        for key, value in before.items():
            np.testing.assert_array_equal(data[key], value)
    with pytest.raises(FileExistsError):
        RUNNER.run_case(
            case, tmp_path / "case", horizon=15, runs=3, plots=False, resume=True
        )
    with (tmp_path / "case/statistics.npz").open("ab") as handle:
        handle.write(b"corrupt")
    with pytest.raises(ValueError, match="checksum"):
        RUNNER.run_case(
            case, tmp_path / "case", horizon=15, runs=2, plots=False, resume=True
        )


@pytest.fixture
def tiny_case():
    return {
        "id": "tiny",
        "locator": "test fixture",
        "paper_horizon": 4,
        "problem": {"kind": "bayesian_bernoulli", "n_arms": 2},
        "policies": [
            {"policy": "UCB", "label": "UCB"},
            {"policy": "BernoulliThompsonSampling", "label": "TS"},
        ],
    }


@pytest.fixture
def tiny_manifest(tiny_case, tmp_path):
    manifest = tmp_path / "recipe.json"
    manifest.write_text(
        json.dumps({"id": "toy", "title": "Toy experiment", "cases": [tiny_case]})
    )
    return manifest


@pytest.mark.parametrize("selection", [["unknown"], ["tiny", "unknown"]])
def test_manifest_rejects_unknown_cases_before_writing(
    tiny_manifest, tmp_path, selection
):
    output = tmp_path / "output"
    output.mkdir()
    existing = output / "manifest.json"
    existing.write_text('{"id": "existing"}\n')
    with pytest.raises(ValueError, match="unknown"):
        RUNNER.run_manifest(
            tiny_manifest, output=output, cases=selection, runs=2, n_jobs=1, plots=False
        )
    assert existing.read_text() == '{"id": "existing"}\n'
    assert list(output.iterdir()) == [existing]


def test_manifest_checks_all_checkpoints_before_writing(tiny_manifest, tmp_path):
    manifest = json.loads(tiny_manifest.read_text())
    later = {**manifest["cases"][0], "id": "later"}
    manifest["cases"].append(later)
    tiny_manifest.write_text(json.dumps(manifest))
    output = tmp_path / "output"
    RUNNER.run_case(later, output / "later/T4", horizon=4, runs=1, n_jobs=1, plots=False)
    existing = output / "manifest.json"
    existing.write_text('{"id": "existing"}\n')

    with pytest.raises(FileExistsError, match="checkpoint inputs"):
        RUNNER.run_manifest(
            tiny_manifest, output=output, runs=2, n_jobs=1, plots=False, resume=True
        )
    assert existing.read_text() == '{"id": "existing"}\n'
    assert not (output / "tiny").exists()
    assert not (output / "summary.json").exists()


def test_manifest_refreshes_central_reference_checks_on_resume(
    tiny_manifest, tmp_path, monkeypatch
):
    monkeypatch.setattr(RUNNER, "ROOT", tmp_path)
    target_file = tmp_path / "paper_targets.json"
    target_file.write_text('{"targets": []}')
    manifest = json.loads(tiny_manifest.read_text())
    case = manifest["cases"][0]
    target = {"paper": "toy", "case": "tiny", "horizon": 4, "runs": 10, "mean": 1.0}
    case["references"] = [
        {**target, "policy": "UCB", "mean": 2.0},
        {**target, "policy": "TS", "horizon": 2},
    ]
    tiny_manifest.write_text(json.dumps(manifest))
    output = tmp_path / "output"
    settings = dict(output=output, runs=2, n_jobs=1, plots=False)
    RUNNER.run_manifest(tiny_manifest, **settings)
    archive = output / "tiny/T4/statistics.npz"
    before = archive.read_bytes()

    target_file.write_text(
        json.dumps({"targets": [{**target, "policy": "UCB"}, {**target, "policy": "TS"}]})
    )
    monkeypatch.setattr(
        RUNNER, "make_policy", lambda *args: pytest.fail("A completed policy was rerun")
    )
    (row,) = RUNNER.run_manifest(tiny_manifest, resume=True, **settings)
    ucb, ts = row["policies"]
    assert [r["mean"] for r in ucb["reference_checks"]] == [1.0]
    assert {r["horizon"] for r in ts["reference_checks"]} == {2, 4}
    assert "reference_uncertainty_unavailable: 3" in (output / "REPORT.md").read_text()
    assert archive.read_bytes() == before


@pytest.mark.parametrize("metadata_committed", [False, True])
def test_resume_recovers_interrupted_checkpoint(
    tiny_case, tmp_path, monkeypatch, metadata_committed
):
    output = tmp_path / "case"
    settings = dict(horizon=4, runs=2, n_jobs=1, plots=False)
    write_json = RUNNER.write_json

    def interrupt(path, metadata):
        if len(metadata["policies"]) == 2:
            if metadata_committed:
                write_json(path, metadata)
            raise KeyboardInterrupt
        write_json(path, metadata)

    with monkeypatch.context() as patch:
        patch.setattr(RUNNER, "write_json", interrupt)
        with pytest.raises(KeyboardInterrupt):
            RUNNER.run_case(tiny_case, output, **settings)

    original = RUNNER.make_policy
    labels = []

    def record_policy(recipe, problem, horizon):
        labels.append(recipe["label"])
        return original(recipe, problem, horizon)

    monkeypatch.setattr(RUNNER, "make_policy", record_policy)
    assert RUNNER.run_case(tiny_case, output, resume=True, **settings)["complete"]
    assert labels == ([] if metadata_committed else ["TS", "TS"])
    assert not (output / "statistics.npz.tmp").exists()


def test_resume_restores_exports_for_completed_case(tiny_case, tmp_path, monkeypatch):
    output = tmp_path / "case"
    settings = dict(horizon=4, runs=1, n_jobs=1)
    RUNNER.run_case(tiny_case, output, plots=False, **settings)
    final = output / "final.csv"
    expected = final.read_bytes()
    final.unlink()

    def unexpected_policy(*args):
        pytest.fail("A completed case should not rerun policies")

    def plot(directory):
        (directory / "curves.svg").write_text("<svg/>")

    monkeypatch.setattr(RUNNER, "make_policy", unexpected_policy)
    monkeypatch.setattr(RUNNER, "plot_case", plot)
    assert RUNNER.run_case(tiny_case, output, resume=True, **settings)["complete"]
    assert final.read_bytes() == expected
    assert (output / "curves.svg").is_file()


@pytest.mark.parametrize("changed", ["problem", "policies"])
def test_assess_rejects_mismatched_recipe(tiny_case, tmp_path, monkeypatch, changed):
    from experiments import assess

    manifests = tmp_path / "manifests"
    manifest = manifests / "toy" / "config.json"
    manifest.parent.mkdir(parents=True)
    manifest.write_text(json.dumps({"title": "Toy experiment", "cases": [tiny_case]}))
    (manifests / "paper_targets.json").write_text('{"targets": []}')
    monkeypatch.setattr(assess, "ROOT", manifests)
    results = tmp_path / "results"
    if changed == "problem":
        tiny_case["problem"]["n_arms"] = 3
    else:
        tiny_case["policies"][0]["parameters"] = {"exploration": 1.0}
    RUNNER.run_case(
        tiny_case, results / "toy/tiny/T4", horizon=4, runs=2, n_jobs=1, plots=False
    )
    with pytest.raises(ValueError, match="saved recipe does not match the manifest"):
        assess.assess(results)


def test_simulation_hash_excludes_reporting_but_detects_numerical_changes(monkeypatch):
    from experiments import checkpoint

    original = checkpoint._read
    baseline = checkpoint.simulation_hash()

    def reporting(relative, revision=None):
        data = original(relative, revision)
        return (
            data.replace(b"an equivalence test", b"an equivalence comparison")
            if relative == "_runner.py"
            else data
        )

    monkeypatch.setattr(checkpoint, "_read", reporting)
    assert checkpoint.simulation_hash() == baseline

    def numerical(relative, revision=None):
        data = original(relative, revision)
        return (
            data.replace(b'saved["pseudo_regret"]', b'saved["changed_regret"]')
            if relative == "_runner.py"
            else data
        )

    monkeypatch.setattr(checkpoint, "_read", numerical)
    assert checkpoint.simulation_hash() != baseline


def test_single_run_does_not_claim_a_failed_statistical_comparison():
    statistics = {"pseudo_regret": {"mean": np.array([2.0]), "se": np.array([np.nan])}}
    checks = RUNNER._reference_checks(
        [{"policy": "P", "horizon": 1, "mean": 1.0, "std": 1.0, "runs": 5000}],
        "P",
        statistics,
        np.array([1]),
    )
    assert checks[0]["status"] == "monte_carlo_uncertainty_unavailable"


def test_original_crop_data_matches_all_published_distribution_metrics():
    from experiments.crops import cvar_crop_data
    from ezmab.evaluation.risk import lower_cvar

    expected_means = [3016, 3273, 3629, 3586, 3716, 3850, 4112]
    expected_cvars = [
        [0, 448, 2238],
        [46, 627, 2570],
        [287, 1059, 3074],
        [538, 1515, 3120],
        [808, 1832, 3299],
        [929, 1955, 3464],
        [1122, 2203, 3745],
    ]
    for (x, n), mean, cvars in zip(cvar_crop_data(), expected_means, expected_cvars):
        assert n.sum() == 1_000_000
        assert float(x @ n / n.sum()) == pytest.approx(mean, abs=0.5)
        np.testing.assert_allclose(
            [lower_cvar(x, a, n / n.sum()) for a in [0.05, 0.2, 0.8]],
            cvars,
            atol=0.5,
            rtol=0,
        )


def test_crop_recipe_stays_compact_and_preprocessing_is_independent(tmp_path):
    from copy import deepcopy
    from experiments.crops import prepare_case

    case = next(c for p, c in CASES if c["id"] == "dssat-main-four-alpha-0.2")
    original = deepcopy(case)
    prepared = prepare_case(case)
    assert case == original and "arms" in prepared["problem"]
    result = RUNNER.run_case(
        case, tmp_path / "crop", horizon=10, runs=2, n_jobs=1, plots=False
    )
    assert result["complete"]
    assert result["case"] == case and "arms" not in result["case"]["problem"]
    from experiments.checkpoint import simulation_hash

    assert result["simulation_sha256"] == simulation_hash(problem=case["problem"])


def test_forced_batch_variant_saves_serializable_recipes_and_resumes(tmp_path):
    from experiments.variants import prepare_forced_qomax

    case = next(c for p, c in CASES if c["id"] == "extreme-6-forced-batches")
    prepared = prepare_forced_qomax(case)
    parameters = prepared["policies"][0]["parameters"]
    assert parameters["batch_count"](125) == pytest.approx(25)
    assert parameters["forced_exploration"](50000) == 100
    result = RUNNER.run_case(
        case, tmp_path / "forced", horizon=10, runs=2, n_jobs=1, plots=False
    )
    assert result["complete"]
    assert result["policies"][0]["recipe"] == case["policies"][0]
    assert json.loads((tmp_path / "forced/metadata.json").read_text())["complete"]
    assert RUNNER.run_case(
        case, tmp_path / "forced", horizon=10, runs=2, resume=True, plots=False
    )["complete"]
