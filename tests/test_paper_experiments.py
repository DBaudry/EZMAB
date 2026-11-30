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
MANIFESTS = [json.loads(p.read_text()) for p in sorted((ROOT / "experiments").glob("*/config.json"))]
CASES = [(paper["id"], case) for paper in MANIFESTS for case in paper["cases"] if not case.get("blocked")]


def test_nine_paper_manifests_have_distinct_cases_and_complete_budgets():
    assert len(MANIFESTS) == 9
    for paper in MANIFESTS:
        assert paper["citation"]
        assert len({c["id"] for c in paper["cases"]}) == len(paper["cases"])
        for case in paper["cases"]:
            assert case["locator"] and case["paper_horizon"] > 0 and case["paper_runs"] > 0
            assert len({p["label"] for p in case["policies"]}) == len(case["policies"])
            for recipe in case["policies"]:
                policy = MODELS.make_policy(recipe,case["problem"],30)
                assert policy.n_arms == MODELS.arm_count(case["problem"])


@pytest.mark.parametrize("paper,case",CASES,ids=[f"{p}/{c['id']}" for p,c in CASES])
def test_every_runnable_paper_recipe_executes(paper,case):
    steps = RUNNER.checkpoints(8)
    for recipe in case["policies"]:
        policy = MODELS.make_policy(recipe,case["problem"],8)
        result = RUNNER._trajectory(case["problem"],policy,8,seed=42,steps=steps)
        assert result
        assert all(len(value)==len(steps) for value in result.values())
        assert all(not np.any(np.isnan(value)) for value in result.values())


def test_bundled_crop_data_is_lossless_and_checksums_match():
    import hashlib
    data = ROOT / "experiments/data"
    meta = json.loads((data / "dssat.json").read_text())
    assert hashlib.sha256((data / "dssat.npz").read_bytes()).hexdigest() == meta["data_sha256"]
    laws = MODELS.dssat_data()
    for i,(values,counts) in enumerate(laws):
        assert counts.sum() == 1_000_000
        assert counts.dtype.kind in "iu" and np.all(counts>0)
        assert np.all(np.diff(values)>0)
        assert values @ counts / counts.sum() == pytest.approx(meta["means"][i])


def test_compact_runner_parallel_matches_serial_and_does_not_overwrite(tmp_path):
    case = next(c for p,c in CASES if p=="randomized_2023" and c["id"]=="gaussian-1")
    serial = RUNNER.run_case(case,tmp_path/"serial",horizon=20,runs=3,n_jobs=1,plots=False)
    parallel = RUNNER.run_case(case,tmp_path/"parallel",horizon=20,runs=3,n_jobs=2,plots=False)
    assert serial["complete"] and parallel["complete"]
    with np.load(tmp_path/"serial/statistics.npz") as a, np.load(tmp_path/"parallel/statistics.npz") as b:
        assert a.files == b.files
        for key in a.files:
            if "elapsed_seconds" not in key:
                np.testing.assert_array_equal(a[key],b[key])
    assert (tmp_path/"serial/final.csv").exists()
    with pytest.raises(FileExistsError):
        RUNNER.run_case(case,tmp_path/"serial",horizon=20,runs=3,plots=False)
    reused = RUNNER.run_case(case,tmp_path/"serial",horizon=20,runs=3,resume=True,plots=False)
    assert reused["fingerprint"] == serial["fingerprint"]
    import shutil
    from experiments.assess import assess
    shutil.copytree(tmp_path/"serial",tmp_path/"randomized_2023/gaussian-1/T20")
    report=assess(tmp_path)
    assert report["counts"]["trajectories"]==9
    assert not report["execution_failures"]
    assert (tmp_path/"numerical_checks.csv").exists()


def test_analytic_crop_cvar_includes_clipped_atoms():
    import ezmab
    from ezmab.evaluation.risk import distribution_cvar
    law = ezmab.Mixture([ezmab.ClippedGaussian(.2,.1),ezmab.ClippedGaussian(.7,.1)],[.4,.6])
    for alpha in [.001,.1,.5,1.]:
        assert MODELS.clipped_mixture_cvar(law,alpha) == pytest.approx(distribution_cvar(law,alpha),abs=2e-7)


def test_extreme_oracle_has_correct_closed_form_and_quantile():
    from experiments._diagnostics import extreme_oracle
    expected,q = extreme_oracle(json.dumps({"distribution":"Exponential","parameters":{"scale":2}}),10)
    assert expected == pytest.approx(2*sum(1/n for n in range(1,11)))
    assert q == pytest.approx((1-np.exp(-expected/2))**10)
    expected,q = extreme_oracle(json.dumps({"distribution":"Pareto","parameters":{"shape":2}}),1)
    assert expected == pytest.approx(2.)
    assert q == pytest.approx(.75)


def test_quantile_transform_preserves_model_divergence_reference():
    from experiments._diagnostics import _quantile_condition
    for model,target in [("gaussian",.5),("exponential",np.log(1.5)-1/3)]:
        data = _quantile_condition(model,10)
        np.testing.assert_allclose(data["model_kinf"],target)
        assert np.all(np.diff(data["kinf_vary_rho"])<=1e-8)


def test_sgb_schedule_conventions_and_cvar_confidence_budget():
    case = next(c for p,c in CASES if p=="gradient_2025" and c["id"]=="scheduled-gap-.05")
    policies = {r["label"]:MODELS.make_policy(r,case["problem"],2000) for r in case["policies"]}
    assert policies["Horizon tuning"].eta == pytest.approx(np.sqrt(np.log(np.e+2000)/2001))
    assert policies["Paper formula horizon"].eta == pytest.approx(np.sqrt(2*np.log(2000)/2000))
    cvar = next(c for p,c in CASES if p=="cvar_2021" and c["id"]=="small-alpha-mixture")
    policy = MODELS.make_policy(cvar["policies"][1],cvar["problem"],2000)
    assert policy.horizon == 10000 and not policy.clip_cdf


def test_published_targets_resolve_to_real_cases_and_policy_labels():
    papers={p["id"]:{c["id"]:c for c in p["cases"]} for p in MANIFESTS}
    targets=json.loads((ROOT/"experiments/paper_targets.json").read_text())["targets"]
    for r in targets:
        case=papers[r["paper"]][r["case"]]
        assert r["policy"] in {p["label"] for p in case["policies"]}
        assert r["horizon"]<=case["paper_horizon"] and r["runs"]>0


def test_paper_cvar_index_and_clipped_default_are_distinct(monkeypatch):
    from ezmab import CVaRUCB
    module=importlib.import_module("ezmab.policies.risk.optimism.cvar")
    captured=[]
    monkeypatch.setattr(module,"_random_argmax",lambda values,rng: captured.append(values.copy()) or 0)
    for clip in [False,True]:
        policy=CVaRUCB(1,alpha=.1,horizon=10000,clip_cdf=clip)
        policy.update(0,.2)
        policy.select(np.random.default_rng(42))
    epsilon=np.sqrt(np.log(2*10000**2)/2)
    assert captured[0][0] == pytest.approx(1+.8*(epsilon-1)/.1)
    assert captured[1][0] == 1.


def test_finite_cvar_lower_bound_matches_closed_forms():
    from experiments.benchmarks import finite_cvar_kinf
    from ezmab.components import BernoulliKL,BoundedKinf
    x,p=np.array([0.,1.]),np.array([.2,.8])
    assert finite_cvar_kinf(x,p,.8,.5)==pytest.approx(BernoulliKL()(.8,.9))
    assert finite_cvar_kinf(x,p,.9,1.)==pytest.approx(BernoulliKL()(.8,.9))
    assert finite_cvar_kinf(x,p,.5,.5)==0.
