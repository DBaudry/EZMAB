"""Freeze traces from selected historical algorithms; no central policy imports.

Source imports/drivers are never executed. Only inspected AST definitions are
compiled; Generator bridges replace global randomness and removed np.int.
The inner-product bridge returns constant Dirichlet support exactly, avoiding
platform-dependent artificial ties from normalization/reduction round-off.
The optional SGB source path is needed only when regenerating this fixture.
"""

import argparse
import ast
from bisect import insort
import hashlib
import json
from pathlib import Path
from types import MethodType, SimpleNamespace

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
ULTIMATE = ROOT / "Context/the_ultimate_npts/code/MAB"


class RandomBridge:
    def __init__(self, rng):
        self.rng = rng

    def __getattr__(self, name):
        return getattr(self.rng, "integers" if name == "randint" else name)


class NumpyBridge:
    def __init__(self, rng):
        self.random = RandomBridge(rng)

    def __getattr__(self, name):
        return int if name == "int" else getattr(np, name)

    def inner(self, weights, values):
        """Canonicalize constant probability mixtures without changing RNG use.

        This is an explicit numerical correction to the archived arithmetic,
        independent of the central implementation. Other inner products retain
        their original meaning.
        """
        weights, values = np.asarray(weights), np.asarray(values)
        if (weights.ndim == values.ndim == 1 and weights.shape == values.shape
                and values.size and np.all(values == values[0])
                and np.all(weights >= 0) and np.isclose(weights.sum(), 1, rtol=0, atol=1e-14)):
            return float(values[0])
        return np.inner(weights, values)


class TapeArm:
    def __init__(self, values):
        self.values = iter(values)

    def sample(self):
        return np.array([next(self.values)])


def compile_selected(source_files, rng):
    nodes = []
    for path, names in source_files:
        tree = ast.parse(path.read_text())
        for node in tree.body:
            if isinstance(node, ast.ClassDef) and node.name == "GenericMAB":
                nodes.extend(n for n in node.body if getattr(n, "name", None) in names)
            elif getattr(node, "name", None) in names:
                node.decorator_list = []
                nodes.append(node)
    namespace = {"np": NumpyBridge(rng), "insort": insort}
    exec(compile(ast.Module(body=nodes, type_ignores=[]), "historical_policies", "exec"), namespace)
    return namespace


def generate(sgb_directory):
    reward_rng = np.random.default_rng(711)
    problems = {
        "bounded": {"means": [.3, .6, .9], "rewards": [reward_rng.binomial(1, p, 50).tolist() for p in [.3, .6, .9]]},
        "gaussian": {"means": [0, .5, .2], "rewards": [reward_rng.normal(m, 1, 50).tolist() for m in [0, .5, .2]]},
        "ties": {"means": [0, 0, 0], "rewards": [[0.0]*50 for _ in range(3)]},
    }
    methods = {"default_exp", "Index_Policy", "NPTS", "BDS", "RDS", "Generalized_NPTS", "vanilla_bootstrap", "ReBoot", "ReBootG", "IMED"}
    sources = [
        (ULTIMATE / "tracker.py", {"Tracker2"}),
        (ULTIMATE / "utils.py", {"rd_argmax", "get_leader"}),
        (ULTIMATE / "MAB.py", methods),
        (sgb_directory / "MAB/MAB.py", {"SGB", "SGB_decay", "SAMBA"}),
    ]
    recipes = {
        "NPTS": {}, "BDS": {}, "RDS": {}, "Generalized_NPTS": {},
        "vanilla_bootstrap": {}, "ReBoot": {"sigma": 1}, "ReBootG": {"sigma": 1},
        "IMED": {}, "SGB": {"eta": .1}, "SGB_decay": {}, "SAMBA": {"alpha": .1},
    }
    cases = []
    for method, parameters in recipes.items():
        for problem_name, problem in problems.items():
            if method in ("NPTS", "SAMBA") and problem_name == "gaussian":
                continue
            for seed in (7, 42):
                rng = np.random.default_rng(np.random.SeedSequence(seed).spawn(2)[1])
                namespace = compile_selected(sources, rng)
                model = SimpleNamespace(nb_arms=3, means=np.asarray(problem["means"]),
                    MAB=[TapeArm(x) for x in problem["rewards"]], kl=lambda x, y: (x-y)**2/2)
                for name in methods:
                    if name in namespace:
                        setattr(model, name, MethodType(namespace[name], model))
                kwargs = dict(parameters)
                if method == "SGB_decay":
                    kwargs["eta"] = lambda t: .1/np.sqrt(t)
                # A bound default argument in ReBoot used legacy np.random.normal
                # at compile time, which is already replaced by our bridge.
                result = namespace[method](model, 50, **kwargs)
                cases.append({"policy": method, "problem": problem_name, "seed": seed,
                    "horizon": 50, "actions": result.arm_sequence.tolist(), "rewards": result.reward.tolist()})
    return {"description": __doc__, "numpy_version": np.__version__,
        "numerical_conventions": {"constant_dirichlet_support": "Return the exact support value after drawing weights; do not use rounded normalization to break ties."},
        "source_sha256": {str(p.relative_to(ROOT)) if p.is_relative_to(ROOT) else str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p, _ in sources},
        "problems": problems, "cases": cases}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sgb-directory", type=Path, default=Path.home()/"Desktop/SGB")
    parser.add_argument("--output", type=Path, default=ROOT / "tests/fixtures/policy_reference.json")
    args = parser.parse_args()
    data = generate(args.sgb_directory)
    args.output.write_text(json.dumps(data, indent=2)+"\n")
    print(f"Saved {len(data['cases'])} traces to {args.output}")
