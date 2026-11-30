"""Generate frozen action traces by executing selected historical SDA code.

Only the inspected tracker, leader helper, default exploration function, and
two SDA methods are compiled. Historical imports and experiment drivers are
not executed. This script does not import the central policy implementations.
"""

import argparse
import ast
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
REFERENCE = ROOT / "Context/Sub-Sampling-Dueling-Algorithms-Neurips20"


class _RandomBridge:
    """Expose legacy random calls through the simulator's policy Generator."""

    def __init__(self, rng):
        self.rng = rng

    def randint(self, high):
        return self.rng.integers(int(high))

    def choice(self, *args, **kwargs):
        return self.rng.choice(*args, **kwargs)

    def shuffle(self, values):
        return self.rng.shuffle(values)


class _NumpyBridge:
    def __init__(self, rng):
        self.random = _RandomBridge(rng)

    def __getattr__(self, name):
        return getattr(np, name)


class _TapeArm:
    def __init__(self, rewards):
        self.rewards = iter(rewards)

    def sample(self):
        return np.array([next(self.rewards)])


def _reference_namespace(rng):
    nodes = []
    selections = {
        "tracker.py": {"Tracker2"},
        "utils.py": {"get_leader"},
        "MAB.py": {"default_exp", "RB_SDA", "LB_SDA"},
    }
    for filename, names in selections.items():
        tree = ast.parse((REFERENCE / filename).read_text())
        for node in tree.body:
            if isinstance(node, ast.ClassDef) and node.name == "GenericMAB":
                nodes.extend(item for item in node.body if getattr(item, "name", None) in names)
            elif getattr(node, "name", None) in names:
                node.decorator_list = []
                nodes.append(node)
    namespace = {"np": _NumpyBridge(rng)}
    exec(compile(ast.Module(body=nodes, type_ignores=[]), "historical_sda", "exec"), namespace)
    return namespace


def _exploration(name):
    if name == "none":
        return lambda r: 0
    if name == "sqrt_log":
        return lambda r: np.sqrt(np.log(r))
    return lambda r: 3.5


def generate():
    reward_rng = np.random.default_rng(711)
    problems = {
        "bernoulli": {
            "means": [0.3, 0.6, 0.9],
            "rewards": [reward_rng.binomial(1, p, 40).tolist() for p in [0.3, 0.6, 0.9]],
        },
        "gaussian": {
            "means": [0.0, 0.5, 0.2],
            "rewards": [
                reward_rng.normal(mu, std, 40).tolist()
                for mu, std in zip([0.0, 0.5, 0.2], [1.0, 0.8, 1.2])
            ],
        },
        "ties": {"means": [0.0] * 3, "rewards": [[0.0] * 40 for _ in range(3)]},
    }
    cases = []
    for policy in ("RB_SDA", "LB_SDA"):
        for problem_name, problem in problems.items():
            for exploration in ("none", "sqrt_log", "constant_3_5"):
                for seed in (7, 42):
                    for horizon in (3, 5, 40):
                        policy_seed = np.random.SeedSequence(seed).spawn(2)[1]
                        namespace = _reference_namespace(np.random.default_rng(policy_seed))
                        model = SimpleNamespace(
                            nb_arms=len(problem["means"]),
                            means=np.array(problem["means"]),
                            MAB=[_TapeArm(rewards) for rewards in problem["rewards"]],
                        )
                        tracker = namespace[policy](
                            model, horizon, explo_func=_exploration(exploration)
                        )
                        cases.append({
                            "policy": policy, "problem": problem_name,
                            "forced_exploration": exploration, "seed": seed,
                            "horizon": horizon, "actions": tracker.arm_sequence.tolist(),
                            "rewards": tracker.reward.tolist(),
                        })
    return {
        "description": "Historical methods with fixed per-arm rewards and adapted Generator calls",
        "reference_numpy_version": np.__version__,
        "source_sha256": {
            filename: hashlib.sha256((REFERENCE / filename).read_bytes()).hexdigest()
            for filename in ("MAB.py", "utils.py", "tracker.py")
        },
        "problems": problems,
        "cases": cases,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output", type=Path,
        default=ROOT / "tests/fixtures/subsampling_reference.json",
    )
    args = parser.parse_args()
    fixture = generate()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(fixture, indent=2) + "\n", encoding="utf-8")
    print(f"Saved {len(fixture['cases'])} historical traces to {args.output}")


if __name__ == "__main__":
    main()
