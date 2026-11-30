#!/usr/bin/env python3
"""Freeze small allocation traces from isolated, inspected historical definitions."""

import ast
import hashlib
import json
from pathlib import Path
import warnings
import numpy as np

SOURCE = Path("Context/Revenue_guaranteeing_bandits/fairbandits/algo.py")
OUTPUT = Path("tests/fixtures/allocation_reference.json")


def main():
    source = SOURCE.read_text()
    tree = ast.parse(source)
    selected = [
        node
        for node in tree.body
        if isinstance(node, (ast.ClassDef, ast.FunctionDef))
        and node.name in {"BanditQ", "LagrangeBwK", "maxlog", "exp_over_sum"}
    ]
    namespace = {"np": np, "warnings": warnings}
    exec(
        compile(ast.Module(body=selected, type_ignores=[]), str(SOURCE), "exec"),
        namespace,
    )
    cases = []
    tapes = [
        [0.0, 1.0, 0.0, 0.5, 0.0, 0.0, 1.0] * 10,
        [1.0, 1.0, 0.0, 1.0, 0.5, 1.0, 1.0] * 10,
    ]
    for name in ["BanditQ", "LagrangeBwK"]:
        seed, horizon, limits = 42, 2000, [0.05, 0.1]
        policy = namespace[name](np.array(limits), horizon)
        rng = np.random.default_rng(seed)
        counts = [0, 0]
        steps = []
        for _ in range(50):
            p = policy.play()
            arm = int(rng.choice(2, p=p / p.sum()))
            reward = tapes[arm][counts[arm]]
            counts[arm] += 1
            steps.append({"allocation": p.tolist(), "arm": arm, "reward": reward})
            policy.update(arm, reward, p)
        cases.append(
            {
                "policy": name,
                "seed": seed,
                "horizon_parameter": horizon,
                "minimum_revenues": limits,
                "steps": steps,
            }
        )
    OUTPUT.write_text(
        json.dumps(
            {
                "source": str(SOURCE),
                "sha256": hashlib.sha256(source.encode()).hexdigest(),
                "numpy": np.__version__,
                "cases": cases,
            },
            indent=2,
        )
        + "\n"
    )


if __name__ == "__main__":
    main()
