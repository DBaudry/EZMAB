"""Compare stationary policy families using explicit model-component recipes."""

import argparse
from copy import deepcopy
import json
from pathlib import Path
import re

from ezmab import StationaryBandit, run_repeated
from ezmab.configuration import build_distribution, build_policy


def prepare(config, selected=None):
    """Validate and construct recipes before creating any output files."""
    config = deepcopy(config)
    for key in ("horizon", "repetitions", "seed"):
        value = config[key]
        if (
            isinstance(value, bool)
            or not isinstance(value, int)
            or value < (1 if key == "repetitions" else 0)
        ):
            raise ValueError(f"invalid {key}: {value}")
    names, prepared, recipes = set(), [], []
    for problem in config["problems"]:
        name = problem["name"]
        if (
            not isinstance(name, str)
            or not re.fullmatch(r"[A-Za-z0-9_-]+", name)
            or name in names
        ):
            raise ValueError(f"invalid or duplicate problem name: {name}")
        names.add(name)
        environment = StationaryBandit([build_distribution(s) for s in problem["arms"]])
        policies, seen = [], set()
        problem["policies"] = [
            p
            for p in problem["policies"]
            if selected is None or p["policy"] in selected
        ]
        for policy in problem["policies"]:
            key = policy["policy"]
            if key in seen:
                raise ValueError(f"duplicate policy {key} in {name}")
            seen.add(key)
            build_policy(policy, environment.n_arms)
            factory = lambda p=policy, n=environment.n_arms: build_policy(p, n)
            policies.append((policy, factory))
        if policies:
            recipes.append(problem)
            prepared.append((problem, environment, policies))
    if not prepared:
        raise ValueError("configuration has no selected problem/policy pairs")
    if selected is not None:
        available = {p["policy"] for r in recipes for p in r["policies"]}
        if set(selected) - available:
            raise ValueError(
                f"policies absent from configuration: {sorted(set(selected)-available)}"
            )
    config["problems"] = recipes
    return config, prepared


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config", type=Path, default=Path(__file__).with_name("config.json")
    )
    parser.add_argument(
        "--output", type=Path, default=Path("outputs/stationary-families")
    )
    parser.add_argument("--horizon", type=int)
    parser.add_argument("--runs", "--repetitions", dest="repetitions", type=int)
    parser.add_argument("--seed", type=int)
    parser.add_argument(
        "--jobs", type=int, default=1, help="Trajectory workers; -1 uses all CPUs"
    )
    parser.add_argument(
        "--policy",
        action="append",
        help="Limit to these policy class names (repeatable)",
    )
    args = parser.parse_args()
    try:
        config = json.loads(args.config.read_text())
        for key in ("horizon", "repetitions", "seed"):
            if getattr(args, key) is not None:
                config[key] = getattr(args, key)
        config, jobs = prepare(config, args.policy)
        if args.jobs == 0 or args.jobs < -1:
            raise ValueError("jobs must be -1 or a positive integer")
        config["n_jobs"] = args.jobs
        args.output.mkdir(parents=True)
    except (OSError, KeyError, TypeError, ValueError) as error:
        parser.error(str(error))
    (args.output / "config.json").write_text(json.dumps(config, indent=2) + "\n")
    summaries = []
    for problem, environment, policies in jobs:
        for policy, factory in policies:
            print(f"Running {problem['name']}/{policy['policy']}...", flush=True)
            result = run_repeated(
                environment,
                factory,
                config["horizon"],
                config["repetitions"],
                seed=config["seed"],
                n_jobs=args.jobs,
            )
            result.save(
                args.output / problem["name"] / policy["policy"],
                metadata={
                    "problem": problem["arms"],
                    "policy": policy,
                    "n_arms": environment.n_arms,
                },
            )
            summary = {
                "problem": problem["name"],
                "policy": policy["policy"],
                **result.summary(),
            }
            summaries.append(summary)
            se = summary["final_pseudo_regret_standard_error"]
            print(
                f"  regret {summary['mean_final_pseudo_regret']:.3f}, SE {se}",
                flush=True,
            )
    (args.output / "summary.json").write_text(json.dumps(summaries, indent=2) + "\n")
    print(f"Saved results to {args.output.resolve()}")


if __name__ == "__main__":
    main()
