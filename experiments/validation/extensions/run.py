#!/usr/bin/env python3
"""Compare migrated objectives with explicit recipes and portable results."""

import argparse
import copy
import inspect
import json
from pathlib import Path
import sys
import numpy as np

from ezmab import (
    StationaryBandit,
    CVaRBandit,
    ExtremeBandit,
    PiecewiseStationaryBandit,
    LinearGaussianBandit,
    FiniteModelBandit,
    RevenueBandit,
    run,
    run_cvar,
    run_extreme,
    run_nonstationary,
    run_revenue,
    run_objective_repeated,
)
from ezmab.configuration import build_distribution, build_policy
from ezmab import policies


def environment(spec, horizon):
    kind = spec["objective"]
    if kind == "nonstationary":
        segments = [
            (
                int(segment["start_fraction"] * horizon),
                [build_distribution(a) for a in segment["arms"]],
            )
            for segment in spec["segments"]
        ]
        # With tiny horizons, the latest segment at a coinciding boundary wins.
        merged = dict(segments)
        return PiecewiseStationaryBandit(sorted(merged.items())), run_nonstationary
    if kind == "linear":
        return (
            LinearGaussianBandit(
                spec["features"], spec["theta"], spec.get("observation_variance", 1)
            ),
            run,
        )
    if kind == "finite_model":
        return (
            FiniteModelBandit(
                spec["likelihoods"], spec["outcomes"], spec.get("model", 0)
            ),
            run,
        )
    arms = [build_distribution(a) for a in spec["arms"]]
    if kind == "cvar":
        return CVaRBandit(arms, spec["alpha"]), run_cvar
    if kind == "extreme":
        return ExtremeBandit(arms), run_extreme
    if kind == "revenue":
        return RevenueBandit(arms, spec["minimum_revenues"]), run_revenue
    if kind == "mean":
        return StationaryBandit(arms), run
    raise ValueError(f"unknown objective {kind}")


def mean_runner(env, policy, horizon, *, seed=None):
    from ezmab.simulation import ObjectiveResult

    result = run(env, policy, horizon, seed=seed)
    return ObjectiveResult(
        result.actions,
        result.rewards,
        {"pseudo_regret": result.pseudo_regret},
        "mean",
        seed,
        {},
    )


def execute(config, output, *, objectives=None, selected_policies=None, n_jobs=1):
    config = copy.deepcopy(config)
    config["n_jobs"] = n_jobs
    horizon, repetitions, seed = config["horizon"], config["runs"], config["seed"]
    selected = []
    for spec in config["problems"]:
        if objectives and spec["objective"] not in objectives:
            continue
        env, runner = environment(spec, horizon)
        if runner is run:
            runner = mean_runner
        for recipe in spec["policies"]:
            if selected_policies and recipe["policy"] not in selected_policies:
                continue
            cls = getattr(policies, recipe["policy"])
            if "horizon" in inspect.signature(cls).parameters:
                recipe.setdefault("parameters", {}).setdefault("horizon", horizon)
            build_policy(
                recipe, env.n_arms
            )  # preflight every recipe before writing results
            selected.append((spec, recipe, env, runner))
    if not selected:
        raise ValueError("no configured problem/policy matches the filters")
    output = Path(output)
    output.mkdir(parents=True)
    (output / "config.json").write_text(json.dumps(config, indent=2) + "\n")
    summaries = []
    for spec, recipe, env, runner in selected:
        name = recipe["policy"]
        result = run_objective_repeated(
            runner,
            env,
            lambda recipe=recipe, n=env.n_arms: build_policy(recipe, n),
            horizon,
            repetitions,
            seed=seed,
            n_jobs=n_jobs,
        )
        result.save(
            output / spec["name"] / name, metadata={"problem": spec, "policy": recipe}
        )
        final = {
            metric: {
                "mean": (
                    np.asarray(result.mean(metric)[-1]).tolist() if horizon else None
                ),
                "standard_error": (
                    np.asarray(result.standard_error(metric)[-1]).tolist()
                    if horizon and repetitions > 1
                    else None
                ),
            }
            for metric in result.metrics
            if metric != "allocations"
        }
        summary = {"problem": spec["name"], "policy": name, "final_metrics": final}
        summaries.append(summary)
        print(json.dumps(summary, allow_nan=False), flush=True)
    (output / "summary.json").write_text(
        json.dumps(summaries, indent=2, allow_nan=False) + "\n"
    )
    return summaries


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config", type=Path, default=Path(__file__).with_name("config.json")
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--horizon", type=int)
    parser.add_argument("--runs", type=int)
    parser.add_argument(
        "--jobs", type=int, default=1, help="Trajectory workers; -1 uses all CPUs"
    )
    parser.add_argument("--objective", action="append")
    parser.add_argument("--policy", action="append")
    args = parser.parse_args()
    config = json.loads(args.config.read_text())
    if args.horizon is not None:
        config["horizon"] = args.horizon
    if args.runs is not None:
        config["runs"] = args.runs
    if config["horizon"] < 0 or config["runs"] < 1:
        parser.error("horizon must be nonnegative and runs positive")
    if args.jobs == 0 or args.jobs < -1:
        parser.error("jobs must be -1 or a positive integer")
    execute(
        config,
        args.output,
        objectives=args.objective,
        selected_policies=args.policy,
        n_jobs=args.jobs,
    )


if __name__ == "__main__":
    main()
