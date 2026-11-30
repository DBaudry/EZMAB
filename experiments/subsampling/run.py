"""Compare UCB, Thompson sampling, RB-SDA, and LB-SDA on configured problems."""

import argparse
import json
from pathlib import Path
import re

from ezmab import (
    LBSDA,
    RBSDA,
    UCB,
    Bernoulli,
    BernoulliThompsonSampling,
    Gaussian,
    GaussianThompsonSampling,
    StationaryBandit,
    run_repeated,
    sqrt_log_exploration,
)


def _problems(config):
    problems = []
    names = set()
    for recipe in config["problems"]:
        name = recipe["name"]
        if not isinstance(name, str) or re.fullmatch(r"[A-Za-z0-9_-]+", name) is None:
            raise ValueError(
                "problem names must contain only letters, digits, '_' or '-'"
            )
        if name in names:
            raise ValueError(f"duplicate problem name: {name}")
        names.add(name)
        if recipe["distribution"] == "bernoulli":
            arms = [Bernoulli(p) for p in recipe["probabilities"]]
        elif recipe["distribution"] == "gaussian":
            if len(recipe["means"]) != len(recipe["stds"]):
                raise ValueError("Gaussian means and stds must have equal lengths")
            arms = [
                Gaussian(mean, std)
                for mean, std in zip(recipe["means"], recipe["stds"])
            ]
        else:
            raise ValueError(f"unknown distribution: {recipe['distribution']}")
        problems.append((recipe, StationaryBandit(arms)))
    if not problems:
        raise ValueError("at least one problem is required")
    return problems


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config", type=Path, default=Path(__file__).with_name("config.json")
    )
    parser.add_argument("--output", type=Path, default=Path("outputs/subsampling"))
    parser.add_argument("--horizon", type=int)
    parser.add_argument("--repetitions", "--runs", type=int)
    parser.add_argument("--seed", type=int)
    parser.add_argument(
        "--jobs", type=int, default=1, help="Trajectory workers; -1 uses all CPUs"
    )
    args = parser.parse_args()
    try:
        config = json.loads(args.config.read_text(encoding="utf-8"))
        for key in ("horizon", "repetitions", "seed"):
            override = getattr(args, key)
            if override is not None:
                config[key] = override
            value = config[key]
            if isinstance(value, bool) or not isinstance(value, int):
                raise ValueError(f"{key} must be an integer")
            if value < (1 if key == "repetitions" else 0):
                raise ValueError(f"invalid {key}: {value}")
        exploration_name = config["forced_exploration"]
        exploration_functions = {"none": None, "sqrt_log": sqrt_log_exploration}
        if exploration_name not in exploration_functions:
            raise ValueError("forced_exploration must be 'none' or 'sqrt_log'")
        if not isinstance(config["rb_include_last_block"], bool):
            raise ValueError("rb_include_last_block must be a boolean")
        problems = _problems(config)
        if args.jobs == 0 or args.jobs < -1:
            raise ValueError("jobs must be -1 or a positive integer")
        config["n_jobs"] = args.jobs
        args.output.mkdir(parents=True)
    except (OSError, ValueError, KeyError, TypeError) as error:
        parser.error(str(error))

    (args.output / "config.json").write_text(
        json.dumps(config, indent=2) + "\n", encoding="utf-8"
    )
    forced = exploration_functions[exploration_name]
    summaries = []
    for recipe, environment in problems:
        n = environment.n_arms
        scale = 1.0 if recipe["distribution"] == "bernoulli" else max(recipe["stds"])
        if recipe["distribution"] == "bernoulli":
            ts_factory = lambda n=n: BernoulliThompsonSampling(n)
            ts_settings = {"class": "BernoulliThompsonSampling", "alpha": 1, "beta": 1}
        else:
            variances = [arm.variance for arm in environment.arms]
            ts_factory = lambda n=n, v=variances: GaussianThompsonSampling(n, v)
            ts_settings = {
                "class": "GaussianThompsonSampling",
                "observation_variance": variances,
            }
        policies = [
            (
                "ucb",
                lambda n=n, s=scale: UCB(n, s),
                {"class": "UCB", "exploration": scale},
            ),
            ("thompson", ts_factory, ts_settings),
            (
                "rb_sda",
                lambda n=n: RBSDA(
                    n,
                    forced_exploration=forced,
                    include_last_block=config["rb_include_last_block"],
                ),
                {
                    "class": "RBSDA",
                    "forced_exploration": exploration_name,
                    "include_last_block": config["rb_include_last_block"],
                },
            ),
            (
                "lb_sda",
                lambda n=n: LBSDA(n, forced_exploration=forced),
                {"class": "LBSDA", "forced_exploration": exploration_name},
            ),
        ]
        print(f"\n{recipe['name']}: means={environment.means}", flush=True)
        for name, factory, settings in policies:
            result = run_repeated(
                environment,
                factory,
                config["horizon"],
                config["repetitions"],
                seed=config["seed"],
                n_jobs=args.jobs,
            )
            result.save(
                args.output / recipe["name"] / name,
                metadata={"problem": recipe, "policy": {"n_arms": n, **settings}},
            )
            summary = result.summary()
            summaries.append({"problem": recipe["name"], "policy": name, **summary})
            se = summary["final_pseudo_regret_standard_error"]
            uncertainty = f" (SE {se:.2f})" if se is not None else " (SE undefined)"
            print(
                f"  {name:10s} mean pseudo-regret="
                f"{summary['mean_final_pseudo_regret']:.2f}{uncertainty}",
                flush=True,
            )
    (args.output / "summary.json").write_text(
        json.dumps(summaries, indent=2) + "\n", encoding="utf-8"
    )
    print(f"\nResults saved to {args.output.resolve()}")


if __name__ == "__main__":
    main()
