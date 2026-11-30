"""Compare policies on 300 independent trajectories and export a figure.

Install: pip install -e '.[parallel,plot]'
Run: python examples/monte_carlo.py --jobs -1 --output outputs/monte-carlo
"""

import argparse
import json
from pathlib import Path
from time import perf_counter

from ezmab import Bernoulli, StationaryBandit, run_repeated
from ezmab.configuration import build_policy
from ezmab.plotting import paper_style, plot_final, plot_regret


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--horizon", type=int, default=1000)
    parser.add_argument("--runs", type=int, default=300)
    parser.add_argument(
        "--jobs", type=int, default=1, help="Trajectory workers; -1 uses all CPUs"
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=Path, default=Path("outputs/monte-carlo"))
    args = parser.parse_args()
    if (
        args.horizon < 1
        or args.runs < 1
        or args.seed < 0
        or args.jobs == 0
        or args.jobs < -1
    ):
        parser.error(
            "horizon/runs must be positive, seed nonnegative, jobs -1 or positive"
        )
    import matplotlib.pyplot as plt

    args.output.mkdir(parents=True)
    means = [0.3, 0.5, 0.7]
    bandit = StationaryBandit([Bernoulli(p) for p in means])
    results, timings = {}, {}
    recipes = {
        "UCB": {"policy": "UCB"},
        "Bernoulli TS": {"policy": "BernoulliThompsonSampling"},
        "Bounded NPTS": {"policy": "NPTS"},
    }
    for label, recipe in recipes.items():
        start = perf_counter()
        result = run_repeated(
            bandit,
            lambda recipe=recipe: build_policy(recipe, 3),
            args.horizon,
            args.runs,
            seed=args.seed,
            n_jobs=args.jobs,
        )
        timings[label] = perf_counter() - start
        result.save(
            args.output / recipe["policy"],
            metadata={
                "problem": {"distribution": "Bernoulli", "means": means},
                "policy": recipe,
            },
        )
        results[label] = result
        print(f"{label}: {timings[label]:.2f}s; {result.summary()}", flush=True)
    with paper_style():
        fig, axes = plt.subplots(1, 2, figsize=(11, 4), layout="constrained")
        plot_regret(
            results,
            ax=axes[0],
            title=f"{args.runs} trajectories × {args.horizon:,} pulls",
        )
        plot_final(results, ax=axes[1], title="Variation between trajectories")
        for extension in ("svg", "pdf", "png"):
            fig.savefig(args.output / f"comparison.{extension}")
        plt.close(fig)
    (args.output / "timings.json").write_text(json.dumps(timings, indent=2) + "\n")
    print(f"Saved trajectories and figures to {args.output.resolve()}")


if __name__ == "__main__":
    main()
