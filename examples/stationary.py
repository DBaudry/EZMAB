"""Compare UCB and Thompson sampling on small stationary bandits.

Run after installing the package: python3 examples/stationary.py
"""

import argparse

import numpy as np

from mab_library import (
    UCB,
    Bernoulli,
    BernoulliThompsonSampling,
    Gaussian,
    GaussianThompsonSampling,
    StationaryBandit,
    run,
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--horizon", type=int, default=2000)
    parser.add_argument("--runs", type=int, default=20)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if args.runs < 1 or args.horizon < 0 or args.seed < 0:
        parser.error("runs must be positive; horizon and seed must be nonnegative")

    bernoulli = StationaryBandit([Bernoulli(0.2), Bernoulli(0.5), Bernoulli(0.7)])
    gaussian = StationaryBandit(
        [Gaussian(0.0, 0.5), Gaussian(0.3, 1.0), Gaussian(0.6, 0.75)]
    )
    problems = [
        (
            "Bernoulli",
            bernoulli,
            [("UCB", UCB(3)), ("Thompson sampling", BernoulliThompsonSampling(3))],
        ),
        (
            "Gaussian",
            gaussian,
            [
                ("UCB", UCB(3, exploration=1.0)),
                (
                    "Thompson sampling",
                    GaussianThompsonSampling(
                        3, observation_variance=[arm.variance for arm in gaussian.arms]
                    ),
                ),
            ],
        ),
    ]
    seeds = [
        int(child.generate_state(1)[0])
        for child in np.random.SeedSequence(args.seed).spawn(args.runs)
    ]
    for name, environment, policies in problems:
        print(f"\n{name}: means={environment.means}, horizon={args.horizon}, runs={args.runs}")
        for label, policy in policies:
            results = [run(environment, policy, args.horizon, seed=seed) for seed in seeds]
            regrets = np.array([result.final_pseudo_regret for result in results])
            mean_reward = np.mean([result.total_reward for result in results])
            uncertainty = ""
            if args.runs > 1:
                standard_error = regrets.std(ddof=1) / np.sqrt(args.runs)
                uncertainty = f" (SE {standard_error:.2f})"
            print(
                f"  {label:20s} mean pseudo-regret={regrets.mean():7.2f}{uncertainty}, "
                f"mean total reward={mean_reward:.2f}"
            )


if __name__ == "__main__":
    main()
