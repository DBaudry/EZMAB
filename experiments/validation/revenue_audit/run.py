#!/usr/bin/env python3
"""Compare revenue-policy update variants at a modest fixed budget."""

import argparse
import json
from pathlib import Path

import numpy as np

from ezmab import (
    BanditQ,
    Bernoulli,
    LagrangeBwK,
    RevenueBandit,
    run_objective_repeated,
    run_revenue,
)
from ezmab.simulation.repeated import _software_metadata


def paper_aggregate_metrics(summary, horizon):
    """Estimate Baudry et al. Sec. 4.1: average BEFORE positive parts.

    These nonlinear Monte Carlo estimates have no simple standard error at a
    zero boundary. The per-trajectory summaries retain their own standard errors.
    """
    means = np.array(summary["means"])
    limits = np.array(summary["minimum_revenues"])
    required = np.divide(limits, means, out=np.zeros_like(means), where=means > 0)
    expected = np.array(summary["final_metrics"]["cumulative_expected_revenue"]["mean"])
    violation = np.maximum(0, horizon * limits - expected)
    excess = np.maximum(0, horizon * (np.array(summary["mean_allocation"]) - required))
    return {
        "long_term_revenue_violation_per_arm": violation.tolist(),
        "long_term_revenue_violation": float(violation.sum()),
        "long_term_excess_regret": float((means.max() - means) @ excess),
    }


def execute(output, *, horizon=2000, runs=80, seed=42, n_jobs=1):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    problems = [
        ("reported-shortfall", [0.2, 0.7], [0.05, 0.1]),
        # A uniform allocation cannot satisfy the first arm's 60% requirement.
        ("uniform-infeasible", [0.2, 0.7], [0.12, 0.1]),
        ("baudry24-rho-0.1", [0.8, 0.9, 0.7], [0.24, 0.27, 0.21]),
    ]
    report = {
        "horizon": horizon,
        "runs": runs,
        "seed": seed,
        "n_jobs": n_jobs,
        "software": _software_metadata(),
        "results": [],
        "paired_changes": [],
    }
    for problem, means, limits in problems:
        env = RevenueBandit([Bernoulli(mu) for mu in means], limits)
        n = len(means)
        factories = {
            "LagrangeBwK-archived": lambda: LagrangeBwK(
                n, limits, horizon, variant="archived"
            ),
            "LagrangeBwK-paper": lambda: LagrangeBwK(n, limits, horizon),
            "BanditQ": lambda: BanditQ(n, limits, horizon),
        }
        finals = {}
        for name, factory in factories.items():
            policy = factory()
            result = run_objective_repeated(
                run_revenue, env, factory, horizon, runs, seed=seed, n_jobs=n_jobs
            )
            metadata = {
                "means": means,
                "minimum_revenues": limits,
                "policy": name,
                "eta_initial": policy.eta,
            }
            result.save(output / problem / name, metadata=metadata)
            summary = {
                "problem": problem,
                **metadata,
                "mean_allocation": result.metrics["allocations"]
                .mean(axis=(0, 1))
                .tolist(),
                "final_metrics": {
                    metric: {
                        "mean": np.asarray(result.mean(metric)[-1]).tolist(),
                        "standard_error": np.asarray(
                            result.standard_error(metric)[-1]
                        ).tolist(),
                    }
                    for metric in result.metrics
                    if metric != "allocations"
                },
            }
            summary["paper_aggregate_metrics"] = paper_aggregate_metrics(
                summary, horizon
            )
            finals[name] = {
                key: value[:, -1]
                for key, value in result.metrics.items()
                if key != "allocations"
            }
            report["results"].append(summary)
            print(json.dumps(summary, allow_nan=False), flush=True)
        changes = {}
        for metric in finals["LagrangeBwK-paper"]:
            diff = (
                finals["LagrangeBwK-paper"][metric]
                - finals["LagrangeBwK-archived"][metric]
            )
            changes[metric] = {
                "mean": np.asarray(diff.mean(axis=0)).tolist(),
                "standard_error": np.asarray(
                    diff.std(axis=0, ddof=1) / np.sqrt(runs)
                ).tolist(),
            }
        report["paired_changes"].append(
            {"problem": problem, "paper_minus_archived": changes}
        )
    (output / "summary.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n"
    )
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--horizon", type=int, default=2000)
    parser.add_argument("--runs", type=int, default=80)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--jobs", type=int, default=1, help="Trajectory workers; -1 uses all CPUs"
    )
    args = parser.parse_args()
    if args.horizon < 1 or args.runs < 2:
        parser.error("horizon must be positive and runs at least two")
    if args.jobs == 0 or args.jobs < -1:
        parser.error("jobs must be -1 or a positive integer")
    execute(
        args.output,
        horizon=args.horizon,
        runs=args.runs,
        seed=args.seed,
        n_jobs=args.jobs,
    )
