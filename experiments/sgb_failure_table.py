"""Replay stored SGB seeds for the three Figure 1 failure-table checkpoints."""

import argparse
import json
from pathlib import Path
import sys

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
from joblib import Parallel, delayed
from scipy.stats import binomtest
from experiments._models import make_policy
from experiments._runner import _trajectory, write_json


def _replay(problem, recipe, seed, steps):
    policy = make_policy(recipe, problem, int(steps[-1]))
    return _trajectory(problem, policy, int(steps[-1]), seed=int(seed), steps=steps)[
        "pull_counts"
    ]


def reproduce(directory, n_jobs=-1):
    directory = Path(directory) / "gradient_2025/two-arm-critical-rate/T20000"
    metadata = json.loads((directory / "metadata.json").read_text())
    if not metadata["complete"]:
        raise ValueError("Full-horizon case must be complete first")
    steps = np.array([5000, 10000, 20000])
    printed = {
        0.05: [0.007, 0.002, 0.0006],
        0.1: [0.023, 0.01, 0.005],
        0.2: [0.076, 0.054, 0.036],
        0.5: [0.199, 0.176, 0.155],
    }
    arrays = {"steps": steps}
    rows = []
    with np.load(directory / "statistics.npz", allow_pickle=False) as data:
        for row in metadata["policies"]:
            i = row["index"]
            seeds = data[f"p{i}::run_seeds"]
            results = Parallel(n_jobs=n_jobs, prefer="processes")(
                delayed(_replay)(
                    metadata["case"]["problem"], row["recipe"], seed, steps
                )
                for seed in seeds
            )
            counts = np.stack(results)
            np.testing.assert_array_equal(
                counts[:, -1], data[f"p{i}::pull_counts::final_values"]
            )
            indicators = counts[:, :, 1] > steps[None, :] / 2
            arrays[f"p{i}::suboptimal_counts"] = counts[:, :, 1]
            arrays[f"p{i}::failure_indicators"] = indicators.astype(np.uint8)
            arrays[f"p{i}::run_seeds"] = seeds
            eta = row["recipe"]["parameters"]["eta"]
            for j, horizon in enumerate(steps):
                count = int(indicators[:, j].sum())
                ci = binomtest(count, len(seeds)).proportion_ci(method="wilson")
                rows.append(
                    {
                        "policy": row["label"],
                        "horizon": int(horizon),
                        "runs": len(seeds),
                        "failures": count,
                        "fraction": count / len(seeds),
                        "wilson_95_interval": [float(ci.low), float(ci.high)],
                        "paper_fraction": printed[eta][j],
                        "paper_runs": 10000,
                    }
                )
    np.savez_compressed(directory / "failure-table.npz", **arrays)
    write_json(
        directory / "failure-table.json",
        {
            "citation": "sgb2025",
            "locator": "Figure 1 table",
            "method": "Replay the same stored seeds; verify final arm counts exactly. A failure is N_suboptimal>T/2, equivalent to empirical regret>T*gap/2 without rounding error.",
            "rows": rows,
        },
    )
    lines = [
        "# SGB Figure 1 failure table",
        "",
        "100 stored trajectory seeds per learning rate; these are replays, not additional independent runs.",
        "",
        "| Policy | T | Failures / runs | Review fraction | Wilson 95% interval | Paper fraction |",
        "| --- | ---: | --- | ---: | --- | ---: |",
    ]
    for r in rows:
        lo, hi = r["wilson_95_interval"]
        lines.append(
            f"| {r['policy']} | {r['horizon']} | {r['failures']} / {r['runs']} | {r['fraction']:.1%} | {lo:.1%}–{hi:.1%} | {r['paper_fraction']:.2%} |"
        )
    (directory / "failure-table.md").write_text("\n".join(lines) + "\n")
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "directory", type=Path, nargs="?", default=Path(__file__).parent / "results"
    )
    parser.add_argument("--jobs", type=int, default=-1)
    args = parser.parse_args()
    reproduce(args.directory, args.jobs)
