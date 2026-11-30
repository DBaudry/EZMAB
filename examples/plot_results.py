"""Plot saved policy results from one problem directory, without rerunning it."""

import argparse
from pathlib import Path

from ezmab.plotting import plot_metric


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "directory", type=Path, help="Directory containing one saved folder per policy"
    )
    parser.add_argument("--metric", default="pseudo_regret")
    parser.add_argument("--arm", type=int)
    parser.add_argument(
        "--band", choices=("se", "ci", "std", "quantile", "none"), default="se"
    )
    parser.add_argument("--statistic", choices=("mean", "median"), default="mean")
    parser.add_argument(
        "--output", type=Path, required=True, help="Figure path, e.g. comparison.svg"
    )
    args = parser.parse_args()
    results = {
        p.name: p
        for p in sorted(args.directory.iterdir())
        if p.is_dir() and (p / "trajectories.npz").is_file()
    }
    if not results:
        parser.error("no saved policy results found in this problem directory")
    ax = plot_metric(
        results,
        args.metric,
        arm=args.arm,
        statistic=args.statistic,
        band=None if args.band == "none" else args.band,
        title=args.directory.name,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    ax.figure.savefig(args.output, bbox_inches="tight")
    print(f"Saved {args.output.resolve()}")


if __name__ == "__main__":
    main()
