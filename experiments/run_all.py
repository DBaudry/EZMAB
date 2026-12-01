"""Run the nine paper suites, with independent trajectories in parallel."""

import argparse
from pathlib import Path
import sys

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from experiments._runner import run_manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output",
        type=Path,
        default=Path(__file__).resolve().parents[1] / "outputs" / "papers",
    )
    parser.add_argument("--runs", type=int, default=100)
    parser.add_argument("--jobs", type=int, default=-1)
    parser.add_argument("--horizon", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--paper-budget", action="store_true")
    parser.add_argument(
        "--paper", action="append", help="Folder name; repeat to select several papers"
    )
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--no-plots", action="store_true")
    args = parser.parse_args()
    if args.runs < 1 or args.horizon < 2 or args.jobs == 0 or args.jobs < -1:
        parser.error("runs positive, horizon at least two, jobs -1 or positive")
    root = Path(__file__).parent
    manifests = sorted(root.glob("*/config.json"))
    if args.paper:
        unknown = set(args.paper) - {p.parent.name for p in manifests}
        if unknown:
            parser.error(f"Unknown paper folders: {sorted(unknown)}")
        manifests = [p for p in manifests if p.parent.name in args.paper]
    failures = 0
    for path in manifests:
        rows = run_manifest(
            path,
            output=args.output / path.parent.name,
            runs=args.runs,
            horizon_cap=args.horizon,
            paper_budget=args.paper_budget,
            n_jobs=args.jobs,
            seed=args.seed,
            resume=args.resume,
            plots=not args.no_plots,
        )
        failures += sum(r["status"] == "failed" for r in rows)
    return int(bool(failures))


if __name__ == "__main__":
    raise SystemExit(main())
