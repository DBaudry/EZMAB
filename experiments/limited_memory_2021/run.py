"""Run the paper manifest with parallel independent trajectories."""

from pathlib import Path
import sys

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from experiments._runner import main

if __name__ == "__main__":
    raise SystemExit(main(Path(__file__).with_name("config.json")))
