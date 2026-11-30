"""Read portable numeric results without importing experiment recipes."""

import json
from pathlib import Path

import numpy as np

from .._validation import integer
from .objectives import ObjectiveRepeatedResult
from .repeated import RepeatedResult


def load_result(directory: str | Path) -> RepeatedResult | ObjectiveRepeatedResult:
    """Load a result written by either repeated runner's ``save`` method.

    Accepts schema 1 files, including results saved before parallel execution was
    added. Only numeric NPZ arrays are read; no pickle or recipe code is executed.
    The adjacent ``metadata.json`` retains the original experiment recipe.
    """
    directory = Path(directory)
    metadata = json.loads((directory / "metadata.json").read_text(encoding="utf-8"))
    if metadata.get("schema_version") != 1:
        raise ValueError("unsupported result schema_version")
    with np.load(directory / "trajectories.npz", allow_pickle=False) as archive:
        arrays = {key: archive[key] for key in archive.files}
    required = {"actions", "rewards", "run_seeds"}
    if not required <= arrays.keys():
        raise ValueError("result is missing actions, rewards or run_seeds")
    actions, rewards, seeds = (
        arrays.pop(k) for k in ("actions", "rewards", "run_seeds")
    )
    if (
        actions.ndim != 2
        or actions.shape[0] < 1
        or actions.dtype.kind not in "iu"
        or np.any(actions < 0)
    ):
        raise ValueError(
            "actions must be a nonnegative integer repetition-by-pull array"
        )
    if rewards.shape != actions.shape or rewards.dtype.kind not in "iuf":
        raise ValueError(
            "rewards must be a numeric array with the same shape as actions"
        )
    if (
        seeds.shape != (actions.shape[0],)
        or seeds.dtype.kind not in "iu"
        or np.any(seeds < 0)
        or seeds.tolist() != metadata.get("run_seeds")
    ):
        raise ValueError("run_seeds do not match the trajectories or metadata")
    for key, values in arrays.items():
        if values.shape[:2] != actions.shape or values.dtype.kind not in "iuf":
            raise ValueError(
                f"metric {key!r} must have repetition and pull as its first axes"
            )
    seed = integer(metadata["seed"], "seed")
    execution = metadata.get("execution", {})
    if "objective" in metadata:
        return ObjectiveRepeatedResult(
            actions,
            rewards,
            arrays,
            seeds,
            seed,
            metadata["objective"],
            metadata["settings"],
            execution,
        )
    if (
        arrays.keys() != {"pseudo_regret"}
        or arrays["pseudo_regret"].shape != actions.shape
    ):
        raise ValueError(
            "stationary result requires a repetition-by-pull pseudo_regret array"
        )
    return RepeatedResult(
        actions, rewards, arrays["pseudo_regret"], seeds, seed, execution
    )
