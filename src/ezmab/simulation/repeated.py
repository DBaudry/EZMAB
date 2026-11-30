"""Independent repetitions, uncertainty estimates, and portable result files."""

from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
import hashlib
from importlib.metadata import PackageNotFoundError, version
import json
from pathlib import Path
import platform

import numpy as np
import scipy
from numpy.typing import NDArray

from .._validation import integer
from ..environments import StationaryBandit
from ..policies import Policy
from .runner import run
from ._monte_carlo import repetitions as _repetitions


def _software_metadata() -> dict[str, str]:
    try:
        package_version = version("ezmab")
    except PackageNotFoundError:
        package_version = "uninstalled"
    package_root = Path(__file__).resolve().parents[1]
    digest = hashlib.sha256()
    for path in sorted(package_root.rglob("*.py")):
        digest.update(path.relative_to(package_root).as_posix().encode() + b"\0")
        digest.update(path.read_bytes())
    return {
        "python": platform.python_version(),
        "numpy": np.__version__,
        "scipy": scipy.__version__,
        "ezmab": package_version,
        "implementation_sha256": digest.hexdigest(),
    }


@dataclass(frozen=True)
class RepeatedResult:
    """Trajectories with shape (repetitions, horizon), one column per pull."""

    actions: NDArray[np.int64]
    rewards: NDArray[np.float64]
    pseudo_regret: NDArray[np.float64]
    run_seeds: NDArray[np.uint64]
    seed: int
    execution: dict = field(default_factory=dict)

    @property
    def repetitions(self) -> int:
        return self.actions.shape[0]

    @property
    def horizon(self) -> int:
        return self.actions.shape[1]

    @property
    def mean_pseudo_regret(self) -> NDArray[np.float64]:
        return self.pseudo_regret.mean(axis=0)

    @property
    def standard_error_pseudo_regret(self) -> NDArray[np.float64]:
        """Sample standard error; undefined (NaN) for a single repetition."""
        if self.repetitions == 1:
            return np.full(self.horizon, np.nan)
        return self.pseudo_regret.std(axis=0, ddof=1) / np.sqrt(self.repetitions)

    def summary(self) -> dict[str, int | float | None]:
        final_regrets = (
            self.pseudo_regret[:, -1] if self.horizon else np.zeros(self.repetitions)
        )
        totals = self.rewards.sum(axis=1)
        regret_se = reward_se = None
        if self.repetitions > 1:
            regret_se = float(final_regrets.std(ddof=1) / np.sqrt(self.repetitions))
            reward_se = float(totals.std(ddof=1) / np.sqrt(self.repetitions))
        return {
            "horizon": self.horizon,
            "repetitions": self.repetitions,
            "mean_final_pseudo_regret": float(final_regrets.mean()),
            "final_pseudo_regret_standard_error": regret_se,
            "mean_total_reward": float(totals.mean()),
            "total_reward_standard_error": reward_se,
        }

    def save(
        self, directory: str | Path, *, metadata: Mapping[str, object] | None = None
    ) -> Path:
        """Write numeric NPZ trajectories and JSON metadata to a new directory.

        ``metadata`` supplies the JSON-serializable problem and policy settings;
        arbitrary policy factories cannot be reconstructed automatically. An
        existing directory is rejected so saved experiments are not overwritten.
        """
        payload = {
            "schema_version": 1,
            "seed": self.seed,
            "run_seeds": [int(seed) for seed in self.run_seeds],
            "trajectory_axes": ["repetition", "pull"],
            "summary": self.summary(),
            "software": _software_metadata(),
            "experiment": dict(metadata) if metadata is not None else {},
            "execution": self.execution,
        }
        serialized = (
            json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n"
        )
        directory = Path(directory)
        directory.mkdir(parents=True)
        np.savez_compressed(
            directory / "trajectories.npz",
            actions=self.actions,
            rewards=self.rewards,
            pseudo_regret=self.pseudo_regret,
            run_seeds=self.run_seeds,
        )
        (directory / "metadata.json").write_text(serialized, encoding="utf-8")
        return directory


def run_repeated(
    environment: StationaryBandit | Callable[[], StationaryBandit],
    policy_factory: Callable[[], Policy],
    horizon: int,
    repetitions: int,
    *,
    seed: int = 0,
    n_jobs: int = 1,
) -> RepeatedResult:
    """Run fresh policies with reproducible child seeds for each repetition.

    Set ``n_jobs=-1`` for all available CPUs or a positive worker count. Parallel
    execution requires ``ezmab[parallel]`` and defaults to separate processes.
    Seeds and result order do not depend on worker count or scheduling. The
    environment is copied per trajectory; alternatively pass a zero-argument
    environment factory. The policy factory must return a fresh policy.

    All trajectories are retained, using O(repetitions * horizon) memory.
    """
    horizon = integer(horizon, "horizon")
    repetitions = integer(repetitions, "repetitions", minimum=1)
    seed = integer(seed, "seed")
    run_seeds, execution, results = _repetitions(
        run, environment, policy_factory, horizon, repetitions, seed, n_jobs
    )
    actions = np.empty((repetitions, horizon), dtype=np.int64)
    rewards = np.empty((repetitions, horizon), dtype=float)
    regrets = np.empty((repetitions, horizon), dtype=float)
    for repetition, result in enumerate(results):
        actions[repetition] = result.actions
        rewards[repetition] = result.rewards
        regrets[repetition] = result.pseudo_regret
    return RepeatedResult(actions, rewards, regrets, run_seeds, seed, execution)
