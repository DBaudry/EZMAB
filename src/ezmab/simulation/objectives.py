"""Objective-specific results, repetitions and portable numeric persistence."""

from dataclasses import dataclass, field
import json
from pathlib import Path

import numpy as np

from .._validation import integer
from .runner import collect
from .repeated import _software_metadata
from ._monte_carlo import repetitions as _repetitions


@dataclass(frozen=True)
class ObjectiveResult:
    actions: np.ndarray
    rewards: np.ndarray
    metrics: dict
    objective: str
    seed: int | None
    settings: dict

    @property
    def running_maximum(self):
        return np.maximum.accumulate(self.rewards)


def run_cvar(environment, policy, horizon, *, seed=None):
    if hasattr(policy, "risk_level") and policy.risk_level != environment.alpha:
        raise ValueError("policy and environment CVaR levels differ")
    actions, rewards = collect(environment, policy, horizon, seed=seed)
    gaps = environment.cvars.max() - environment.cvars[actions]
    return ObjectiveResult(
        actions,
        rewards,
        {"cvar_pseudo_regret": np.cumsum(gaps)},
        "lower_cvar",
        seed,
        {"alpha": environment.alpha, "reference_cvars": environment.cvars.tolist()},
    )


def run_extreme(environment, policy, horizon, *, seed=None):
    actions, rewards = collect(environment, policy, horizon, seed=seed)
    return ObjectiveResult(
        actions,
        rewards,
        {"running_maximum": np.maximum.accumulate(rewards)},
        "extreme",
        seed,
        {},
    )


def run_nonstationary(environment, policy, horizon, *, seed=None):
    actions, rewards = collect(environment, policy, horizon, seed=seed)
    gaps = np.array(
        [
            environment.means_at(t).max() - environment.means_at(t)[a]
            for t, a in enumerate(actions)
        ]
    )
    return ObjectiveResult(
        actions,
        rewards,
        {"dynamic_pseudo_regret": np.cumsum(gaps)},
        "nonstationary_mean",
        seed,
        {"change_points": list(environment.starts)},
    )


def run_revenue(environment, policy, horizon, *, seed=None):
    """Record realized revenue and allocation-based paper metrics separately.

    Expected metrics use the environment's reference means only for evaluation.
    They remain random across runs because the allocations depend on history.
    """
    if hasattr(policy, "minimum_revenues") and not np.array_equal(
        policy.minimum_revenues, environment.minimum_revenues
    ):
        raise ValueError("policy and environment minimum revenue targets differ")
    allocations = []
    actions, rewards = collect(
        environment,
        policy,
        horizon,
        seed=seed,
        record=lambda t, a, r, p: allocations.append(p.last_allocation.copy()),
    )
    p = np.asarray(allocations).reshape(-1, environment.n_arms)
    received = np.zeros((len(actions), environment.n_arms))
    received[np.arange(len(actions)), actions] = rewards
    cumulative = np.cumsum(received, axis=0)
    shortfall = np.maximum(
        0,
        np.arange(1, len(actions) + 1)[:, None] * environment.minimum_revenues
        - cumulative,
    )
    best = environment.oracle_allocation @ environment.means
    expected_revenue = p * environment.means
    cumulative_expected_revenue = np.cumsum(expected_revenue, axis=0)
    targets = np.arange(1, len(actions) + 1)[:, None] * environment.minimum_revenues
    required = np.divide(
        environment.minimum_revenues,
        environment.means,
        out=np.zeros(environment.n_arms),
        where=environment.means > 0,
    )
    gaps = environment.means.max() - environment.means
    metrics = {
        "allocations": p,
        "cumulative_revenue": cumulative,
        "revenue_shortfall": shortfall,
        "cumulative_expected_revenue": cumulative_expected_revenue,
        "expected_revenue_shortfall": np.maximum(
            0, targets - cumulative_expected_revenue
        ),
        "cumulative_per_round_revenue_shortfall": np.cumsum(
            np.maximum(0, environment.minimum_revenues - expected_revenue), axis=0
        ),
        "cumulative_per_round_excess_regret": np.cumsum(
            np.maximum(0, p - required) @ gaps
        ),
        "feasible_oracle_reward_gap": np.cumsum(best - p @ environment.means),
    }
    return ObjectiveResult(
        actions,
        rewards,
        metrics,
        "minimum_revenue",
        seed,
        {
            "minimum_revenues": environment.minimum_revenues.tolist(),
            "oracle_allocation": environment.oracle_allocation.tolist(),
        },
    )


@dataclass(frozen=True)
class ObjectiveRepeatedResult:
    actions: np.ndarray
    rewards: np.ndarray
    metrics: dict
    run_seeds: np.ndarray
    seed: int
    objective: str
    settings: dict
    execution: dict = field(default_factory=dict)

    @property
    def repetitions(self):
        return self.actions.shape[0]

    @property
    def horizon(self):
        return self.actions.shape[1]

    def mean(self, metric):
        return self.metrics[metric].mean(axis=0)

    def standard_error(self, metric):
        x = self.metrics[metric]
        return (
            x.std(axis=0, ddof=1) / np.sqrt(len(x))
            if len(x) > 1
            else np.full(x.shape[1:], np.nan)
        )

    def save(self, directory, *, metadata=None):
        payload = {
            "schema_version": 1,
            "objective": self.objective,
            "settings": self.settings,
            "seed": self.seed,
            "run_seeds": [int(s) for s in self.run_seeds],
            "trajectory_axes": ["repetition", "pull"],
            "software": _software_metadata(),
            "experiment": metadata or {},
            "execution": self.execution,
        }
        serialized = json.dumps(payload, indent=2, allow_nan=False) + "\n"
        directory = Path(directory)
        directory.mkdir(parents=True)
        np.savez_compressed(
            directory / "trajectories.npz",
            actions=self.actions,
            rewards=self.rewards,
            run_seeds=self.run_seeds,
            **self.metrics,
        )
        (directory / "metadata.json").write_text(serialized)
        return directory


def run_objective_repeated(
    runner, environment, policy_factory, horizon, repetitions, *, seed=0, n_jobs=1
):
    """Repeat any objective runner with the same isolation and seeds as run_repeated.

    ``n_jobs=1`` is serial; ``-1`` uses all available CPUs. Parallel runs require
    ``ezmab[parallel]``. An environment instance is copied per trajectory; a
    zero-argument environment factory can be supplied instead.
    """
    horizon = integer(horizon, "horizon")
    repetitions = integer(repetitions, "repetitions", minimum=1)
    seed = integer(seed, "seed")
    seeds, execution, results = _repetitions(
        runner, environment, policy_factory, horizon, repetitions, seed, n_jobs
    )
    actions = np.empty((repetitions, horizon), dtype=np.int64)
    rewards = np.empty((repetitions, horizon))
    metrics = None
    for i, result in enumerate(results):
        if metrics is None:
            objective, settings = result.objective, result.settings
            if any(
                np.asarray(v).shape[:1] != (horizon,) for v in result.metrics.values()
            ):
                raise ValueError(
                    "each metric must have the pull horizon as its first axis"
                )
            metrics = {
                k: np.empty(
                    (repetitions, *np.asarray(v).shape), dtype=np.asarray(v).dtype
                )
                for k, v in result.metrics.items()
            }
        if result.objective != objective or result.settings != settings:
            raise ValueError(
                "objective and settings must be identical across repetitions"
            )
        if result.metrics.keys() != metrics.keys():
            raise ValueError("metric names must be identical across repetitions")
        actions[i], rewards[i] = result.actions, result.rewards
        for key, values in result.metrics.items():
            if np.asarray(values).shape != metrics[key].shape[1:]:
                raise ValueError(f"metric {key!r} changed shape across repetitions")
            metrics[key][i] = values
    return ObjectiveRepeatedResult(
        actions, rewards, metrics, seeds, seed, objective, settings, execution
    )
