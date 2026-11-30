"""Simulation owns reward generation, random streams, and trajectory logs."""

import numpy as np

from .._validation import integer
from ..environments import StationaryBandit
from ..evaluation import cumulative_pseudo_regret
from ..policies import Policy
from .result import SimulationResult


def run(
    environment: StationaryBandit,
    policy: Policy,
    horizon: int,
    *,
    seed: int | None = None,
) -> SimulationResult:
    """Reset a policy and execute exactly ``horizon`` single-arm pulls.

    Initialization pulls count toward the horizon, including horizons shorter
    than the number of arms. The same integer seed reproduces a run, even when
    the policy object is reused. Reward and policy RNGs use separate child
    streams, and NumPy's global random state is never used. Policies retain
    their final learned state; result logs are owned by the returned object.
    """
    horizon = integer(horizon, "horizon")
    if policy.n_arms != environment.n_arms:
        raise ValueError("policy and environment must have the same number of arms")
    if seed is not None:
        seed = integer(seed, "seed")
    reward_seed, policy_seed = np.random.SeedSequence(seed).spawn(2)
    reward_rng = np.random.default_rng(reward_seed)
    policy_rng = np.random.default_rng(policy_seed)

    actions = np.empty(horizon, dtype=np.int64)
    rewards = np.empty(horizon, dtype=float)
    policy.reset()
    for t in range(horizon):
        arm = policy.select(policy_rng)
        reward = environment.pull(arm, reward_rng)
        policy.update(arm, reward)
        actions[t] = arm
        rewards[t] = reward

    return SimulationResult(
        actions=actions,
        rewards=rewards,
        pseudo_regret=cumulative_pseudo_regret(actions, environment.means),
        seed=seed,
    )
