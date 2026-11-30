"""Frozen historical source traces; tests do not import archived repositories."""

import json
from pathlib import Path

import numpy as np
import pytest

from mab_library import (
    NPTS, BDS, RDS, GeneralizedNPTS, BootstrapThompsonSampling, ReBoot, ReBootG,
    IMED, SGB, ScheduledSGB, SAMBA,
)
from mab_library.components import PowerDecay

DATA = json.loads((Path(__file__).parent / "fixtures/policy_reference.json").read_text())
FACTORIES = {
    "NPTS": NPTS, "BDS": BDS, "RDS": RDS, "Generalized_NPTS": GeneralizedNPTS,
    "vanilla_bootstrap": BootstrapThompsonSampling, "ReBoot": ReBoot, "ReBootG": ReBootG,
    "IMED": IMED, "SGB": SGB, "SGB_decay": lambda n: ScheduledSGB(n, PowerDecay()), "SAMBA": SAMBA,
}


@pytest.mark.parametrize("case", DATA["cases"], ids=lambda c: f"{c['policy']}-{c['problem']}-{c['seed']}")
def test_migrated_policy_matches_archived_action_and_reward_trace(case):
    problem = DATA["problems"][case["problem"]]
    policy = FACTORIES[case["policy"]](len(problem["means"]))
    rng = np.random.default_rng(np.random.SeedSequence(case["seed"]).spawn(2)[1])
    tapes = [iter(x) for x in problem["rewards"]]
    actions, rewards = [], []
    for _ in range(case["horizon"]):
        arm = policy.select(rng)
        reward = next(tapes[arm])
        policy.update(arm, reward)
        actions.append(arm)
        rewards.append(reward)
    np.testing.assert_array_equal(actions, case["actions"])
    np.testing.assert_array_equal(rewards, case["rewards"])
