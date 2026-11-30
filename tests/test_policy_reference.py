"""Seeded regression traces for stationary policy actions and rewards."""

import json
from pathlib import Path

import numpy as np
import pytest

from ezmab import (
    NPTS, BDS, RDS, GeneralizedNPTS, BootstrapThompsonSampling, ReBoot, ReBootG,
    IMED, SGB, ScheduledSGB, SAMBA,
)
from ezmab.components import PowerDecay

DATA = json.loads((Path(__file__).parent / "fixtures/policy_reference.json").read_text())
FACTORIES = {
    "NPTS": NPTS, "BDS": BDS, "RDS": RDS, "GeneralizedNPTS": GeneralizedNPTS,
    "BootstrapThompsonSampling": BootstrapThompsonSampling, "ReBoot": ReBoot, "ReBootG": ReBootG,
    "IMED": IMED, "SGB": SGB, "ScheduledSGB": lambda n: ScheduledSGB(n, PowerDecay()), "SAMBA": SAMBA,
}


@pytest.mark.parametrize("case", DATA["cases"], ids=lambda c: f"{c['policy']}-{c['problem']}-{c['seed']}")
def test_policy_matches_frozen_action_and_reward_trace(case):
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
