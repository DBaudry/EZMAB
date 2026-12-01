"""SDA round semantics, history storage, and frozen action traces."""

import json
from pathlib import Path

import numpy as np
import pytest

from ezmab import (
    LBSDA,
    RBSDA,
    SSMC,
    SSMCStar,
    UCB,
    StationaryBandit,
    run,
    sqrt_log_exploration,
)
from ezmab.state import RewardHistory, RunningStatistics


REFERENCE = json.loads(
    (Path(__file__).parent / "fixtures/subsampling_reference.json").read_text()
)


class TapeArm:
    variance = 1.0
    support = (-np.inf, np.inf)

    def __init__(self, mean, rewards):
        self.mean = mean
        self.rewards = iter(rewards)

    def sample(self, rng, size=None):
        return next(self.rewards)


def _case_id(case):
    return "-".join(str(case[key]) for key in (
        "policy", "problem", "forced_exploration", "seed", "horizon"
    ))


@pytest.mark.parametrize("case", REFERENCE["cases"], ids=_case_id)
def test_actions_and_observations_match_frozen_traces(case):
    problem = REFERENCE["problems"][case["problem"]]
    environment = StationaryBandit([
        TapeArm(mean, rewards)
        for mean, rewards in zip(problem["means"], problem["rewards"])
    ])
    exploration = {
        "none": None,
        "sqrt_log": sqrt_log_exploration,
        "constant_3_5": lambda r: 3.5,
    }[case["forced_exploration"]]
    policy_type = RBSDA if case["policy"] == "RBSDA" else LBSDA
    policy = policy_type(environment.n_arms, forced_exploration=exploration)
    result = run(environment, policy, case["horizon"], seed=case["seed"])
    np.testing.assert_array_equal(result.actions, case["actions"])
    np.testing.assert_array_equal(result.rewards, case["rewards"])
    for arm in range(environment.n_arms):
        assert policy.stats.history.values(arm) == tuple(result.rewards[result.actions == arm])


def test_history_is_optional_and_reset_with_statistics():
    assert UCB(2).stats.history is None
    stats = RunningStatistics(2, store_history=True)
    stats.update(0, 2)
    stats.update(1, -1)
    stats.update(0, 4)
    assert stats.history.values(0) == (2, 4)
    assert stats.history.values(1) == (-1,)
    assert stats.history.block_mean(0, 0, 2) == 3
    assert stats.history.block_mean(0, 1, 1) == 4
    snapshot = stats.history.values(0)
    stats.reset()
    assert snapshot == (2, 4)
    assert stats.history.values(0) == stats.history.values(1) == ()
    assert stats.n_observations == 0


@pytest.mark.parametrize("start,size", [(-1, 1), (0, 0), (0, 3), (2, 1)])
def test_history_rejects_incomplete_or_empty_blocks(start, size):
    history = RewardHistory(1)
    history.append(0, 1)
    history.append(0, 2)
    with pytest.raises(ValueError):
        history.block_mean(0, start, size)


@pytest.mark.parametrize("policy_type", [RBSDA, LBSDA])
def test_challengers_are_frozen_until_the_round_is_complete(policy_type):
    policy = policy_type(3)
    for arm, reward in [(0, 0), (0, 0), (1, 1), (2, 1)]:
        policy.update(arm, reward)
    rng = np.random.default_rng(42)
    first = policy.select(rng)
    assert policy.leader == 0
    assert policy.round_number == 1
    assert set(policy.pending_arms) == {1, 2}
    state = rng.bit_generator.state
    assert policy.select(rng) == first
    assert rng.bit_generator.state == state
    policy.update(first, 100)
    other = 3 - first
    assert policy.select(rng) == other
    assert policy.leader == 0
    assert policy.round_number == 1
    policy.update(other, 0)
    assert policy.pending_arms == ()
    policy.select(rng)
    assert policy.round_number == 2
    assert policy.leader == first


@pytest.mark.parametrize("policy_type", [RBSDA, LBSDA])
def test_leader_is_retained_when_counts_and_reward_sums_tie_again(policy_type):
    policy = policy_type(3)
    rng = np.random.default_rng(5)
    for arm in range(3):
        assert policy.select(rng) == arm
        policy.update(arm, 0)
    leader = policy.select(rng)
    policy.update(leader, 0)
    for _ in range(2):
        policy.update(policy.select(rng), 0)
    np.testing.assert_array_equal(policy.stats.counts, [2, 2, 2])
    assert policy.select(rng) == leader
    assert policy.leader == leader


def test_tied_counts_are_broken_by_reward_sums():
    policy = LBSDA(3)
    for arm, rewards in enumerate([[0, 0], [1, 1], [-10]]):
        for reward in rewards:
            policy.update(arm, reward)
    assert policy.select(np.random.default_rng(0)) == 1
    assert policy.leader == 1


def test_forced_exploration_is_evaluated_once_per_round():
    calls = []

    def threshold(round_number):
        calls.append(round_number)
        return 3.5

    policy = LBSDA(3, forced_exploration=threshold)
    for arm, reward in [(0, 1), (0, 1), (1, 0), (2, 0)]:
        policy.update(arm, reward)
    rng = np.random.default_rng(0)
    first = policy.select(rng)
    assert set(policy.pending_arms) == {1, 2}
    assert policy.select(rng) == first
    policy.update(first, 0)
    policy.update(policy.select(rng), 0)
    assert calls == [1]
    policy.select(rng)
    assert calls == [1, 2]


@pytest.mark.parametrize("policy_type", [SSMC, SSMCStar])
def test_ssmc_rescans_after_a_challenger_wins(policy_type):
    policy = policy_type(2, forced_exploration=None)
    for arm, rewards in enumerate(([0, 1, 0, .5], [0, .5])):
        for reward in rewards:
            policy.update(arm, reward)

    rng = np.random.default_rng(42)
    assert policy.select(rng) == 1
    policy.update(1, .75)

    # Arm 1 beats the first size-three block, but loses to the latest block.
    assert policy.select(rng) == 1
    assert policy.leader == 0


@pytest.mark.parametrize("policy_type", [SSMC, SSMCStar])
def test_ssmc_scans_all_blocks_when_a_tied_challenger_becomes_eligible(policy_type):
    policy = policy_type(2, forced_exploration=None, bernoulli_shortcut=True)
    for arm in range(2):
        policy.update(arm, 0)
        policy.update(arm, 1)

    rng = np.random.default_rng(42)
    selected = policy.select(rng)
    assert selected == policy.leader
    policy.update(selected, 1)

    # The challenger now ties the first block and loses to the latest block.
    assert policy.select(rng) == 1 - selected


def test_ssmc_star_only_compares_new_complete_disjoint_blocks():
    policy = SSMCStar(2, forced_exploration=None)
    for arm, rewards in enumerate(([1, 0, 1, 0], [0, 0])):
        for reward in rewards:
            policy.update(arm, reward)

    rng = np.random.default_rng(42)
    assert policy.select(rng) == 0
    policy.update(0, 0)
    assert policy.select(rng) == 0
    policy.update(0, 0)
    assert policy.select(rng) == 1


def test_ssmc_star_checks_a_completed_bernoulli_block_ending_in_one():
    policy = SSMCStar(2, forced_exploration=None, bernoulli_shortcut=True)
    for arm, rewards in enumerate(([1, 1, 1, 1, 0], [0, 1])):
        for reward in rewards:
            policy.update(arm, reward)

    rng = np.random.default_rng(42)
    assert policy.select(rng) == 0
    policy.update(0, 1)
    assert policy.select(rng) == 1


def test_update_must_match_the_planned_action_and_invalid_rewards_do_not_consume_it():
    policy = LBSDA(2)
    for arm, reward in [(0, 1), (0, 1), (1, 0)]:
        policy.update(arm, reward)
    assert policy.select(np.random.default_rng(0)) == 0
    with pytest.raises(ValueError, match="next arm"):
        policy.update(1, 0)
    with pytest.raises(ValueError, match="finite"):
        policy.update(0, np.nan)
    assert policy.pending_arms == (0,)
    assert policy.stats.n_observations == 3


@pytest.mark.parametrize("threshold", [-1, np.nan, np.inf])
def test_invalid_exploration_thresholds_are_rejected(threshold):
    policy = LBSDA(1, forced_exploration=lambda r: threshold)
    policy.update(0, 0)
    with pytest.raises(ValueError):
        policy.select(np.random.default_rng(0))
    assert policy.round_number == 0
    assert policy.pending_arms == ()


class LastStartRNG:
    def __init__(self):
        self.stops = []

    def integers(self, stop):
        self.stops.append(stop)
        return stop - 1

    def shuffle(self, values):
        pass


@pytest.mark.parametrize("include_last_block,expected_arm,stop", [(False, 1, 2), (True, 0, 3)])
def test_rb_block_endpoint_is_explicit(include_last_block, expected_arm, stop):
    policy = RBSDA(2, include_last_block=include_last_block)
    for reward in [0, 0, 9]:
        policy.update(0, reward)
    policy.update(1, 1)
    rng = LastStartRNG()
    assert policy.select(rng) == expected_arm
    assert rng.stops == [stop]


@pytest.mark.parametrize("policy_type", [RBSDA, LBSDA])
@pytest.mark.parametrize("horizon", [0, 1, 2, 5, 6])
def test_short_and_partial_round_budgets_and_reset(policy_type, horizon):
    def environment():
        return StationaryBandit([TapeArm(0, [0] * 10) for _ in range(3)])

    policy = policy_type(3)
    result = run(environment(), policy, horizon, seed=7)
    assert result.horizon == policy.stats.n_observations == horizon
    assert sum(len(policy.stats.history.values(arm)) for arm in range(3)) == horizon
    if horizon == 5:
        assert policy.round_number == 2
        assert len(policy.pending_arms) == 1
    repeated = run(environment(), policy, horizon, seed=7)
    np.testing.assert_array_equal(repeated.actions, result.actions)
    policy.reset()
    assert policy.leader is None
    assert policy.round_number == 0
    assert policy.pending_arms == ()
    assert all(policy.stats.history.values(arm) == () for arm in range(3))


@pytest.mark.parametrize("policy_type", [RBSDA, LBSDA])
def test_single_arm_sda_has_no_duels(policy_type):
    policy = policy_type(1)
    result = run(StationaryBandit([TapeArm(-1, [-1] * 10)]), policy, 10, seed=3)
    np.testing.assert_array_equal(result.actions, 0)
    np.testing.assert_array_equal(result.pseudo_regret, 0)
