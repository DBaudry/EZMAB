"""Pull budgets, trace integrity, policy learning, and random-stream isolation."""

import numpy as np
import pytest

from mab_library import (
    UCB,
    Bernoulli,
    BernoulliThompsonSampling,
    Gaussian,
    GaussianThompsonSampling,
    Policy,
    StationaryBandit,
    run,
)


class FixedPolicy(Policy):
    def __init__(self, n_arms, extra_random_draws=0):
        super().__init__(n_arms)
        self.extra_random_draws = extra_random_draws

    def select(self, rng):
        rng.random(self.extra_random_draws)
        return 0


class CountingArm:
    mean = 0.5
    variance = 0.0
    support = (0.5, 0.5)

    def __init__(self):
        self.calls = 0

    def sample(self, rng, size=None):
        self.calls += 1
        return 0.5


@pytest.mark.parametrize("horizon", [0, 1, 2, 17])
def test_horizon_counts_all_actual_reward_samples_including_initialization(horizon):
    arms = [CountingArm() for _ in range(3)]
    policy = UCB(3)
    result = run(StationaryBandit(arms), policy, horizon, seed=1)
    assert sum(arm.calls for arm in arms) == horizon
    assert policy.stats.n_observations == horizon
    assert result.horizon == horizon
    assert result.actions.shape == result.rewards.shape == result.pseudo_regret.shape == (horizon,)
    assert result.total_reward == 0.5 * horizon
    assert result.final_pseudo_regret == 0


@pytest.mark.parametrize(
    "environment,policy",
    [
        (StationaryBandit([Bernoulli(0.2), Bernoulli(0.8)]), UCB(2)),
        (StationaryBandit([Bernoulli(0.2), Bernoulli(0.8)]), BernoulliThompsonSampling(2)),
        (StationaryBandit([Gaussian(0, 1), Gaussian(1, 2)]), GaussianThompsonSampling(2, [1, 4])),
    ],
)
def test_reused_policy_and_environment_reproduce_the_same_seed(environment, policy):
    first = run(environment, policy, 100, seed=42)
    second = run(environment, policy, 100, seed=42)
    np.testing.assert_array_equal(first.actions, second.actions)
    np.testing.assert_array_equal(first.rewards, second.rewards)
    np.testing.assert_array_equal(first.pseudo_regret, second.pseudo_regret)
    np.testing.assert_array_equal(policy.stats.counts, np.bincount(second.actions, minlength=2))
    assert policy.stats.n_observations == 100


def test_policy_random_draws_cannot_shift_the_reward_stream():
    environment = StationaryBandit([Gaussian(0, 1)])
    first = run(environment, FixedPolicy(1, extra_random_draws=0), 30, seed=12)
    second = run(environment, FixedPolicy(1, extra_random_draws=100), 30, seed=12)
    np.testing.assert_array_equal(first.rewards, second.rewards)
    np.testing.assert_array_equal(first.pseudo_regret, 0)
    assert np.any(first.rewards != 0)
    other_seed = run(environment, FixedPolicy(1), 30, seed=13)
    assert not np.array_equal(first.rewards, other_seed.rewards)


def test_run_does_not_modify_numpy_global_random_state():
    before = np.random.get_state()
    run(StationaryBandit([Bernoulli(0.4), Bernoulli(0.6)]), UCB(2), 20, seed=6)
    after = np.random.get_state()
    assert before[0] == after[0]
    np.testing.assert_array_equal(before[1], after[1])
    assert before[2:] == after[2:]


@pytest.mark.parametrize("policy_type", [UCB, BernoulliThompsonSampling, GaussianThompsonSampling])
def test_trace_and_regret_match_the_sampled_arms(policy_type):
    environment = StationaryBandit([Bernoulli(0), Bernoulli(1)])
    policy = policy_type(2)
    result = run(environment, policy, 200, seed=10)
    np.testing.assert_array_equal(result.rewards, result.actions)
    np.testing.assert_array_equal(result.pseudo_regret, np.cumsum(result.actions == 0))
    np.testing.assert_array_equal(result.cumulative_reward, np.cumsum(result.rewards))
    assert (result.actions == 1).sum() >= 150


def test_empty_run_resets_learned_state():
    policy = UCB(1)
    policy.update(0, 1)
    result = run(StationaryBandit([Bernoulli(1)]), policy, 0, seed=0)
    assert policy.stats.n_observations == 0
    assert result.cumulative_reward.size == 0


@pytest.mark.parametrize("arm,error", [(-1, IndexError), (2, IndexError), (0.5, TypeError), (True, TypeError)])
def test_environment_rejects_invalid_arm_indices(arm, error):
    environment = StationaryBandit([Bernoulli(0), Bernoulli(1)])
    with pytest.raises(error):
        environment.pull(arm, np.random.default_rng(0))


def test_environment_snapshots_the_arm_sequence_and_protects_reference_means():
    arms = [Bernoulli(0.2), Bernoulli(0.8)]
    environment = StationaryBandit(arms)
    arms.clear()
    means = environment.means
    means.fill(0)
    assert environment.n_arms == 2
    np.testing.assert_allclose(environment.means, [0.2, 0.8])


def test_empty_environment_and_arm_count_mismatch_are_rejected():
    with pytest.raises(ValueError):
        StationaryBandit([])
    with pytest.raises(ValueError, match="same number of arms"):
        run(StationaryBandit([Bernoulli(1)]), UCB(2), 10)


@pytest.mark.parametrize("horizon,error", [(-1, ValueError), (1.5, TypeError), (True, TypeError)])
def test_invalid_horizons_are_rejected(horizon, error):
    with pytest.raises(error):
        run(StationaryBandit([Bernoulli(1)]), UCB(1), horizon)


@pytest.mark.parametrize("seed,error", [(-1, ValueError), (1.5, TypeError), (True, TypeError)])
def test_invalid_seeds_are_rejected(seed, error):
    with pytest.raises(error):
        run(StationaryBandit([Bernoulli(1)]), UCB(1), 1, seed=seed)
