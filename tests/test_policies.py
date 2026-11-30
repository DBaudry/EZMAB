"""Initialization, sufficient statistics, conjugate posteriors, and decisions."""

import numpy as np
import pytest

from mab_library import LBSDA, RBSDA, UCB, BernoulliThompsonSampling, GaussianThompsonSampling
from mab_library.state import RunningStatistics


POLICIES = [UCB, BernoulliThompsonSampling, GaussianThompsonSampling, RBSDA, LBSDA]


@pytest.mark.parametrize("policy_type", POLICIES)
def test_each_arm_is_initialized_once_and_reset_discards_observations(policy_type):
    policy = policy_type(3)
    rng = np.random.default_rng(0)
    for arm, reward in enumerate([1.0, 0.0, 1.0]):
        assert policy.select(rng) == arm
        policy.update(arm, reward)
    np.testing.assert_array_equal(policy.stats.counts, [1, 1, 1])
    assert policy.stats.n_observations == 3
    policy.reset()
    assert policy.stats.n_observations == 0
    np.testing.assert_array_equal(policy.stats.reward_sums, 0)
    assert policy.select(rng) == 0


def test_running_statistics_track_observed_counts_and_means():
    stats = RunningStatistics(3)
    for arm, reward in [(0, 2), (2, -4), (0, 4)]:
        stats.update(arm, reward)
    np.testing.assert_array_equal(stats.counts, [2, 0, 1])
    np.testing.assert_allclose(stats.means, [3, 0, -4])
    assert stats.n_observations == 3


def test_ucb_bonus_can_favor_an_underexplored_arm():
    exploratory = UCB(2)
    greedy = UCB(2, exploration=0)
    for policy in [exploratory, greedy]:
        for _ in range(10):
            policy.update(0, 1)
        policy.update(1, 0)
    assert exploratory.select(np.random.default_rng(0)) == 1
    assert greedy.select(np.random.default_rng(0)) == 0


def test_ucb_randomizes_exact_ties():
    policy = UCB(2)
    policy.update(0, 1)
    policy.update(1, 1)
    rng = np.random.default_rng(0)
    assert {policy.select(rng) for _ in range(50)} == {0, 1}


def test_beta_posterior_distinguishes_prior_counts_from_observations():
    policy = BernoulliThompsonSampling(2, alpha=2, beta=3)
    for reward in [1, 0, 1]:
        policy.update(0, reward)
    np.testing.assert_allclose(policy.posterior_alpha, [4, 2])
    np.testing.assert_allclose(policy.posterior_beta, [4, 3])
    np.testing.assert_array_equal(policy.stats.counts, [3, 0])
    policy.reset()
    np.testing.assert_allclose(policy.posterior_alpha, [2, 2])
    np.testing.assert_allclose(policy.posterior_beta, [3, 3])


@pytest.mark.parametrize("reward", [-1, 0.2, 2, np.nan, np.inf])
def test_bernoulli_ts_rejects_nonbinary_rewards_without_changing_state(reward):
    policy = BernoulliThompsonSampling(1)
    with pytest.raises(ValueError):
        policy.update(0, reward)
    assert policy.stats.n_observations == 0


def test_gaussian_flat_prior_and_known_variance_posterior():
    policy = GaussianThompsonSampling(2, observation_variance=[2, 9])
    assert np.all(np.isnan(policy.posterior_mean))
    assert np.all(np.isinf(policy.posterior_variance))
    policy.update(0, 3)
    policy.update(0, 1)
    policy.update(1, -4)
    np.testing.assert_allclose(policy.posterior_mean, [2, -4])
    np.testing.assert_allclose(policy.posterior_variance, [1, 9])
    policy.reset()
    assert np.all(np.isinf(policy.posterior_variance))


@pytest.mark.parametrize("variance", [0, -1, np.nan, np.inf, [1, 0], [1, 2, 3], [[1, 2]]])
def test_gaussian_ts_rejects_invalid_known_variances(variance):
    with pytest.raises(ValueError):
        GaussianThompsonSampling(2, observation_variance=variance)


@pytest.mark.parametrize("policy_type", POLICIES)
@pytest.mark.parametrize("n_arms,error", [(0, ValueError), (-1, ValueError), (1.5, TypeError), (True, TypeError)])
def test_policy_requires_a_positive_integer_number_of_arms(policy_type, n_arms, error):
    with pytest.raises(error):
        policy_type(n_arms)


@pytest.mark.parametrize("kwargs", [{"alpha": 0}, {"beta": -1}, {"alpha": np.inf}])
def test_beta_priors_must_be_positive_and_finite(kwargs):
    with pytest.raises(ValueError):
        BernoulliThompsonSampling(2, **kwargs)


@pytest.mark.parametrize("exploration", [-1, np.nan, np.inf])
def test_ucb_requires_a_nonnegative_finite_exploration_scale(exploration):
    with pytest.raises(ValueError):
        UCB(2, exploration=exploration)
