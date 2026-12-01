"""Numerical identities and state transitions for the fast-paper policies."""

import numpy as np
import pytest
from scipy.optimize import minimize_scalar

from ezmab import (
    Bernoulli,
    StationaryBandit,
    FIMED,
    FMED,
    OIMED,
    OMED,
    DiscretizedIMED,
    run,
    run_repeated,
)
from ezmab.components import BoundedKinf, BernoulliKL, SoftBayes, UpperBoundedSupport


@pytest.mark.parametrize("p,target", [(0.2, 0.6), (0.6, 0.9), (0.05, 0.4)])
def test_dual_value_and_derivative_agree_with_bernoulli_closed_form(p, target):
    value, slope = BoundedKinf().value_and_gradient([0.0, 1.0], target, [1 - p, p])
    assert value == pytest.approx(BernoulliKL()(p, target), abs=1e-10)
    assert slope == pytest.approx((target - p) / (target * (1 - target)), abs=1e-9)


def test_semi_bounded_dual_matches_independent_scalar_optimization():
    x, target = np.array([-7.0, -0.8, 0.2, 0.6]), 0.4
    oracle = BoundedKinf(UpperBoundedSupport(1.0))
    value, slope = oracle.value_and_gradient(x, target)
    reference = minimize_scalar(
        lambda l: -np.log1p(l * (target - x)).mean(),
        bounds=(0, 1 / (1 - target)),
        method="bounded",
        options={"xatol": 1e-14},
    )
    assert value == pytest.approx(-reference.fun, abs=1e-7)
    eps = 1e-6
    assert slope == pytest.approx(
        (oracle(x, target + eps) - oracle(x, target - eps)) / (2 * eps), rel=1e-6
    )


def test_soft_bayes_matches_two_asset_update():
    for normalized in [False, True]:
        algorithm = SoftBayes(normalize_rate=normalized)
        allocation, payoff, n = 0.3, 1.7, 9
        eta = np.sqrt(np.log(2) / (4 * n))
        following = np.sqrt(np.log(2) / (4 * (n + 1)))
        if normalized:
            eta, following = eta / (1 + eta), following / (1 + following)
        expected = allocation * (
            1 - eta + eta * payoff / (1 - allocation + allocation * payoff)
        )
        expected = expected * following / eta + 0.5 * (1 - following / eta)
        assert algorithm(allocation, payoff, n) == pytest.approx(expected)


def test_fast_tangent_is_transported_without_resolving_untouched_arm():
    class CountingOracle:
        def __init__(self):
            self.calls = 0

        def __call__(self, x, target):
            return BoundedKinf()(x, target)

        def value_and_gradient(self, observations, target):
            self.calls += 1
            return BoundedKinf().value_and_gradient(observations, target)

    oracles = [CountingOracle(), CountingOracle()]
    # Separate modular oracles make per-arm solves observable.
    policy = FIMED(2, divergence=oracles)
    policy.update(0, 0.1)
    policy.update(1, 0.7)
    policy.divergences()
    old_value, old_gradient = policy._values[0], policy._gradients[0]
    calls = policy._oracles[0].calls
    policy.update(1, 0.9)
    divergences = policy.divergences()
    assert policy._oracles[0].calls == calls
    assert divergences[0] == pytest.approx(old_value + old_gradient * 0.1)
    assert divergences[0] <= BoundedKinf()([0.1], 0.8) + 1e-12


@pytest.mark.parametrize("cls", [OIMED, OMED])
def test_online_pair_update_uses_new_portfolio_and_no_history(cls):
    policy = cls(2)
    rng = np.random.default_rng(42)
    for reward in [0.8, 0.2]:
        arm = policy.select(rng)
        policy.update(arm, reward)
    # Highest empirical mean breaks the equal-count leadership tie.
    assert policy.select(rng) == 1
    assert policy.select(rng) == 1  # queued action is stable until observation
    payoff = (1 - 0.1) / (1 - 0.8)
    new = SoftBayes()(0.5, payoff, 1)
    policy.update(1, 0.1)
    assert policy.portfolios[1, 0] == pytest.approx(new)
    assert policy.log_wealth[1, 0] == pytest.approx(np.log(1 - new + new * payoff))
    assert policy.pair_counts[1, 0] == 1
    assert policy.stats.history is None


@pytest.mark.parametrize("factory", [FIMED, FMED, OIMED, OMED, DiscretizedIMED])
def test_fast_policies_reset_and_short_horizons(factory):
    environment = StationaryBandit([Bernoulli(0.2), Bernoulli(0.7), Bernoulli(0.4)])
    policy = factory(3)
    first = run(environment, policy, 200, seed=9)
    second = run(environment, policy, 200, seed=9)
    np.testing.assert_array_equal(first.actions, second.actions)
    np.testing.assert_array_equal(first.rewards, second.rewards)
    assert policy.stats.n_observations == 200
    assert len(run(environment, policy, 2, seed=9).actions) == 2


@pytest.mark.parametrize("factory", [FIMED, FMED, OIMED, OMED, DiscretizedIMED])
def test_fast_policy_parallel_reproducibility(factory):
    env = StationaryBandit([Bernoulli(0.2), Bernoulli(0.7)])
    serial = run_repeated(env, lambda: factory(2), 40, 3, seed=8, n_jobs=1)
    parallel = run_repeated(env, lambda: factory(2), 40, 3, seed=8, n_jobs=2)
    np.testing.assert_array_equal(serial.actions, parallel.actions)
    np.testing.assert_array_equal(serial.rewards, parallel.rewards)


def test_discretization_preserves_mean_in_expectation_and_storage_is_fixed():
    policy = DiscretizedIMED(1, grid=[0, 0.5, 1])
    rng = np.random.default_rng(67)
    for _ in range(5000):
        policy.update(policy.select(rng), 0.3)
    assert policy.grid_counts.shape == (1, 3)
    assert policy.grid_counts.sum() == 5000
    rounded_mean = float((policy.grid_counts @ policy.grid / 5000)[0])
    assert rounded_mean == pytest.approx(0.3, abs=0.015)
    assert policy.stats.means[0] == pytest.approx(0.3)
    assert policy.stats.history is None


@pytest.mark.parametrize("factory", [OIMED, OMED, DiscretizedIMED])
def test_invalid_pending_updates_do_not_mutate_statistics(factory):
    policy = factory(2)
    arm = policy.select(np.random.default_rng(0))
    with pytest.raises(ValueError):
        policy.update(1 - arm, 0.2)
    with pytest.raises(ValueError):
        policy.update(arm, 1.1)
    assert policy.stats.n_observations == 0


def test_fast_boundary_tangent_can_leave_upper_endpoint():
    policy = FIMED(2)
    policy.update(0, 0.0)
    policy.update(1, 1.0)
    assert np.isinf(policy.divergences()[0])
    policy.update(1, 0.0)
    assert policy.divergences()[0] == pytest.approx(np.log(2))


def test_binary_empirical_divergence_has_closed_form_for_paper_grouping():
    rng = np.random.default_rng(42)
    for size in [5, 17, 100]:
        samples = rng.binomial(1, 0.4, size)
        for target in [0.6, 0.8, 0.95]:
            if target > samples.mean():
                assert BoundedKinf()(samples, target) == pytest.approx(
                    BernoulliKL()(samples.mean(), target), abs=1e-10
                )
