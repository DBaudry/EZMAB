"""Independent checks against published revenue algorithms, not local archives.

BanditQ reference equations are adapted from Abhishek Sinha's MIT-licensed
MATLAB implementation at commit 54fc54f44782728663296940a4f748fc21aef695.
See LICENSES/BanditQ-MIT.txt and docs/revenue-paper-audit.md for provenance.
The Slivkins reference constructs resource outcomes and uses multiplicative
weights directly, independently of the maintained log-weight implementation.
"""

import numpy as np
import pytest
from scipy.special import softmax

from mab_library import BanditQ, Bernoulli, LagrangeBwK, RevenueBandit, run_revenue


def author_log_opt(z):
    # log_opt.m: Newton on the KKT multiplier, with tighter stopping tolerance.
    estimate = -max(z) - 1
    for _ in range(500):
        value = np.sum(1 / (z + estimate)) + 1
        if abs(value) < 1e-10 and max(z + estimate) < 0:
            point = -1 / (z + estimate)
            return np.log(point).sum() + point @ z, point
        derivative = -np.sum(1 / (z + estimate) ** 2)
        estimate -= value / derivative
    raise AssertionError("author KKT solver did not converge")


@pytest.mark.parametrize("limits", [[0], [0.05, 0.1], [0.1, 0, 0.05, 0, 0]])
@pytest.mark.parametrize("seed", [0, 42])
def test_banditq_matches_author_matlab_updates(limits, seed):
    n, horizon = len(limits), 2000
    policy = BanditQ(n, limits, horizon)
    rng = np.random.default_rng(seed)
    reward_rng = np.random.default_rng(seed + 1)
    queue, cumulative = np.zeros(n), np.zeros(n)
    p, gamma, eta, scale = np.full(n, 1 / n), 0.5, float(n), 1.0
    for t in range(1, 101):
        allocation = (1 - gamma) * p + gamma / n
        arm = policy.select(rng)
        np.testing.assert_allclose(
            policy.last_allocation, allocation, rtol=2e-8, atol=1e-9
        )
        # Includes zero rewards and fractional [0,1] observations.
        reward = float(reward_rng.choice([0, 0.25, 1]))
        queue = np.maximum(0, queue + limits - np.eye(n)[arm] * reward)
        scores = np.eye(n)[arm] * reward * (queue + np.sqrt(horizon)) / allocation
        cumulative += scores
        optimum, _ = author_log_opt(eta * scores - 1 / p)
        scale += (optimum + n - eta * (p @ scores) - np.log(p).sum()) / eta
        eta = n / scale
        _, p = author_log_opt(eta * cumulative)
        gamma = min(0.5, np.sqrt(n / t))
        policy.update(arm, reward)
        np.testing.assert_allclose(policy.queue, queue, atol=1e-12)
        np.testing.assert_allclose(policy.eta, eta, rtol=2e-8, atol=1e-9)
        np.testing.assert_allclose(policy.probabilities, p, rtol=2e-8, atol=1e-9)


@pytest.mark.parametrize("limits", [[1], [0.05, 0.1], [0, 0.1, 0], [0, 0]])
@pytest.mark.parametrize("eta", [1, 3])
def test_lagrange_matches_paper_resource_game(limits, eta):
    # COLT 2023 Eq. (3.1), Algorithm 1; EXP3.P from Auer et al. Fig. 3.
    limits = np.array(limits, dtype=float)
    n, horizon, delta = len(limits), 2000, 0.05
    policy = LagrangeBwK(n, limits, horizon, eta=eta, delta=delta)
    positive = np.flatnonzero(limits)
    d = len(positive) + 1  # time is always a dual action
    b = min(limits[positive]) if len(positive) else 1
    signs = np.r_[-np.ones(len(positive)), 1]
    primal, dual = np.ones(n), np.ones(d)
    gamma = min(0.6, 2 * np.sqrt(0.6 * n * np.log(max(2, n)) / horizon))
    alpha = 2 * np.sqrt(np.log(n * horizon / delta))
    dual_step = np.sqrt(8 * np.log(d) / horizon)
    rng = np.random.default_rng(42)
    for t in range(100):
        allocation = (1 - gamma) * primal / primal.sum() + gamma / n
        rho = dual / dual.sum()  # fixed BEFORE seeing the outcome
        arm = policy.select(rng)
        np.testing.assert_allclose(policy.last_allocation, allocation, atol=1e-12)
        reward = [0, 0.5, 1][t % 3]
        consumption = np.r_[
            [b * reward / limits[i] if i == arm else 0 for i in positive], b
        ]
        costs = reward + eta * signs * (1 - consumption / b)
        costs = (costs + eta) / (1 + eta / b)
        assert np.all(costs >= -1e-14) and np.all(costs <= 1 + 1e-14)
        gain = rho @ costs if len(positive) else reward
        estimated = np.eye(n)[arm] * gain / allocation
        bonus = alpha / (allocation * np.sqrt(n * horizon))
        primal *= np.exp(gamma / (3 * n) * (estimated + bonus))
        primal /= primal.max()
        dual *= np.exp(-dual_step * costs)
        dual /= dual.max()
        policy.update(arm, reward)
        np.testing.assert_allclose(
            softmax(policy.weights), primal / primal.sum(), atol=1e-12
        )
        np.testing.assert_allclose(
            softmax(policy.constraint_weights), dual / dual.sum(), atol=1e-12
        )


def test_lagrange_multiplier_default_uses_rescaled_budget():
    policy = LagrangeBwK(2, [0.4, 0.5], 2000)
    regret_proxy = np.sqrt(2 * 2000 * np.log(3 * 2000 / policy.delta))
    assert policy.eta == pytest.approx(max(1, np.sqrt(0.4 * 2000 / regret_proxy)))
    assert policy.constraint_weights.shape == (3,)


@pytest.mark.parametrize(
    "parameters",
    [
        {"variant": "unknown"},
        {"eta": 0},
        {"eta": np.inf},
        {"eta": np.nan},
        {"delta": 0},
        {"delta": 1},
        {"delta": np.nan},
        {"variant": "archived", "eta": 2},
        {"variant": "archived", "delta": 0.1},
    ],
)
def test_lagrange_rejects_invalid_paper_parameters(parameters):
    with pytest.raises(ValueError):
        LagrangeBwK(2, [0.05, 0.1], **parameters)


def test_lagrange_tiny_positive_targets_remain_finite():
    policy = LagrangeBwK(2, [1e-320, 0.1])
    rng = np.random.default_rng(42)
    with np.errstate(over="raise", invalid="raise", divide="raise"):
        for _ in range(30):
            arm = policy.select(rng)
            policy.update(arm, 1.0)
            assert np.all(np.isfinite(policy.weights))
            assert np.all(np.isfinite(policy.constraint_weights))


def test_revenue_paper_metrics_distinguish_noise_and_shortfall_definitions():
    env = RevenueBandit([Bernoulli(0.2), Bernoulli(0.7)], [0.05, 0.1])
    result = run_revenue(env, BanditQ(2, [0.05, 0.1]), 100, seed=42)
    p, metrics = result.metrics["allocations"], result.metrics
    expected = p * [0.2, 0.7]
    np.testing.assert_allclose(
        metrics["cumulative_expected_revenue"], expected.cumsum(axis=0)
    )
    np.testing.assert_allclose(
        metrics["expected_revenue_shortfall"],
        np.maximum(
            0, np.arange(1, 101)[:, None] * [0.05, 0.1] - expected.cumsum(axis=0)
        ),
    )
    np.testing.assert_allclose(
        metrics["cumulative_per_round_revenue_shortfall"],
        np.maximum(0, [0.05, 0.1] - expected).cumsum(axis=0),
    )
    np.testing.assert_allclose(
        metrics["cumulative_per_round_excess_regret"],
        (np.maximum(0, p - [0.25, 1 / 7]) @ [0.5, 0]).cumsum(),
    )
    assert not np.allclose(
        metrics["cumulative_revenue"], metrics["cumulative_expected_revenue"]
    )
    assert np.all(
        metrics["cumulative_per_round_revenue_shortfall"]
        >= metrics["expected_revenue_shortfall"] - 1e-12
    )
    with pytest.raises(ValueError, match="targets differ"):
        run_revenue(env, BanditQ(2, [0.1, 0.1]), 10, seed=42)
