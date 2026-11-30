"""Every new public policy: budgets, seeded reset, and meaningful model invariants."""

import inspect
import numpy as np
import pytest
from scipy.integrate import trapezoid
from scipy.stats import norm

import mab_library as mab
import mab_library.policies as policies
from mab_library.components import (
    GaussianPosterior,
    BetaBernoulliPosterior,
    BoundedSupport,
    RevenueEstimator,
)
from mab_library.components.information import (
    information_ratio_allocation,
    grid_optimal_moments,
)
from mab_library.components.revenue import maxlog, MinimumRevenueAllocation
from mab_library.components.linear import LinearGaussianPosterior
from mab_library.policies.extreme.maxima import block_max_quantile
from mab_library.policies.nonstationary.memory import ForgettingStatistics
from mab_library.state import RunningStatistics

NEW_NAMES = (
    policies._risk_exports
    + policies._extreme_exports
    + policies._nonstationary_exports
    + policies._bayesian_exports
    + policies._linear_exports
    + policies._revenue_exports
    + [
        "BinarizedIMED",
        "UpperBonusRBSDA",
        "IndexPolicy",
        "BinarizedPolicy",
    ]
)


def factory(name, n):
    cls = getattr(mab, name)
    if name == "CVaRThompsonSampling":
        return cls(n, [0, 1])
    if name == "FiniteModelIDS":
        q = np.tile([[[0.8, 0.2]], [[0.2, 0.8]]], (1, n, 1))
        q[1, 0] = [0.9, 0.1]
        return cls(n, q, [0, 1])
    if name in policies._linear_exports:
        features = np.column_stack((np.ones(n), np.linspace(-1, 1, n)))
        return cls(n, features, **({"samples": 50} if name == "LinearVIDS" else {}))
    if name in policies._revenue_exports:
        return cls(
            n,
            np.full(n, 0.1 / n),
            **(
                {"horizon": 60}
                if name in ("RevenueETC", "LagrangeBwK", "BanditQ")
                else {}
            ),
        )
    if name in ("InformationDirectedSampling", "BernoulliIDS", "GaussianVIDS"):
        return cls(n, samples=60)
    if name == "IndexPolicy":
        return cls(n, lambda s: s.means)
    if name == "BinarizedPolicy":
        return cls(n, mab.IMED(n))
    if name == "ForgettingIndexPolicy":
        return cls(n, lambda s: s.means, window=8)
    return cls(n)


@pytest.mark.parametrize("name", NEW_NAMES)
@pytest.mark.parametrize("n,horizon", [(1, 35), (3, 0), (3, 1), (3, 2), (3, 75)])
def test_extension_policy_budget_reset_and_finite_rewards(name, n, horizon):
    policy = factory(name, n)
    env = mab.StationaryBandit(
        [mab.Bernoulli(0.2 + 0.6 * i / max(1, n - 1)) for i in range(n)]
    )
    first = mab.run(env, policy, horizon, seed=17)
    assert policy.stats.n_observations == horizon
    assert policy.stats.counts.sum() == horizon
    assert len(first.actions) == horizon
    assert np.all(np.isfinite(first.rewards))
    second = mab.run(env, policy, horizon, seed=17)
    np.testing.assert_array_equal(first.actions, second.actions)
    np.testing.assert_array_equal(first.rewards, second.rewards)


def test_all_public_policy_classes_have_an_execution_case():
    # Existing classes have their own integration tests; guard new exports here.
    old = {
        "Policy",
        "UCB",
        "KLUCB",
        "EmpiricalKLUCB",
        "CachedEmpiricalKLUCB",
        "MOSS",
        "RobustUCB",
        "UCBTuned",
        "BayesUCB",
        "IMED",
        "MED",
        "EmpiricalIMED",
        "EmpiricalMED",
        "HMED",
        "RandomPolicy",
        "ExploreThenCommit",
        "SGB",
        "ScheduledSGB",
        "SAMBA",
        "NPTS",
        "NPTSStar",
        "DirichletDueling",
        "BDS",
        "QDS",
        "RDS",
        "GeneralizedNPTS",
        "HNPTS",
        "ConstrainedDS",
        "BootstrapThompsonSampling",
        "PHE",
        "ReBoot",
        "ReBootG",
        "ThompsonSampling",
        "BernoulliThompsonSampling",
        "GaussianThompsonSampling",
        "ExponentialThompsonSampling",
        "PoissonThompsonSampling",
        "FiniteThompsonSampling",
        "BinarizedThompsonSampling",
        "RademacherThompsonSampling",
        "RBSDA",
        "LBSDA",
        "BESA",
        "SSMC",
        "SSMCStar",
        "WRSDA",
        "IBSDA",
        "LDSSDA",
    }
    public = {
        name
        for name in policies.__all__
        if inspect.isclass(getattr(policies, name))
        and issubclass(getattr(policies, name), mab.Policy)
    }
    assert public == old | set(NEW_NAMES)


@pytest.mark.parametrize(
    "alpha,expected", [(0.1, 0), (0.3, 1 / 3), (0.5, 0.6), (1.0, 0.8)]
)
def test_cvar_uses_partial_atoms(alpha, expected):
    assert mab.lower_cvar([1, 0], alpha, [0.8, 0.2]) == pytest.approx(expected)


def test_cvar_is_order_invariant_and_mean_at_one():
    rng = np.random.default_rng(42)
    x, w = rng.normal(size=31), rng.dirichlet(np.ones(31))
    permutation = rng.permutation(31)
    for alpha in [0.001, 0.1, 0.77, 1.0]:
        assert mab.lower_cvar(x, alpha, w) == pytest.approx(
            mab.lower_cvar(x[permutation], alpha, w[permutation])
        )
    assert mab.lower_cvar(x, 1, w) == pytest.approx(x @ w)
    assert mab.distribution_cvar(mab.Gaussian(2, 3), 0.5) == pytest.approx(
        2 - 3 * np.sqrt(2 / np.pi)
    )
    assert mab.distribution_cvar(mab.Uniform(-2, 4), 0.25) == pytest.approx(-1.25)
    assert mab.distribution_cvar(mab.NegativeExponential(2), 0.2) == pytest.approx(
        2 * (np.log(0.2) - 1)
    )
    assert mab.distribution_cvar(mab.Dirac(4), 0.3) == 4


@pytest.mark.parametrize("bad", [0, -1, 1.01, np.inf, np.nan])
def test_invalid_cvar_levels(bad):
    with pytest.raises(ValueError):
        mab.lower_cvar([0, 1], bad)


def test_cvar_npts_defaults_and_no_artificial_logged_rewards():
    p = mab.CVaRNPTS(2)
    assert p.anchor == 1 and p.support == BoundedSupport(0, 1)
    env = mab.CVaRBandit([mab.Bernoulli(0.3), mab.Bernoulli(0.8)])
    result = mab.run_cvar(env, p, 80, seed=3)
    assert p.stats.counts.sum() == 80
    expected = np.cumsum(env.cvars.max() - env.cvars[result.actions])
    np.testing.assert_allclose(result.metrics["cvar_pseudo_regret"], expected)
    with pytest.raises(ValueError, match="levels"):
        mab.run_cvar(env, mab.CVaRNPTS(2, 0.5), 10)


def test_maxima_are_not_clipped_to_zero_and_batches_use_real_pulls():
    env = mab.ExtremeBandit([mab.Dirac(-3), mab.Dirac(-2)])
    result = mab.run_extreme(env, mab.UniformExploration(2), 3, seed=3)
    np.testing.assert_array_equal(result.running_maximum, [-3, -2, -2])
    assert block_max_quantile([1, 9, 3, 4, 2, 6], 2) == 6
    p = mab.QoMaxSDA(3)
    for horizon in range(1, 30):
        result = mab.run_extreme(
            mab.ExtremeBandit([mab.Dirac(1)] * 3), p, horizon, seed=2
        )
        assert p.stats.counts.sum() == horizon
        assert sum(len(batch) for batches in p.batches for batch in batches) == horizon
        assert len(result.actions) == horizon


def test_window_expires_by_global_pull_and_discount_updates_all_arms():
    window = ForgettingStatistics(2, window=2)
    for a, r in [(0, 5), (1, 2), (1, 3)]:
        window.update(a, r)
    np.testing.assert_array_equal(window.counts, [0, 2])
    np.testing.assert_array_equal(window.reward_sums, [0, 5])
    discount = ForgettingStatistics(2, discount=0.5)
    discount.update(0, 4)
    discount.update(1, 2)
    np.testing.assert_array_equal(discount.counts, [0.5, 1])
    np.testing.assert_array_equal(discount.reward_sums, [2, 2])


def test_nonstationary_changes_use_global_time_and_dynamic_reference():
    env = mab.PiecewiseStationaryBandit(
        [(0, [mab.Dirac(1), mab.Dirac(0)]), (2, [mab.Dirac(0), mab.Dirac(1)])]
    )
    p = mab.UniformExploration(2)
    result = mab.run_nonstationary(env, p, 4, seed=0)
    np.testing.assert_array_equal(result.rewards, [1, 0, 0, 1])
    np.testing.assert_array_equal(result.metrics["dynamic_pseudo_regret"], [0, 1, 2, 2])
    np.testing.assert_array_equal(
        mab.run_nonstationary(env, p, 4, seed=0).rewards, result.rewards
    )


def test_change_detectors_detect_changes_and_keep_audit_counts():
    p = mab.CUSUMUCB(1, warmup=3, threshold=0.5, drift=0.01)
    for r in [0, 0, 0, 1]:
        p.update(0, r)
    assert p.detections == [(4, 0)] and p.stats.counts[0] == 4 and p.counts[0] == 0
    p = mab.MonitoredUCB(1, window=4, threshold=1)
    for r in [0, 0, 1, 1]:
        p.update(0, r)
    assert p.detections == [(4, 0)] and p.stats.counts[0] == 4 and p.counts[0] == 0


def test_limited_memory_and_sliding_sda_retain_only_budgeted_rewards():
    env = mab.StationaryBandit([mab.Bernoulli(0.3), mab.Bernoulli(0.7)])
    p = mab.LimitedMemorySDA(2, memory=lambda r: 4)
    mab.run(env, p, 300, seed=6)
    assert p.stats.history is None and all(len(b) <= 4 for b in p.buffers)
    p = mab.SlidingWindowSDA(2, window=7)
    mab.run(env, p, 300, seed=6)
    assert p.stats.n_observations == 300 and len(p.learning.observations) == 7
    assert p.learning.counts.sum() == 7


def test_ids_mixture_matches_dense_grid_and_handles_no_information():
    rng = np.random.default_rng(1)
    for _ in range(30):
        delta, gain = rng.uniform(0.01, 2, 3), rng.uniform(0.01, 2, 3)
        p = information_ratio_allocation(delta, gain)
        score = (p @ delta) ** 2 / (p @ gain)
        for i in range(3):
            for j in range(i):
                q = np.linspace(0, 1, 2001)
                candidate = (q * delta[i] + (1 - q) * delta[j]) ** 2 / (
                    q * gain[i] + (1 - q) * gain[j]
                )
                assert score <= candidate.min() + 1e-10
        assert np.count_nonzero(p) <= 2 and p.sum() == pytest.approx(1)
    np.testing.assert_array_equal(
        information_ratio_allocation([1, 0.1], [0, 0]), [0, 1]
    )
    assert information_ratio_allocation([0, 1], [0, 1])[0] == 1


def test_grid_posterior_optimal_moments_known_uniform_and_gaussian():
    stats = RunningStatistics(2)
    p, conditional, mean = grid_optimal_moments(BetaBernoulliPosterior(), stats, 10001)
    np.testing.assert_allclose(p, [0.5, 0.5], atol=1e-6)
    np.testing.assert_allclose(conditional, [[2 / 3, 1 / 3], [1 / 3, 2 / 3]], atol=2e-4)
    p, conditional, mean = grid_optimal_moments(
        GaussianPosterior(prior_precision=1), stats, 2001
    )
    np.testing.assert_allclose(p, [0.5, 0.5], atol=1e-6)
    np.testing.assert_allclose(
        conditional,
        [
            [1 / np.sqrt(np.pi), -1 / np.sqrt(np.pi)],
            [-1 / np.sqrt(np.pi), 1 / np.sqrt(np.pi)],
        ],
        atol=1e-5,
    )


def test_finite_ids_exact_mutual_information_and_bayes_update():
    q = [[[1, 0], [0, 1]], [[0, 1], [1, 0]]]
    p = mab.FiniteModelIDS(2, q, [0, 1])
    delta, gain = p.information()
    np.testing.assert_allclose(delta, [0.5, 0.5])
    np.testing.assert_allclose(gain, [np.log(2), np.log(2)])
    p.update(0, 1)
    np.testing.assert_array_equal(p.posterior, [0, 1])
    delta, gain = p.information()
    np.testing.assert_array_equal(delta, [0, 1])
    np.testing.assert_allclose(gain, 0)
    assert p.select(np.random.default_rng(0)) == 0
    with pytest.raises(ValueError, match="zero posterior"):
        p.update(0, 0)
    assert p.stats.counts.sum() == 1


def test_linear_posterior_shares_information_and_matches_closed_form():
    posterior = LinearGaussianPosterior(2)
    posterior.update([1, 2], 3)
    expected_cov = np.linalg.inv(np.eye(2) + np.outer([1, 2], [1, 2]))
    np.testing.assert_allclose(posterior.covariance, expected_cov)
    np.testing.assert_allclose(posterior.mean, expected_cov @ [3, 6])
    policy = mab.LinearThompsonSampling(2, [[1, 0], [2, 0]])
    policy.update(0, 2)
    mean, std = policy.predictions()
    np.testing.assert_allclose(mean, [1, 2])
    np.testing.assert_array_equal(policy.stats.counts, [1, 0])


def test_maxlog_kkt_and_revenue_reference_metrics():
    for scores in [[0, 0, 0], [1e6, -1e6, 0], [1], [-7, 3, 4]]:
        p = maxlog(scores)
        assert p.sum() == pytest.approx(1) and np.all(p > 0)
        multipliers = 1 / p + scores
        np.testing.assert_allclose(multipliers - multipliers[0], 0, atol=1e-8)
    env = mab.RevenueBandit([mab.Dirac(0.5), mab.Dirac(1)], [0.1, 0.2])
    np.testing.assert_allclose(env.oracle_allocation, [0.2, 0.8])
    p = mab.FairRevenuePolicy(2, [0.1, 0.2])
    result = mab.run_revenue(env, p, 20, seed=4)
    allocations = result.metrics["allocations"]
    np.testing.assert_allclose(allocations.sum(axis=1), 1)
    expected_revenue = np.cumsum(
        np.eye(2)[result.actions] * result.rewards[:, None], axis=0
    )
    np.testing.assert_allclose(result.metrics["cumulative_revenue"], expected_revenue)
    np.testing.assert_allclose(
        result.metrics["revenue_shortfall"],
        np.maximum(0, np.arange(1, 21)[:, None] * [0.1, 0.2] - expected_revenue),
    )


def test_revenue_zero_constraints_and_full_budget_do_not_divide_by_zero():
    env = mab.StationaryBandit([mab.Bernoulli(0.3), mab.Bernoulli(0.8)])
    for name in policies._revenue_exports:
        for limits in [[0, 0], [0, 1]]:
            p = getattr(mab, name)(2, limits)
            result = mab.run(env, p, 40, seed=42)
            assert len(result.actions) == 40
            assert np.all(np.isfinite(p.last_allocation))


def test_new_algorithms_do_not_touch_numpy_global_random_state():
    np.random.seed(42)
    before = np.random.get_state()
    for name in NEW_NAMES:
        mab.run(
            mab.StationaryBandit([mab.Bernoulli(0.4)] * 2), factory(name, 2), 12, seed=6
        )
    after = np.random.get_state()
    assert before[0] == after[0] and before[2:] == after[2:]
    np.testing.assert_array_equal(before[1], after[1])


def test_suffix_maxima_match_every_window_without_storing_dominated_rewards():
    from mab_library.state.maxima import SuffixMaxima

    tracker = SuffixMaxima()
    values = np.random.default_rng(42).normal(size=100)
    for i, value in enumerate(values):
        tracker.append(value)
        for last in range(1, i + 2):
            assert tracker.maximum(last) == np.max(values[i - last + 1 : i + 1])
    assert tracker.retained_count < len(tracker)
    assert len(tracker) == 100


@pytest.mark.parametrize("name", ["BernoulliIDS", "GaussianVIDS"])
def test_quadrature_variants_execute_and_reset(name):
    policy = getattr(mab, name)(2, method="grid", grid_size=501)
    env = mab.StationaryBandit([mab.Bernoulli(0.3), mab.Bernoulli(0.7)])
    first = mab.run(env, policy, 30, seed=7)
    second = mab.run(env, policy, 30, seed=7)
    np.testing.assert_array_equal(first.actions, second.actions)
    assert policy.last_allocation.sum() == pytest.approx(1)


@pytest.mark.parametrize("name", policies._risk_exports)
@pytest.mark.parametrize("alpha", [1.0, 0.001])
def test_risk_policies_at_extreme_risk_levels(name, alpha):
    parameters = {"values": [0, 1]} if name == "CVaRThompsonSampling" else {}
    policy = (
        getattr(mab, name)(2, alpha, **parameters)
        if not parameters
        else getattr(mab, name)(2, alpha=alpha, **parameters)
    )
    env = mab.CVaRBandit([mab.Bernoulli(0.3), mab.Bernoulli(0.7)], alpha)
    result = mab.run_cvar(env, policy, 40, seed=2)
    assert np.all(np.isfinite(result.metrics["cvar_pseudo_regret"]))


def test_objective_repetitions_save_replay_and_zero_horizon(tmp_path):
    env = mab.CVaRBandit([mab.Bernoulli(0.3), mab.Bernoulli(0.95)])
    result = mab.run_objective_repeated(
        mab.run_cvar, env, lambda: mab.CVaRNPTS(2), 25, 3, seed=9
    )
    prefix = mab.run_objective_repeated(
        mab.run_cvar, env, lambda: mab.CVaRNPTS(2), 25, 2, seed=9
    )
    np.testing.assert_array_equal(result.actions[:2], prefix.actions)
    replay = mab.run_cvar(env, mab.CVaRNPTS(2), 25, seed=int(result.run_seeds[1]))
    np.testing.assert_array_equal(result.actions[1], replay.actions)
    metric = "cvar_pseudo_regret"
    np.testing.assert_allclose(result.mean(metric), result.metrics[metric].mean(axis=0))
    np.testing.assert_allclose(
        result.standard_error(metric),
        result.metrics[metric].std(axis=0, ddof=1) / np.sqrt(3),
    )
    directory = result.save(tmp_path / "result", metadata={"policy": "CVaRNPTS"})
    with np.load(directory / "trajectories.npz", allow_pickle=False) as stored:
        np.testing.assert_array_equal(stored["actions"], result.actions)
    with pytest.raises(FileExistsError):
        result.save(directory)
    for runner, environment, policy in [
        (mab.run_extreme, mab.ExtremeBandit([mab.Dirac(0)]), mab.QoMaxSDA(1)),
        (
            mab.run_revenue,
            mab.RevenueBandit([mab.Dirac(1)], [0.1]),
            mab.BanditQ(1, [0.1]),
        ),
        (
            mab.run_nonstationary,
            mab.PiecewiseStationaryBandit([(0, [mab.Dirac(1)])]),
            mab.SlidingWindowSDA(1),
        ),
    ]:
        empty = runner(environment, policy, 0, seed=3)
        assert len(empty.actions) == 0
        assert all(len(value) == 0 for value in empty.metrics.values())


def test_exp3_restart_boundaries_account_for_every_pull():
    policy = mab.RestartedEXP3(2, period=3)
    rng = np.random.default_rng(3)
    for i in range(12):
        arm = policy.select(rng)
        assert policy.select(rng) == arm
        policy.update(arm, 1)
        if (i + 1) % 3 == 0:
            np.testing.assert_array_equal(policy.log_weights, 0)
    assert policy.stats.n_observations == 12


def test_affine_divergence_and_source_phe_zero_offset():
    from mab_library.components import AffineDivergence, BernoulliKL

    divergence = AffineDivergence()
    assert divergence(-0.4, 0.8) == pytest.approx(BernoulliKL()(0.3, 0.9))
    policy = mab.MED(2, divergence=divergence)
    mab.run(
        mab.StationaryBandit([mab.Rademacher(0.2), mab.Rademacher(0.7)]),
        policy,
        30,
        seed=3,
    )
    policy = mab.PHE(2, a=0, artificial_offset=0)
    for arm, reward in [(0, 0), (1, 1)]:
        policy.update(arm, reward)
    assert policy.select(np.random.default_rng(0)) == 1


def test_cached_med_zero_tolerance_matches_full_and_repeated_select_is_stable():
    env = mab.StationaryBandit([mab.Bernoulli(0.3), mab.Bernoulli(0.8)])
    full = mab.run(env, mab.EmpiricalMED(2), 60, seed=1)
    cached = mab.run(env, mab.EmpiricalMED(2, cache_tolerance=0), 60, seed=1)
    np.testing.assert_array_equal(full.actions, cached.actions)
    policy = mab.EmpiricalMED(2, cache_tolerance=0.01)
    first = mab.run(env, policy, 60, seed=1)
    np.testing.assert_array_equal(
        first.actions, mab.run(env, policy, 60, seed=1).actions
    )


def test_proper_ts_can_start_from_prior_and_improper_ts_requires_initialization():
    p = mab.GaussianThompsonSampling(2, prior_precision=1, initial_pulls=0)
    env = mab.StationaryBandit([mab.Gaussian(0), mab.Gaussian(1)])
    assert len(mab.run(env, p, 30, seed=5).actions) == 30
    p = mab.BayesUCB(2, posterior=BetaBernoulliPosterior(), initial_pulls=0)
    mab.run(mab.StationaryBandit([mab.Bernoulli(0.2)] * 2), p, 20, seed=3)
    with pytest.raises(ValueError, match="improper"):
        mab.GaussianThompsonSampling(2, initial_pulls=0)


@pytest.mark.parametrize(
    "name",
    [
        name
        for name in policies.__all__
        if inspect.isclass(getattr(policies, name))
        and issubclass(getattr(policies, name), mab.Policy)
        and not inspect.isabstract(getattr(policies, name))
    ],
)
def test_every_public_concrete_policy_executes_with_a_compatible_model(name):
    from mab_library.components import PowerDecay

    cls = getattr(policies, name)
    law = mab.Bernoulli(0.5)
    if name in NEW_NAMES:
        policy = factory(name, 2)
    elif name == "ScheduledSGB":
        policy = cls(2, PowerDecay())
    elif name == "CachedEmpiricalKLUCB":
        policy = cls(2, 30)
    elif name == "FiniteThompsonSampling":
        policy = cls(2, [0, 1])
    elif name == "ExponentialThompsonSampling":
        policy, law = cls(2), mab.Exponential(1)
    elif name == "PoissonThompsonSampling":
        policy, law = cls(2), mab.Poisson(1)
    elif name == "RademacherThompsonSampling":
        policy, law = cls(2), mab.Rademacher(0.5)
    else:
        policy = cls(2)
    if name == "HMED":
        pytest.importorskip("cvxpy")
    result = mab.run(mab.StationaryBandit([law, law]), policy, 6, seed=5)
    assert len(result.actions) == 6, name


def test_finite_model_information_remains_finite_for_subnormal_prior_mass():
    q = [[[1, 0], [0, 1]], [[0, 1], [1, 0]]]
    policy = mab.FiniteModelIDS(2, q, [0, 1], prior=[1e-320, 1])
    delta, gain = policy.information()
    assert np.all(np.isfinite(gain)) and np.all(gain >= 0)
    assert policy.select(np.random.default_rng(42)) == 0


def test_all_new_recipes_build_with_per_arm_and_nested_model_inputs():
    from mab_library.configuration import build_policy

    policy = build_policy(
        {
            "policy": "FairRevenuePolicy",
            "parameters": {
                "minimum_revenues": [0.1, 0.2],
                "fair_allocation": {
                    "component": "MinimumRevenueAllocation",
                    "parameters": {
                        "estimator": {
                            "component": "RevenueEstimator",
                            "parameters": {"kind": "lcb"},
                        }
                    },
                },
            },
        },
        2,
    )
    result = mab.run(
        mab.StationaryBandit([mab.Bernoulli(0.4), mab.Bernoulli(0.8)]),
        policy,
        15,
        seed=5,
    )
    assert len(result.actions) == 15


@pytest.mark.parametrize(
    "cls",
    [mab.SlidingWindowThompsonSampling, mab.SlidingWindowUCB, mab.SlidingWindowKLUCB],
)
def test_windows_shorter_than_arm_count_initialize_every_arm_and_do_not_starve(cls):
    p = cls(4, window=1)
    result = mab.run(mab.StationaryBandit([mab.Bernoulli(0.5)] * 4), p, 200, seed=5)
    np.testing.assert_array_equal(result.actions[:4], [0, 1, 2, 3])
    assert np.all(np.bincount(result.actions[4:], minlength=4) > 10)


@pytest.mark.parametrize(
    "policy",
    [
        mab.GPUCB(2, tuned=0.9),
        mab.GaussianKnowledgeGradient(2, horizon=100, optimized=True),
        mab.BernoulliKnowledgeGradient(2, horizon=100, optimized=True),
        mab.LinearGPUCB(2, [[1, 0], [0, 1]], tuned=0.9),
        mab.BernoulliIDS(2, variance=True, samples=60),
        mab.BernoulliIDS(2, variance=True, randomized=True, samples=60),
        mab.LinearVIDS(2, [[1, 0], [0, 1]], randomized=True, samples=60),
        mab.SlidingWindowSDA(2, window=11, diversity=False),
        mab.SlidingWindowSDA(2, window=11, diversity=False, random_blocks=True),
        mab.CVaRRBSDA(2, upper_bonus=False, include_last_block=True),
        mab.SSMC(2, bernoulli_shortcut=True),
        mab.PHE(2, artificial_offset=0),
    ],
    ids=lambda policy: type(policy).__name__,
)
def test_historical_named_variants_execute_and_reset(policy):
    env = mab.StationaryBandit([mab.Bernoulli(0.3), mab.Bernoulli(0.8)])
    first = mab.run(env, policy, 100, seed=19)
    second = mab.run(env, policy, 100, seed=19)
    np.testing.assert_array_equal(first.actions, second.actions)
    assert policy.stats.n_observations == 100


@pytest.mark.parametrize("cls", [mab.BinarizedIMED, mab.BinarizedThompsonSampling])
def test_stochastic_binarization_retains_raw_nonbinary_rewards(cls):
    policy = cls(2)
    result = mab.run(
        mab.StationaryBandit([mab.Dirac(0.2), mab.Dirac(0.8)]), policy, 100, seed=7
    )
    np.testing.assert_allclose(policy.stats.reward_sums.sum(), result.rewards.sum())
    assert np.all(
        policy._inner.stats.reward_sums == np.floor(policy._inner.stats.reward_sums)
    )
    assert policy._inner.stats.counts.sum() == 100


def test_cvar_tiny_tail_mass_and_large_weights_do_not_cancel_or_overflow():
    assert mab.lower_cvar([-4, 3], 1e-200) == -4
    assert mab.lower_cvar([0.1, 3], 1e-320) == 0.1
    assert mab.lower_cvar([1, 3], 0.25, [1e308, 1e308]) == 1
    assert mab.lower_cvar([0.1, 3], 1e-320, [1e-300, 1]) == 0.1
