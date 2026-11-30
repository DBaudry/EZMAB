"""Cross-family integration and independent decision-rule checks."""

import numpy as np
import pytest

from mab_library import *
from mab_library.components import (
    BernoulliKL, ExponentialKL, PoissonKL, PowerDecay, AffineReward, PowerMoment,
    GaussianPosterior, BoundedSupport,
    GaussianKL, GaussianConfidence,
)


FACTORIES = [UCB, KLUCB, BayesUCB, EmpiricalKLUCB, lambda n: CachedEmpiricalKLUCB(n, 100), MOSS,
    RobustUCB, UCBTuned, IMED, MED, EmpiricalIMED, EmpiricalMED, RandomPolicy,
    ExploreThenCommit, SGB, lambda n: ScheduledSGB(n, PowerDecay()), SAMBA,
    NPTS, NPTSStar, BDS, QDS, RDS, GeneralizedNPTS, HNPTS, ConstrainedDS,
    BootstrapThompsonSampling, lambda n: BootstrapThompsonSampling(n, prior=Gaussian(1), prior_size=2),
    PHE, ReBoot, ReBootG, ThompsonSampling, BernoulliThompsonSampling, GaussianThompsonSampling,
    lambda n: GaussianThompsonSampling(n, star=True),
    lambda n: BernoulliThompsonSampling(n, star=True),
    lambda n: FiniteThompsonSampling(n, [0, 1]), BinarizedThompsonSampling,
    RBSDA, LBSDA, BESA, SSMC, SSMCStar, WRSDA, IBSDA, LDSSDA]


@pytest.mark.parametrize("factory", FACTORIES)
@pytest.mark.parametrize("horizon", [0, 1, 2, 65])
def test_every_family_obeys_horizon_and_resets_all_state(factory, horizon):
    p = factory(3)
    bandit = StationaryBandit([Bernoulli(.2), Bernoulli(.5), Bernoulli(.8)])
    a = run(bandit, p, horizon, seed=7)
    assert p.stats.n_observations == horizon
    assert p.stats.counts.sum() == horizon
    assert len(a.actions) == horizon
    b = run(bandit, p, horizon, seed=7)
    np.testing.assert_array_equal(a.actions, b.actions)
    np.testing.assert_array_equal(a.rewards, b.rewards)
    if p.stats.history is not None:
        assert sum(len(p.stats.history.values(k)) for k in range(3)) == horizon


def test_npts_default_support_anchor_and_real_counts():
    p = NPTS(3)
    assert p.anchor.value == 1
    assert p.support == BoundedSupport(0, 1)
    assert p.stats.n_observations == 0
    for _ in range(7):
        arm = p.select(np.random.default_rng(1))
        p.update(arm, .4)
    assert p.stats.counts.sum() == 7
    assert p.stats.reward_sums.sum() == pytest.approx(2.8)
    before = p.stats.counts.copy()
    with pytest.raises(ValueError, match="reward must lie"):
        p.update(0, 1.01)
    np.testing.assert_array_equal(p.stats.counts, before)
    with pytest.raises(ValueError, match="anchor"):
        NPTS(2, anchor=.5)
    custom = NPTS(2, anchor=5, support=BoundedSupport(-3, 5))
    custom.update(0, -2)


def test_imed_index_and_med_probabilities_apply_the_count_exactly_once():
    imed, med = IMED(2), MED(2)
    for p in [imed, med]:
        for _ in range(4):
            p.update(0, 0)
        p.update(1, 1)
    assert imed.select(np.random.default_rng(2)) == 1  # [2+log4, 0]
    np.testing.assert_allclose(med.probabilities, [1/(1+np.exp(2)), 1/(1+np.exp(-2))])
    for _ in range(10000):
        med.update(0, -100)
    assert np.all(np.isfinite(med.probabilities))
    assert med.probabilities.sum() == 1


def test_sgb_update_matches_vector_gradient_and_uses_raw_reward_statistics():
    p = SGB(3, eta=.2, reward_transform=AffineReward(.5, .5))
    np.testing.assert_allclose(p.probabilities, np.full(3, 1/3))
    rng = np.random.default_rng(3)
    arm = p.select(rng)
    assert p.select(rng) == arm
    p.update(arm, -1)
    np.testing.assert_allclose(p.theta, 0)
    assert p.stats.reward_sums[arm] == -1
    arm = p.select(rng)
    gradient = -np.full(3, 1/3)
    gradient[arm] += 1
    p.update(arm, 1)
    np.testing.assert_allclose(p.theta, .2*gradient)
    p.theta[:] = [10000, 10001, 9999]
    assert np.all(np.isfinite(p.probabilities))
    assert p.probabilities.sum() == pytest.approx(1)


def test_samba_remains_in_the_probability_simplex():
    p = SAMBA(4, alpha=.9)
    rng = np.random.default_rng(4)
    for _ in range(1000):
        arm = p.select(rng)
        p.update(arm, float(rng.random() < .5))
        assert p.probabilities.sum() == pytest.approx(1)
        assert np.all(p.probabilities >= 0)


@pytest.mark.parametrize("family", [KLUCB, IMED, MED])
@pytest.mark.parametrize("divergence,law", [(BernoulliKL(), Bernoulli(.4)),
    (ExponentialKL(), Exponential(2)), (PoissonKL(), Poisson(3))])
def test_likelihood_components_can_be_swapped_without_changing_policy(family, divergence, law):
    result = run(StationaryBandit([law, law]), family(2, divergence=divergence), 40, seed=31)
    assert len(result.actions) == 40


@pytest.mark.parametrize("policy,law", [(ExponentialThompsonSampling(2), Exponential(2)),
    (PoissonThompsonSampling(2), Poisson(3)),
    (RademacherThompsonSampling(2), Rademacher(.2)),
    (ThompsonSampling(2, posterior=GaussianPosterior(prior_precision=1)), Gaussian(2))])
def test_additional_posterior_models_run_with_matching_reward_laws(policy, law):
    result = run(StationaryBandit([law, law]), policy, 50, seed=3)
    assert len(result.rewards) == 50


def test_cached_kl_ucb_matches_full_recomputation_at_a_fixed_budget():
    cached = CachedEmpiricalKLUCB(2, horizon=100)
    full = EmpiricalKLUCB(2, schedule=lambda t: np.log(100))
    bandit = StationaryBandit([Bernoulli(.3), Bernoulli(.8)])
    a, b = run(bandit, cached, 50, seed=12), run(bandit, full, 50, seed=12)
    np.testing.assert_array_equal(a.actions, b.actions)


def test_heteroscedastic_components_are_explicit_per_arm():
    for p in [UCB(2, confidence=[GaussianConfidence(1), GaussianConfidence(9)]),
              KLUCB(2, divergence=[GaussianKL(1), GaussianKL(9)])]:
        p.update(0, 0)
        p.update(1, 0)
        assert p.select(np.random.default_rng(8)) == 1
    p = MED(3, divergence=[GaussianKL(1), GaussianKL(9), GaussianKL(1)])
    for arm, reward in enumerate([0, 0, 1]):
        p.update(arm, reward)
    assert p.probabilities[0] < p.probabilities[1] < p.probabilities[2]


def test_empirical_kl_ucb_never_inserts_fake_observations_into_history():
    p = EmpiricalKLUCB(2)
    for arm, reward in [(0, .2), (0, .4), (1, .6)]:
        p.update(arm, reward)
    before = [p.stats.history.values(i) for i in range(2)]
    for _ in range(10):
        p.select(np.random.default_rng(3))
    assert before == [p.stats.history.values(i) for i in range(2)]
    np.testing.assert_array_equal(p.stats.counts, [2, 1])


def test_ts_star_keeps_the_reference_and_only_qualifying_challengers():
    class FixedPosterior:
        needs_history = False

        def validate(self, reward):
            pass

        def sample(self, stats, rng):
            return np.array([-10, 3, 0])

    p = ThompsonSampling(3, posterior=FixedPosterior(), star=True)
    for arm, reward in enumerate([2, 1, 0]):
        p.update(arm, reward)
    rng = np.random.default_rng(3)
    assert {p.select(rng) for _ in range(100)} == {0, 1}


@pytest.mark.parametrize("factory", [NPTS, NPTSStar, EmpiricalKLUCB, EmpiricalIMED, EmpiricalMED,
    lambda n: KLUCB(n, divergence=BernoulliKL()), UCBTuned])
def test_bounded_assumption_violations_leave_state_unchanged(factory):
    p = factory(2)
    for reward in [-.01, 1.01, np.inf, np.nan]:
        with pytest.raises(ValueError):
            p.update(0, reward)
        assert p.stats.n_observations == 0


def test_optional_moment_policies_execute_without_hiding_solver_errors():
    pytest.importorskip("cvxpy")
    bandit = StationaryBandit([Bernoulli(.3), Bernoulli(.8)])
    result = run(bandit, HMED(2), 8, seed=5)
    assert len(result.actions) == 8


def test_policies_do_not_use_global_numpy_random_state():
    np.random.seed(22)
    before = np.random.get_state()
    bandit = StationaryBandit([Bernoulli(.3), Bernoulli(.8)])
    for factory in FACTORIES:
        run(bandit, factory(2), 10, seed=3)
    after = np.random.get_state()
    assert before[0] == after[0]
    np.testing.assert_array_equal(before[1], after[1])
    assert before[2:] == after[2:]
