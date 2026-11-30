"""Statistical identities and numerical boundaries, independent of action rules."""

import numpy as np
import pytest

from mab_library.components import (
    GaussianKL, BernoulliKL, ExponentialKL, PoissonKL, GaussianConfidence,
    KLConfidence, BoundedKinf, MomentKinf, PowerMoment, BoundedSupport,
    RawEmpirical, FiniteEmpirical, QuantileEmpirical, GapAnchor, GeneralizedAnchor,
    GaussianPosterior, BetaBernoulliPosterior, GammaExponentialPosterior,
)
from mab_library.state import RunningStatistics
from mab_library.components.empirical import dirichlet_mean


def test_divergences_match_closed_forms_and_endpoint_limits():
    assert GaussianKL(2)(1, 3) == 1
    assert BernoulliKL()(0, .5) == pytest.approx(np.log(2))
    assert BernoulliKL()(1, .5) == pytest.approx(np.log(2))
    assert BernoulliKL()(1, 1) == 0
    assert np.isinf(BernoulliKL()(0, 1))
    assert ExponentialKL()(2, 4) == pytest.approx(np.log(2)-.5)
    assert PoissonKL()(0, 2) == 2
    assert PoissonKL()(3, 2) == pytest.approx(3*np.log(1.5)-1)


@pytest.mark.parametrize("mean", [0, .1, .7, 1])
@pytest.mark.parametrize("budget", [0, .01, 1, 5])
def test_bernoulli_kl_confidence_inverts_divergence(mean, budget):
    bound = KLConfidence(BernoulliKL())(mean, 7, budget)
    assert mean <= bound <= 1
    if mean < 1 and budget:
        assert BernoulliKL()(mean, bound) == pytest.approx(budget/7, abs=1e-10)


def test_gaussian_ucb_and_kl_ucb_have_the_same_confidence_radius():
    for variance in [.1, 1, 4]:
        assert GaussianConfidence(variance)(2, 5, 3) == pytest.approx(KLConfidence(GaussianKL(variance))(2, 5, 3))


@pytest.mark.parametrize("x", [np.zeros(10), np.ones(10), np.array([0]*7+[1]*3)])
def test_bounded_kinf_reduces_to_bernoulli_kl_for_binary_observations(x):
    oracle = BoundedKinf()
    for target in [.4, .9, 1]:
        expected = 0 if target <= x.mean() else BernoulliKL()(x.mean(), target)
        assert oracle(x, target) == pytest.approx(expected)


def test_bounded_kinf_handles_interior_mass_and_custom_support_without_mutation():
    x = np.array([.1, .2, .4, .7])
    previous = x.copy()
    values = [BoundedKinf()(x, target) for target in [.4, .6, .8, .99]]
    assert all(a < b for a, b in zip(values, values[1:]))
    np.testing.assert_array_equal(x, previous)
    assert BoundedKinf(BoundedSupport(-2, 2))(4*x-2, .4) == pytest.approx(BoundedKinf()(x, .6))


@pytest.mark.parametrize("representation", [RawEmpirical(), FiniteEmpirical(), QuantileEmpirical(), QuantileEmpirical(0, 1), QuantileEmpirical(.5, .5)])
def test_empirical_representations_preserve_count_and_mean(representation):
    x = np.array([0, 1, 1, 2, 10, -7])
    values, weights = representation(x)
    assert np.all(weights > 0)
    assert weights.sum() == len(x)
    assert weights @ values / weights.sum() == pytest.approx(x.mean())


@pytest.mark.parametrize("value", [-7.5, 0.0, 1.0])
@pytest.mark.parametrize("size", [1, 2, 5, 20])
def test_constant_dirichlet_law_is_exact_and_preserves_rng_consumption(value, size):
    rng, reference = np.random.default_rng(42), np.random.default_rng(42)
    concentration = np.ones(size)
    for _ in range(30):
        assert dirichlet_mean(np.full(size, value), concentration, rng) == value
        reference.dirichlet(concentration)
    assert rng.bit_generator.state == reference.bit_generator.state


def test_nonconstant_dirichlet_mean_has_the_expected_distribution():
    rng = np.random.default_rng(9)
    values, concentration = np.array([0.0, .2, 1.0]), np.array([2.0, 3.0, 1.0])
    draws = np.array([dirichlet_mean(values, concentration, rng) for _ in range(5000)])
    expected_mean = concentration @ values / concentration.sum()
    expected_variance = (concentration @ (values-expected_mean)**2
                         / concentration.sum() / (concentration.sum()+1))
    assert np.all((0 <= draws) & (draws <= 1))
    assert draws.mean() == pytest.approx(expected_mean, abs=5*np.sqrt(expected_variance/len(draws)))
    assert draws.var() == pytest.approx(expected_variance, rel=.1)


def test_anchor_rules_are_on_the_observation_scale():
    x = np.array([0., 1., 3.])
    assert GapAnchor(2)(x, 2) == pytest.approx(4)
    assert GapAnchor(2, 5)(x, 2) == 8
    assert GeneralizedAnchor("fixed", 2)(x, 2) == 4
    assert GeneralizedAnchor("pos_gap", 2)(x, 2) == 5
    assert np.isfinite(GeneralizedAnchor("ratio_gap")(x, 2))


def test_flat_and_proper_gaussian_posteriors_are_distinct_explicit_models():
    stats = RunningStatistics(1)
    flat = GaussianPosterior()
    assert np.isnan(flat.parameters(stats)[0][0])
    assert np.isinf(flat.parameters(stats)[1][0])
    proper = GaussianPosterior(2, prior_mean=3, prior_precision=.5)
    np.testing.assert_allclose(proper.parameters(stats), [[3], [2]])
    stats.update(0, 1)
    np.testing.assert_allclose(proper.parameters(stats), [[2], [1]])
    np.testing.assert_allclose(flat.parameters(stats), [[1], [1]])


def test_conjugate_posterior_sample_means_match_their_distributions():
    stats = RunningStatistics(1)
    for x in [1, 0, 1]:
        stats.update(0, x)
    rng = np.random.default_rng(9)
    p = BetaBernoulliPosterior(2, 3)
    draws = np.array([p.sample(stats, rng)[0] for _ in range(5000)])
    assert draws.mean() == pytest.approx(4/8, abs=.01)
    stats = RunningStatistics(1)
    for x in [1, 2, 3, 4]:
        stats.update(0, x)
    p = GammaExponentialPosterior()
    draws = np.array([p.sample(stats, rng)[0] for _ in range(10000)])
    assert draws.mean() == pytest.approx(10/3, abs=.15)


def test_moment_kinf_has_globally_feasible_dual_and_correct_one_point_value():
    pytest.importorskip("cvxpy")
    # With P=delta_0, the mean-one, second-moment-two optimum Q puts half
    # its mass at zero and half at two: Kinf=log(2).
    oracle = MomentKinf(PowerMoment(bound=2))
    assert oracle(np.array([0.]), 1) == pytest.approx(np.log(2), abs=2e-6)
    assert oracle(np.array([0., 0.]), 0) == 0
    assert oracle(np.array([0.]), np.sqrt(2)) == np.inf
    assert oracle(np.array([2.]), 3) == 0  # explicit out-of-model exploration


@pytest.mark.parametrize("power", [1.5, 3])
def test_general_power_moment_dual_is_finite_and_increases_with_target(power):
    pytest.importorskip("cvxpy")
    d = MomentKinf(PowerMoment(power=power, bound=3))
    values = [d(np.array([-.1, .1]), target) for target in [.2, .5]]
    assert 0 < values[0] < values[1] < np.inf


def test_missing_optional_solver_has_an_actionable_error(monkeypatch):
    import builtins
    original = builtins.__import__

    def without_cvxpy(name, *args, **kwargs):
        if name == "cvxpy":
            raise ImportError("blocked optional dependency")
        return original(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", without_cvxpy)
    with pytest.raises(ImportError, match="optimization"):
        MomentKinf()(np.array([0.]), .5)
