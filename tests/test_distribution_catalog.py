"""Actual sampling laws agree with their reported moments and supports."""

import numpy as np
import pytest

from mab_library import distributions as d


LAWS = [d.Beta(2, 3), d.LogNormal(.3, .4), d.Exponential(2), d.NegativeExponential(2),
        d.Poisson(3), d.Pareto(5, 2), d.Lomax(5, 2), d.Uniform(-2, 3),
        d.GeneralizedNormal(1.5, 2, .7), d.AsymmetricLaplace(2, 1, .5),
        d.TruncatedGaussian(.2, .7), d.ClippedGaussian(.2, .7),
        d.ClippedGaussian(1, 2, -np.inf, 0), d.FiniteSupport([-2, 1, 4], [.2, .5, .3]),
        d.Empirical([0, 0, 1, 3]), d.Dirac(2), d.Rademacher(.3),
        d.GaussianMixture([-2, 3], [1, 2], [.3, .7]),
        d.GaussianParetoTail(shape=6), d.GaussianExponentialTail(),
        d.clipped_gaussian_mixture([.2, .9], [.2, .4], [.3, .7]),
        d.conditioned_gaussian_mixture([-.2, .8], [.5, .2], [.3, .7])]


@pytest.mark.parametrize("law", LAWS, ids=lambda law: type(law).__name__)
def test_catalog_sampling_moments_support_and_seed_replay(law):
    rng = np.random.default_rng(78)
    x = law.sample(rng, size=40000)
    assert x.shape == (40000,)
    assert np.issubdtype(x.dtype, np.floating)
    lo, hi = law.support
    assert np.all(x >= lo) and np.all(x <= hi)
    assert x.mean() == pytest.approx(law.mean, abs=6*np.sqrt(law.variance/len(x))+.002)
    assert x.var() == pytest.approx(law.variance, rel=.10, abs=.004)
    np.testing.assert_array_equal(law.sample(np.random.default_rng(12), size=10),
                                  law.sample(np.random.default_rng(12), size=10))
    assert np.isscalar(law.sample(np.random.default_rng(8)))


def test_pareto_and_lomax_and_clipping_and_truncation_are_distinct_laws():
    assert d.Pareto(3).mean == 1.5
    assert d.Lomax(3).mean == .5
    assert d.Pareto(3).support[0] == 1
    assert d.Lomax(3).support[0] == 0
    assert d.ClippedGaussian(0, 1).mean != pytest.approx(d.TruncatedGaussian(0, 1).mean)
    assert np.isinf(d.Pareto(1).mean)
    assert np.isinf(d.Pareto(1.5).variance)


def test_mixture_variance_includes_between_component_variance():
    law = d.GaussianMixture([-3, 3], [1, 1])
    assert law.mean == 0
    assert law.variance == 10


@pytest.mark.parametrize("factory", [lambda: d.Beta(0, 1), lambda: d.Uniform(2, 1),
    lambda: d.TruncatedGaussian(scale=-1), lambda: d.LogNormal(log_std=0),
    lambda: d.FiniteSupport([], []), lambda: d.FiniteSupport([1, 2], [.2, .2]),
    lambda: d.Mixture([]), lambda: d.Rademacher(2), lambda: d.Pareto(-1)])
def test_invalid_catalog_parameters_are_rejected(factory):
    with pytest.raises(ValueError):
        factory()
