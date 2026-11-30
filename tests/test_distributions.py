"""Distribution conventions and sampling behavior."""

import numpy as np
import pytest

from mab_library import Bernoulli, Gaussian


@pytest.mark.parametrize("p", [0.0, 1.0])
def test_bernoulli_endpoints_are_deterministic(p):
    arm = Bernoulli(p)
    np.testing.assert_array_equal(arm.sample(np.random.default_rng(0), 100), p)
    assert arm.mean == p
    assert arm.variance == 0
    assert isinstance(arm.sample(np.random.default_rng(0)), float)


@pytest.mark.parametrize("p", [-0.1, 1.1, np.nan, np.inf])
def test_bernoulli_rejects_invalid_probabilities(p):
    with pytest.raises(ValueError):
        Bernoulli(p)


@pytest.mark.parametrize("mean,std", [(np.nan, 1), (np.inf, 1), (0, 0), (0, -1), (0, np.inf)])
def test_gaussian_rejects_invalid_parameters(mean, std):
    with pytest.raises(ValueError):
        Gaussian(mean, std)


def test_gaussian_uses_standard_deviation_as_its_scale():
    arm = Gaussian(mean=-2.0, std=3.0)
    assert arm.mean == -2
    assert arm.variance == 9
    assert arm.support == (-np.inf, np.inf)


@pytest.mark.parametrize("arm", [Bernoulli(0.3), Gaussian(-2, 3)])
def test_samples_match_declared_moments_and_repeat_with_a_seed(arm):
    n = 50_000
    samples = arm.sample(np.random.default_rng(1729), n)
    repeated = arm.sample(np.random.default_rng(1729), n)
    np.testing.assert_array_equal(samples, repeated)
    assert samples.mean() == pytest.approx(arm.mean, abs=6 * np.sqrt(arm.variance / n))
    assert samples.var() == pytest.approx(arm.variance, rel=0.04)
    assert arm.sample(np.random.default_rng(0), 0).shape == (0,)
