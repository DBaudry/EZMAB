"""Analytic regret examples and input validation."""

import numpy as np
import pytest

from mab_library import cumulative_pseudo_regret


def test_pseudo_regret_accumulates_expected_gaps():
    result = cumulative_pseudo_regret([0, 1, 2, 0], [-1, 0, 2])
    np.testing.assert_allclose(result, [3, 5, 5, 8])


def test_tied_best_arms_have_zero_regret():
    np.testing.assert_array_equal(cumulative_pseudo_regret([0, 1, 0], [2, 2]), 0)


def test_empty_action_sequence_has_empty_regret():
    assert cumulative_pseudo_regret([], [0, 1]).shape == (0,)


@pytest.mark.parametrize(
    "actions,means,error",
    [
        ([0], [], ValueError),
        ([0], [np.nan], ValueError),
        ([0], [[1]], ValueError),
        ([[0]], [1], ValueError),
        ([0.5], [1], TypeError),
        ([True], [1], TypeError),
        ([-1], [1], IndexError),
        ([1], [1], IndexError),
    ],
)
def test_invalid_regret_inputs_are_rejected(actions, means, error):
    with pytest.raises(error):
        cumulative_pseudo_regret(actions, means)
