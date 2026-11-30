"""Regret for stationary mean-reward bandits."""

import numpy as np
from numpy.typing import ArrayLike, NDArray


def cumulative_pseudo_regret(
    actions: ArrayLike, arm_means: ArrayLike
) -> NDArray[np.float64]:
    """Return cumulative sums of ``max(arm_means) - arm_means[action]``.

    This uses expected arm rewards, so reward noise cannot make the trajectory
    negative. It is distinct from a realized reward shortfall.
    """
    means = np.asarray(arm_means, dtype=float)
    actions = np.asarray(actions)
    if means.ndim != 1 or not means.size or not np.all(np.isfinite(means)):
        raise ValueError("arm_means must be a nonempty finite one-dimensional array")
    if actions.ndim != 1:
        raise ValueError("actions must be one-dimensional")
    if not actions.size:
        return np.empty(0, dtype=float)
    if not np.issubdtype(actions.dtype, np.integer):
        raise TypeError("actions must contain integer arm indices")
    if np.any(actions < 0) or np.any(actions >= means.size):
        raise IndexError("actions contain an invalid arm index")
    gaps = means.max() - means
    return np.cumsum(gaps[actions])
