"""Max-reward exploration with exact accounting of every scalar sample."""

import numpy as np
from mab_library._validation import integer


def block_max_quantile(observations, batch_size, quantile=0.5):
    x = np.asarray(observations, dtype=float)
    batch_size = integer(batch_size, "batch_size", minimum=1)
    if not 0 <= quantile <= 1:
        raise ValueError("quantile must lie in [0,1]")
    n = len(x) // batch_size
    if not n:
        raise ValueError("at least one complete block is required")
    return float(
        np.quantile(x[: n * batch_size].reshape(n, batch_size).max(axis=1), quantile)
    )
