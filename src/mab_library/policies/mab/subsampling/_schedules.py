"""Finite-memory SDA and SW-LB-SDA, including the paper's leader/diversity rules."""

import numpy as np


def cube_log_exploration(r):
    return float(np.log(max(1, r)) ** 0.333)


def logarithmic_memory(r):
    return max(10, int(np.log(max(1, r)) ** 2))
