"""Suffix maxima stored as undominated (time, value) records."""

from bisect import bisect_left
import numpy as np
from .._validation import finite_float, integer


class SuffixMaxima:
    """Append-only sequence supporting max(last n) without storing all rewards.

    A new reward removes older values no larger than itself. The surviving
    indices increase and their values decrease, so a suffix query is a binary
    search. Strictly decreasing data are the worst case for retained storage.
    """

    def __init__(self):
        self.indices, self.values = [], []
        self.count = 0

    def append(self, value):
        value = finite_float(value, "reward")
        while self.values and self.values[-1] <= value:
            self.values.pop()
            self.indices.pop()
        self.indices.append(self.count)
        self.values.append(value)
        self.count += 1

    def __len__(self):
        return self.count

    @property
    def retained_count(self):
        return len(self.values)

    def maximum(self, last=None):
        if not self.count:
            return -np.inf
        last = self.count if last is None else integer(last, "last", minimum=1)
        if last > self.count:
            raise ValueError("suffix exceeds the observed batch length")
        index = bisect_left(self.indices, self.count - last)
        return self.values[index]
