"""Explicit policy-side reward transformations; simulation logs stay raw."""

from dataclasses import dataclass

from .._validation import finite_float


@dataclass(frozen=True)
class AffineReward:
    scale: float = 1.0
    offset: float = 0.0

    def __post_init__(self):
        if finite_float(self.scale, "scale") <= 0:
            raise ValueError("scale must be positive")
        finite_float(self.offset, "offset")

    def __call__(self, reward):
        return self.scale*reward+self.offset
