"""Anchors are pseudo-observations, never real pull counts."""

from dataclasses import dataclass

import numpy as np

from .._validation import finite_float


@dataclass(frozen=True)
class FixedAnchor:
    value: float = 1.0

    def __post_init__(self):
        finite_float(self.value, "anchor")

    def __call__(self, observations, reference):
        return self.value


@dataclass(frozen=True)
class GapAnchor:
    """Historical BDS/RDS anchor, optionally floored above observed maxima."""

    rho: object = 1.0
    margin: float | None = None

    def __post_init__(self):
        if not callable(self.rho) and finite_float(self.rho, "rho") < 0:
            raise ValueError("rho must be nonnegative")
        if self.margin is not None and finite_float(self.margin, "margin") < 0:
            raise ValueError("margin must be nonnegative")

    def __call__(self, observations, reference):
        x = np.asarray(observations)
        rho = finite_float(self.rho(len(x)) if callable(self.rho) else self.rho, "rho")
        if rho < 0:
            raise ValueError("rho must be nonnegative")
        anchor = reference + rho * np.maximum(reference - x, 0).mean()
        return float(max(anchor, x.max() + self.margin) if self.margin is not None else anchor)


@dataclass(frozen=True)
class GeneralizedAnchor:
    kind: str = "pos_gap"
    coefficient: float = 1.0

    def __post_init__(self):
        if self.kind not in ("fixed", "gap", "pos_gap", "ratio_gap", "ratio_gap_ssize", "constant"):
            raise ValueError("unknown anchor rule")
        if finite_float(self.coefficient, "coefficient") < 0:
            raise ValueError("coefficient must be nonnegative")

    def __call__(self, observations, reference):
        x = np.asarray(observations)
        if self.kind == "constant":
            return self.coefficient
        if self.kind == "fixed":
            gap = 1.0
        elif self.kind == "gap":
            gap = max(0, reference - x.mean())
        else:
            below, above = x[x <= reference], x[x > reference]
            gap = reference - below.mean() if len(below) else 0.0
            if self.kind.startswith("ratio"):
                gap /= min(above.mean() - reference, 1.0) if len(above) else 1.0
            if self.kind == "ratio_gap_ssize":
                gap *= max(1, np.log(2 + len(x)) ** 0.4)
        return float(reference + self.coefficient * gap)
