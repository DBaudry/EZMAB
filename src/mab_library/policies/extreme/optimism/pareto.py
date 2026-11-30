"""Max-reward exploration with exact accounting of every scalar sample."""

import numpy as np
from scipy.special import gammaln
from mab_library._validation import finite_float, integer
from mab_library.policies.base import Policy, _random_argmax


def pareto_ucb_scores(
    histories, horizon, b=100, D=1e-4, E=1e-4, delta=0.1, tail_fraction=None
):
    """Historical second-order Pareto index; logs prevent overflow.

    Samples below 1 are clipped for tail estimation, as in the source.
    The source's zero-tail-size bug is corrected with at least one order statistic.
    """
    r = horizon ** (-1 / (2 * b + 1)) if tail_fraction is None else tail_fraction
    scores = []
    for history in histories:
        x = np.maximum(np.sort(history), 1)
        n = len(x)
        if not n:
            scores.append(np.inf)
            continue
        s = max(1, min(n, int(r * n)))
        h = float(np.log(x[-s:] / x[-s]).mean())
        c = n ** (1 / (2 * b + 1)) * np.mean(x >= n ** (h / (2 * b + 1)))
        b1 = D * np.sqrt(np.log(1 / delta)) * n ** (-b / (2 * b + 1))
        b2 = E * np.sqrt(np.log(n / delta)) * np.log(n) * n ** (-b / (2 * b + 1))
        scores.append(
            np.inf
            if h + b1 >= 1
            else (h + b1) * np.log((c + b2) * horizon) + gammaln(1 - h - b1)
        )
    return np.asarray(scores)


class ExtremeHunter(Policy):
    def __init__(
        self,
        n_arms,
        *,
        horizon=2000,
        b=100,
        D=1e-4,
        E=1e-4,
        delta=0.1,
        exploration_pulls=None,
        tail_fraction=None,
        steps=1,
        commit=False,
    ):
        super().__init__(n_arms, store_history=True)
        self.horizon = integer(horizon, "horizon", minimum=1)
        self.b = finite_float(b, "b")
        self.D = finite_float(D, "D")
        self.E = finite_float(E, "E")
        if self.b <= 0 or self.D < 0 or self.E < 0:
            raise ValueError("b must be positive and D,E nonnegative")
        self.delta = finite_float(delta, "delta")
        if not 0 < self.delta < 1:
            raise ValueError("delta must lie in (0,1)")
        if tail_fraction is not None and not 0 < tail_fraction <= 1:
            raise ValueError("tail_fraction must lie in (0,1]")
        self.tail_fraction = tail_fraction
        self.exploration_pulls = (
            integer(exploration_pulls, "exploration_pulls", minimum=1)
            if exploration_pulls is not None
            else max(1, int(np.ceil(np.log(max(2, horizon)) ** ((2 * b + 1) / b))))
        )
        self.steps = integer(steps, "steps", minimum=1)
        self.commit = bool(commit)
        self._selected = None
        self._remaining = 0

    def select(self, rng):
        if self.stats.n_observations < self.n_arms * self.exploration_pulls:
            return self.stats.n_observations % self.n_arms
        if self._remaining == 0:
            histories = [self.stats.history.values(a) for a in range(self.n_arms)]
            self._selected = _random_argmax(
                pareto_ucb_scores(
                    histories,
                    self.horizon,
                    self.b,
                    self.D,
                    self.E,
                    self.delta,
                    self.tail_fraction,
                ),
                rng,
            )
            self._remaining = self.horizon if self.commit else self.steps
        return self._selected

    def update(self, arm, reward):
        if self._remaining and arm != self._selected:
            raise ValueError("update must match the pending arm")
        super().update(arm, reward)
        if self._remaining:
            self._remaining -= 1

    def reset(self):
        super().reset()
        self._selected = None
        self._remaining = 0


class ExtremeETC(ExtremeHunter):
    def __init__(self, n_arms, **kwargs):
        super().__init__(n_arms, commit=True, **kwargs)
