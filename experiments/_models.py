"""Explicit paper problem and policy recipes; no dynamic imports or eval."""

from functools import lru_cache
from pathlib import Path
import numpy as np
from scipy.optimize import brentq
from scipy.special import ndtr

import ezmab
from ezmab.configuration import build_distribution, build_policy, build_component
from ezmab.components import (
    BetaBernoulliPosterior,
    GaussianPosterior,
    GaussianConfidence,
    BernoulliKL,
    MinimumRevenueAllocation,
    RevenueEstimator,
)


def distribution(spec):
    # JSON has no infinities; accept this one documented endpoint explicitly.
    from copy import deepcopy

    spec = deepcopy(spec)
    if (
        spec.get("distribution") == "TruncatedGaussian"
        and spec.get("parameters", {}).get("lower") == "-inf"
    ):
        spec["parameters"]["lower"] = -np.inf
    return build_distribution(spec)


class CachedDiscrete:
    """Lossless integer-count empirical law with a precomputed sampling CDF."""

    def __init__(self, values, counts):
        self.values = np.asarray(values, dtype=float)
        self.probabilities = np.asarray(counts, dtype=float) / np.sum(counts)
        self.cumulative = self.probabilities.cumsum()
        self.cumulative /= self.cumulative[-1]
        self.mean = float(self.values @ self.probabilities)
        self.variance = float((self.values - self.mean) ** 2 @ self.probabilities)
        self.support = (float(self.values[0]), float(self.values[-1]))

    def sample(self, rng, size=None):
        return self.values[
            np.searchsorted(self.cumulative, rng.random(size), side="right")
        ]

    def cdf(self, x):
        index = np.searchsorted(self.values, x, side="right")
        return 0.0 if index == 0 else float(self.cumulative[index - 1])


@lru_cache(maxsize=1)
def dssat_data():
    with np.load(
        Path(__file__).with_name("data") / "dssat.npz", allow_pickle=False
    ) as data:
        return [(data[f"values_{i}"], data[f"counts_{i}"]) for i in range(7)]


def clipped_mixture_cvar(law, alpha):
    """Analytic integrated Gaussian-mixture CDF; preserves clipping atoms."""
    from scipy.stats import norm

    components, w = law.components, law.weights
    mu = np.array([c.loc for c in components])
    sigma = np.array([c.scale for c in components])
    lower, upper = components[0].lower, components[0].upper
    cdf = lambda x: float(w @ ndtr((x - mu) / sigma))
    if alpha <= cdf(lower):
        return float(lower)
    q = upper if alpha >= cdf(upper) else brentq(lambda x: cdf(x) - alpha, lower, upper)
    z, zl = (q - mu) / sigma, (lower - mu) / sigma
    integral = w @ (
        (q - mu) * ndtr(z)
        + sigma * norm.pdf(z)
        - (lower - mu) * ndtr(zl)
        - sigma * norm.pdf(zl)
    )
    return float(q - integral / alpha)


def make_environment(spec, horizon, rng):
    kind = spec.get("kind", "stationary")
    if kind == "piecewise":
        # Preserve relative phase lengths under a deliberately reduced horizon.
        phases = {
            int(p["start"] * horizon): [distribution(a) for a in p["arms"]]
            for p in spec["segments"]
        }
        return ezmab.PiecewiseStationaryBandit(sorted(phases.items()))
    if "dataset" in spec:
        if spec["dataset"] != "dssat":
            raise FileNotFoundError(
                f"Exact paper dataset {spec['dataset']!r} is not bundled"
            )
        data = dssat_data()
        upper = max(values[-1] for values, _ in data)
        # The supplied fast-paper code uses per-arm minima and a common maximum.
        arms = [
            CachedDiscrete(
                (x - x[0]) / (upper - x[0]) if spec.get("normalize") else x, n
            )
            for x, n in data
        ]
    elif kind == "bayesian_bernoulli":
        arms = [ezmab.Bernoulli(m) for m in rng.uniform(0, 1, spec["n_arms"])]
    elif kind == "bayesian_gaussian":
        arms = [ezmab.Gaussian(m, 1) for m in rng.normal(size=spec["n_arms"])]
    elif kind == "random_multinomial":
        values = np.asarray(spec["values"])
        arms = [
            ezmab.FiniteSupport(values, p)
            for p in rng.dirichlet(np.ones(len(values)), size=spec["n_arms"])
        ]
    elif kind == "random_clipped_mixture":
        arms = []
        for _ in range(spec["n_arms"]):
            mu = rng.uniform(0.25, 1, 10)
            sigma = rng.uniform(np.finfo(float).eps, 0.1, 10)
            p = rng.dirichlet(np.ones(10))
            arms.append(
                ezmab.Mixture(
                    [ezmab.ClippedGaussian(m, s) for m, s in zip(mu, sigma)], p
                )
            )
    else:
        arms = [distribution(a) for a in spec["arms"]]
    objective = spec.get("objective", "mean")
    if objective == "cvar":
        from ezmab.evaluation.risk import distribution_cvar, lower_cvar

        values = []
        for arm in arms:
            if isinstance(arm, CachedDiscrete):
                value = lower_cvar(arm.values, spec["alpha"], arm.probabilities)
            elif isinstance(arm, ezmab.Mixture) and all(
                isinstance(c, ezmab.ClippedGaussian) for c in arm.components
            ):
                value = clipped_mixture_cvar(arm, spec["alpha"])
            else:
                value = distribution_cvar(arm, spec["alpha"])
            values.append(value)
        return ezmab.CVaRBandit(arms, spec["alpha"], reference_values=values)
    if objective == "extreme":
        return ezmab.ExtremeBandit(arms)
    if objective == "revenue":
        return ezmab.RevenueBandit(arms, spec["minimum_revenues"])
    return ezmab.StationaryBandit(arms)


def arm_count(problem):
    if "n_arms" in problem:
        return problem["n_arms"]
    if "dataset" in problem:
        return 7 if problem["dataset"] == "dssat" else problem.get("n_arms", 4)
    if "segments" in problem:
        return len(problem["segments"][0]["arms"])
    return len(problem["arms"])


def make_policy(recipe, problem, horizon):
    from copy import deepcopy

    recipe = deepcopy(recipe)
    name = recipe["policy"]
    params = recipe.setdefault("parameters", {})
    n = arm_count(problem)
    tuning = recipe.get("tuning")
    if tuning == "horizon":
        params["horizon"] = horizon
    if tuning == "qomax_etc":
        params.update(
            batches=max(1, int(np.log(horizon) ** 2)),
            batch_size=max(1, int(np.log(horizon))),
        )
    if tuning == "qomax_sda":
        return ezmab.QoMaxSDA(
            n,
            **params,
            batch_count=lambda m: max(1, m ** (2 / 3)),
            forced_exploration=lambda r: max(1.0, np.log(max(2, r)) ** 1.5),
        )
    if tuning == "limited_memory":
        schedule = build_component(params.pop("memory"))
        return ezmab.LimitedMemorySDA(
            n, **params, memory=lambda r: int(np.ceil(schedule(r)))
        )
    if tuning == "extreme_hunter":
        params.update(
            horizon=horizon,
            b=1,
            D=0.001,
            E=0.001,
            delta=0.1,
            tail_fraction=horizon ** (-1 / 3),
        )
    if tuning == "gradient_horizon":
        if recipe.get("schedule_convention", "figure") == "paper":
            params["eta"] = float(np.sqrt(n * np.log(max(2, horizon)) / horizon))
        else:
            # Figure 3 / notebook omit K for two arms; Figure 4 includes it.
            factor = 1 if n == 2 else n
            params["eta"] = float(
                min(0.5, np.sqrt(factor * np.log(np.e + horizon) / (1 + horizon)))
            )
    if tuning == "gradient_anytime":
        clip = recipe.get("clip", 0.5)
        if recipe.get("schedule_convention", "figure") == "paper":
            schedule = lambda t: min(clip, np.sqrt(n * np.log(max(2, t)) / t))
        else:
            factor = 1 if n == 2 else n
            schedule = lambda t: min(clip, np.sqrt(factor * np.log(np.e + t) / (1 + t)))
        return ezmab.ScheduledSGB(n, eta=schedule)
    if tuning == "exponential_h_npts":
        return ezmab.HNPTS(n, h=lambda x: np.exp(np.asarray(x) ** 2 / 8), **params)
    if tuning == "nonstationary":
        changes = len(problem["segments"]) - 1
        scale = recipe.get("scale", 1.0)
        window = max(
            2, int(2 * scale * np.sqrt(horizon * np.log(max(2, horizon)) / changes))
        )
        discount = 1 - np.sqrt(changes / horizon) / (4 * scale)
        if name.startswith("SlidingWindow"):
            params["window"] = window
        elif name.startswith("Discounted"):
            params["discount"] = discount
        elif name == "EXP3S":
            params.update(
                alpha=1 / horizon,
                gamma=min(
                    1.0,
                    np.sqrt(
                        n
                        * (np.e + (changes + 1) * np.log(n * horizon))
                        / ((np.e - 1) * horizon)
                    ),
                ),
            )
        elif name == "CUSUMUCB":
            params.update(
                warmup=50,
                threshold=np.log(horizon / changes),
                drift=0.05,
                exploration=min(
                    1.0, np.sqrt(changes / horizon * np.log(horizon / changes))
                ),
            )
        elif name == "MonitoredUCB":
            params.update(
                window=800,
                threshold=np.sqrt(400 * np.log(2 * n * horizon**2)),
                exploration=min(1.0, np.sqrt(changes * np.log(horizon) * n / horizon)),
            )
    if tuning == "revenue":
        limits = problem["minimum_revenues"]
        allocation = recipe.get("allocation")
        if allocation:
            return ezmab.FairRevenuePolicy(
                n,
                limits,
                fair_allocation=MinimumRevenueAllocation(
                    RevenueEstimator(allocation),
                    normalize=recipe.get("normalize", False),
                ),
                estimator=RevenueEstimator("kl_ucb"),
            )
        params.update(minimum_revenues=limits)
        if name in ("RevenueETC", "LagrangeBwK", "BanditQ"):
            params["horizon"] = horizon
    clean = {"policy": name, "parameters": params}
    return build_policy(clean, n)
