"""Matplotlib helpers for Monte Carlo results, with explicit uncertainty bands.

All helpers return an Axes, accept an existing ``ax``, and leave display/export
to the caller. Matplotlib is imported only when a plotting function is used.
"""

from collections.abc import Mapping
from contextlib import contextmanager
from pathlib import Path

import numpy as np
from scipy.stats import t as student_t

from ._validation import integer
from .simulation import ObjectiveRepeatedResult, RepeatedResult, load_result

__all__ = [
    "paper_style",
    "plot_regret",
    "plot_metric",
    "plot_trajectories",
    "plot_final",
    "plot_allocation",
]

# Okabe-Ito colors, paired with line styles so color is not the only cue.
_COLORS = ("#0072B2", "#D55E00", "#009E73", "#CC79A7", "#E69F00", "#56B4E9", "#000000")
_STYLES = ("-", "--", "-.", ":")
_Result = (RepeatedResult, ObjectiveRepeatedResult)


def _pyplot():
    try:
        import matplotlib.pyplot as plt
    except ImportError as exc:
        raise ImportError(
            "Plotting requires matplotlib: pip install 'ezmab[plot]'"
        ) from exc
    return plt


@contextmanager
def paper_style():
    """Temporarily use readable figure defaults; restore the caller's rcParams."""
    plt = _pyplot()
    with plt.rc_context(
        {
            "font.size": 11,
            "axes.titlesize": 13,
            "axes.labelsize": 11,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.facecolor": "white",
            "figure.facecolor": "white",
            "legend.frameon": False,
            "savefig.dpi": 180,
            "svg.fonttype": "none",
            "pdf.fonttype": 42,
        }
    ):
        yield


def _result(value):
    result = load_result(value) if isinstance(value, (str, Path)) else value
    if not isinstance(result, _Result):
        raise TypeError("expected a repeated result or a saved result directory")
    return result


def _items(results):
    entries = results.items() if isinstance(results, Mapping) else [("Policy", results)]
    entries = [(str(label), _result(value)) for label, value in entries]
    if not entries:
        raise ValueError("at least one result is required")
    return entries


def _values(result, metric, arm):
    if isinstance(result, ObjectiveRepeatedResult) and metric in result.metrics:
        values = result.metrics[metric]
    elif metric == "rewards":
        values = result.rewards
    elif metric == "cumulative_reward":
        values = result.rewards.cumsum(axis=1)
    elif metric == "pseudo_regret" and isinstance(result, RepeatedResult):
        values = result.pseudo_regret
    else:
        raise ValueError(f"metric {metric!r} is not available in this result")
    values = np.asarray(values, dtype=float)
    if values.ndim == 3:
        if arm is None:
            raise ValueError(f"metric {metric!r} has an arm axis; specify arm=...")
        arm = integer(arm, "arm")
        if arm >= values.shape[2]:
            raise ValueError("arm is outside the metric's arm axis")
        values = values[:, :, arm]
    elif arm is not None:
        raise ValueError(f"metric {metric!r} has no arm axis")
    if values.ndim != 2 or not all(values.shape) or not np.all(np.isfinite(values)):
        raise ValueError(
            "plotting requires finite repetition-by-pull values and a positive horizon"
        )
    return values


def _statistics(values, statistic, band, confidence, quantiles):
    if statistic not in ("mean", "median"):
        raise ValueError("statistic must be 'mean' or 'median'")
    if band not in (None, "se", "ci", "std", "quantile"):
        raise ValueError("band must be None, 'se', 'ci', 'std' or 'quantile'")
    if statistic == "median" and band not in (None, "quantile"):
        raise ValueError("median curves support band='quantile' or None")
    if not 0 < confidence < 1:
        raise ValueError("confidence must be between 0 and 1")
    if len(quantiles) != 2 or not 0 <= quantiles[0] < quantiles[1] <= 1:
        raise ValueError("quantiles must be an increasing pair in [0,1]")
    center = values.mean(axis=0) if statistic == "mean" else np.median(values, axis=0)
    if band is None or len(values) == 1:
        return center, None
    if band == "quantile":
        return center, np.quantile(values, quantiles, axis=0)
    spread = values.std(axis=0, ddof=1)
    if band in ("se", "ci"):
        spread = spread / np.sqrt(len(values))
    if band == "ci":
        spread *= student_t.ppf((1 + confidence) / 2, df=len(values) - 1)
    return center, (center - spread, center + spread)


def _draw(ax, values, label, index, statistic, band, confidence, quantiles):
    center, bounds = _statistics(values, statistic, band, confidence, quantiles)
    x = np.arange(1, values.shape[1] + 1)
    color = _COLORS[index % len(_COLORS)]
    ax.plot(
        x,
        center,
        color=color,
        linestyle=_STYLES[index % len(_STYLES)],
        linewidth=1.8,
        label=label,
    )
    if bounds is not None:
        ax.fill_between(x, *bounds, color=color, alpha=0.16, linewidth=0)


def _axes(ax):
    return (
        _pyplot().subplots(figsize=(7, 4.2), layout="constrained")[1]
        if ax is None
        else ax
    )


def _finish(ax, ylabel, title):
    ax.set_xlabel("Pulls")
    ax.set_ylabel(ylabel)
    if title:
        ax.set_title(title, loc="left", pad=12)
    ax.grid(axis="y", color="#dddddd", linewidth=0.6)
    ax.set_axisbelow(True)
    ax.margins(x=0.01)


def plot_metric(
    results,
    metric,
    *,
    arm=None,
    statistic="mean",
    band="se",
    confidence=0.95,
    quantiles=(0.1, 0.9),
    ax=None,
    title=None,
    ylabel=None,
):
    """Compare a mapping of policy names to results (or saved directories).

    ``se`` shades mean ± one sample standard error. ``ci`` uses a pointwise
    Student-t interval for the mean; it is not a simultaneous confidence band.
    ``std`` and ``quantile`` describe variation between trajectories instead.
    With one trajectory all bands are omitted. For heavy-tailed extreme rewards,
    consider ``statistic='median', band='quantile'``. Vector metrics require an
    explicit zero-based ``arm``. No transformations or clipping are implicit.
    """
    entries = [
        (label, _values(result, metric, arm)) for label, result in _items(results)
    ]
    # Validate statistical choices before creating or modifying a figure.
    for _, values in entries:
        _statistics(values, statistic, band, confidence, quantiles)
    with paper_style():
        ax = _axes(ax)
        for i, (label, values) in enumerate(entries):
            _draw(ax, values, label, i, statistic, band, confidence, quantiles)
        description = {
            None: statistic,
            "se": "mean ± 1 SE",
            "std": "mean ± 1 SD",
            "ci": f"{confidence:.0%} pointwise CI for mean",
            "quantile": f"{statistic}; {quantiles[0]:.0%}–{quantiles[1]:.0%} quantiles",
        }[band]
        ax.legend(title=description)
        _finish(ax, ylabel or metric.replace("_", " ").capitalize(), title)
    return ax


def plot_regret(results, **kwargs):
    """Plot stationary pseudo-regret; other objectives use plot_metric."""
    return plot_metric(results, "pseudo_regret", **kwargs)


def plot_trajectories(
    result,
    metric="pseudo_regret",
    *,
    arm=None,
    max_trajectories=20,
    statistic="mean",
    ax=None,
    title=None,
):
    """Show a deterministic subset of paths and the center over *all* repetitions."""
    values = _values(_result(result), metric, arm)
    count = min(integer(max_trajectories, "max_trajectories", minimum=1), len(values))
    center, _ = _statistics(values, statistic, None, 0.95, (0.1, 0.9))
    with paper_style():
        ax = _axes(ax)
        x = np.arange(1, values.shape[1] + 1)
        indices = np.linspace(0, len(values) - 1, count, dtype=int)
        ax.plot(x, values[indices].T, color=_COLORS[0], alpha=0.13, linewidth=0.7)
        ax.plot(
            x,
            center,
            color=_COLORS[0],
            linewidth=2,
            label=f"{statistic} of {len(values)} runs",
        )
        ax.legend()
        _finish(ax, metric.replace("_", " ").capitalize(), title)
    return ax


def plot_final(
    results, metric="pseudo_regret", *, arm=None, points=True, ax=None, title=None
):
    """Boxplots of final values: median, quartiles, and 1.5-IQR whiskers.

    Optional points show every repetition with deterministic horizontal jitter.
    These describe trajectory variability, not uncertainty in the mean.
    """
    entries = [
        (label, _values(result, metric, arm)[:, -1])
        for label, result in _items(results)
    ]
    with paper_style():
        ax = _axes(ax)
        boxes = ax.boxplot(
            [v for _, v in entries],
            patch_artist=True,
            widths=0.5,
            showfliers=not points,
            medianprops={"color": "#222222", "linewidth": 1.5},
        )
        rng = np.random.default_rng(0)
        for i, ((_, values), box) in enumerate(zip(entries, boxes["boxes"])):
            color = _COLORS[i % len(_COLORS)]
            box.set(facecolor=color, alpha=0.25, edgecolor=color)
            if points:
                ax.scatter(
                    i + 1 + rng.uniform(-0.17, 0.17, len(values)),
                    values,
                    color=color,
                    s=12,
                    alpha=0.45,
                    linewidths=0,
                )
        ax.set_xticks(np.arange(1, len(entries) + 1), [label for label, _ in entries])
        _finish(ax, "Final " + metric.replace("_", " "), title)
        ax.set_xlabel("Policy")
    return ax


def plot_allocation(result, n_arms, *, band="se", ax=None, title=None):
    """Mean cumulative *empirical* pull fractions for each arm, optionally ± SE.

    ``n_arms`` includes arms never pulled. This uses recorded actions, rather
    than a policy's conditional allocation probabilities.
    """
    result = _result(result)
    n_arms = integer(n_arms, "n_arms", minimum=1)
    if result.horizon == 0:
        raise ValueError("plotting requires a positive horizon")
    if np.any(result.actions < 0) or np.any(result.actions >= n_arms):
        raise ValueError("n_arms does not cover the recorded actions")
    if band not in (None, "se"):
        raise ValueError("allocation band must be 'se' or None")
    with paper_style():
        ax = _axes(ax)
        pulls = np.arange(1, result.horizon + 1)
        for arm in range(n_arms):
            fractions = (result.actions == arm).cumsum(axis=1) / pulls
            _draw(ax, fractions, f"Arm {arm}", arm, "mean", band, 0.95, (0.1, 0.9))
        ax.set_ylim(0, 1)
        ax.legend(title="mean ± 1 SE" if band else "mean")
        _finish(ax, "Cumulative pull fraction", title)
    return ax
