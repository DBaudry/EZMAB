"""Check statistical meaning, saved-file plotting and headless figure export."""

import builtins
import os
import tempfile

os.environ.setdefault("MPLCONFIGDIR", tempfile.gettempdir() + "/ezmab-test-mpl")
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pytest
from scipy.stats import t as student_t

from ezmab import ObjectiveRepeatedResult, RepeatedResult
from ezmab.plotting import (
    paper_style,
    plot_allocation,
    plot_final,
    plot_metric,
    plot_regret,
    plot_trajectories,
)


@pytest.fixture(autouse=True)
def close_figures():
    yield
    plt.close("all")


@pytest.fixture
def result():
    values = np.array([[1.0, 2.0, 3.0], [2.0, 4.0, 6.0], [3.0, 6.0, 9.0]])
    return RepeatedResult(
        np.array([[0, 1, 1], [1, 0, 1], [0, 0, 0]]),
        values,
        values,
        np.array([1, 2, 3], dtype=np.uint64),
        1,
    )


def test_mean_and_standard_error_band_are_across_trajectories(result):
    ax = plot_regret({"UCB": result})
    np.testing.assert_array_equal(ax.lines[0].get_xdata(), [1, 2, 3])
    np.testing.assert_array_equal(ax.lines[0].get_ydata(), [2, 4, 6])
    vertices = ax.collections[0].get_paths()[0].vertices
    spread = np.arange(1.0, 4.0) / np.sqrt(3)
    assert vertices[:, 1].min() == pytest.approx((np.array([2, 4, 6]) - spread).min())
    assert vertices[:, 1].max() == pytest.approx((np.array([2, 4, 6]) + spread).max())
    assert ax.get_legend().get_title().get_text() == "mean ± 1 SE"


def test_confidence_interval_uses_repetitions_for_degrees_of_freedom(result):
    ax = plot_regret(result, band="ci", confidence=0.95)
    halfwidth = 3 / np.sqrt(3) * student_t.ppf(0.975, 2)
    vertices = ax.collections[0].get_paths()[0].vertices
    assert vertices[:, 1].max() == pytest.approx(6 + halfwidth)
    assert "pointwise" in ax.get_legend().get_title().get_text()


def test_median_and_quantiles_do_not_claim_mean_confidence(result):
    ax = plot_metric(
        result,
        "cumulative_reward",
        statistic="median",
        band="quantile",
        quantiles=(0, 1),
    )
    np.testing.assert_array_equal(ax.lines[0].get_ydata(), [2, 6, 12])
    assert ax.collections[0].get_paths()[0].vertices[:, 1].max() == 18
    with pytest.raises(ValueError, match="median"):
        plot_regret(result, statistic="median", band="ci")


def test_single_trajectory_has_no_shaded_uncertainty(result):
    one = RepeatedResult(
        result.actions[:1],
        result.rewards[:1],
        result.pseudo_regret[:1],
        result.run_seeds[:1],
        1,
    )
    ax = plot_regret(one, band="ci")
    assert len(ax.lines) == 1 and not ax.collections


def test_vector_metrics_require_arm_selection_and_saved_results_work(result, tmp_path):
    vector = np.stack([result.rewards, result.rewards * 2], axis=-1)
    objective = ObjectiveRepeatedResult(
        result.actions,
        result.rewards,
        {"shortfall": vector},
        result.run_seeds,
        1,
        "revenue",
        {},
    )
    with pytest.raises(ValueError, match="arm axis"):
        plot_metric(objective, "shortfall")
    saved = objective.save(tmp_path / "result")
    ax = plot_metric({"Policy": saved}, "shortfall", arm=1)
    np.testing.assert_array_equal(ax.lines[0].get_ydata(), [4, 8, 12])
    with pytest.raises(ValueError, match="outside"):
        plot_metric(objective, "shortfall", arm=2)


def test_empirical_allocations_include_unpulled_arms(result):
    ax = plot_allocation(result, 3, band=None)
    expected = (result.actions == 0).cumsum(axis=1) / np.arange(1, 4)
    np.testing.assert_allclose(ax.lines[0].get_ydata(), expected.mean(axis=0))
    np.testing.assert_array_equal(ax.lines[2].get_ydata(), [0, 0, 0])
    np.testing.assert_allclose(sum(line.get_ydata() for line in ax.lines), 1)


def test_figures_export_restore_style_and_do_not_use_global_rng(result, tmp_path):
    before_style = dict(plt.rcParams)
    before_rng = np.random.get_state()
    with paper_style():
        fig, axes = plt.subplots(1, 3)
        assert plot_regret({"First": result, "Second": result}, ax=axes[0]) is axes[0]
        plot_final({"First": result, "Second": result}, ax=axes[1])
        plot_trajectories(result, max_trajectories=2, ax=axes[2])
        for extension in ("svg", "pdf", "png"):
            path = tmp_path / f"figure.{extension}"
            fig.savefig(path)
            assert path.stat().st_size > 1000
    assert dict(plt.rcParams) == before_style
    after_rng = np.random.get_state()
    for before, after in zip(before_rng, after_rng):
        np.testing.assert_equal(before, after)


def test_unknown_metrics_empty_data_and_invalid_statistics_fail_clearly(result):
    with pytest.raises(ValueError, match="not available"):
        plot_metric(result, "unavailable")
    with pytest.raises(ValueError, match="at least one"):
        plot_regret({})
    with pytest.raises(ValueError, match="band"):
        plot_regret(result, band="magic")
    with pytest.raises(ValueError, match="confidence"):
        plot_regret(result, confidence=1)
    with pytest.raises(ValueError, match="quantiles"):
        plot_regret(result, band="quantile", quantiles=(0.9, 0.1))
    empty = RepeatedResult(
        result.actions[:, :0],
        result.rewards[:, :0],
        result.pseudo_regret[:, :0],
        result.run_seeds,
        1,
    )
    with pytest.raises(ValueError, match="positive horizon"):
        plot_regret(empty)


def test_missing_matplotlib_has_actionable_error(result, monkeypatch):
    real_import = builtins.__import__

    def without_matplotlib(name, *args, **kwargs):
        if name == "matplotlib.pyplot":
            raise ImportError("not installed")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", without_matplotlib)
    with pytest.raises(ImportError, match=r"ezmab\[plot\]"):
        plot_regret(result)
