"""Tests for credit_risk.evaluate on toy data with answers known by hand.

The figure tests run on the non-interactive Agg backend and check that a PNG file is written,
not what it looks like.
"""

import json
from collections.abc import Callable
from pathlib import Path
from typing import Any, Literal

import matplotlib
import numpy as np
import numpy.typing as npt
import pandas as pd
import pytest
from scipy.stats import ks_2samp

from credit_risk.evaluate import (
    _cumulative_shares,
    _resample_rows,
    bootstrap_interval,
    brier,
    cutoff_table,
    cutoff_table_markdown,
    gini,
    ks_statistic,
    metric_summary,
    paired_bootstrap,
    plot_ks,
    plot_ks_panels,
    plot_reliability_curve,
    plot_reliability_curves,
    pr_auc,
    roc_auc,
    update_metrics_json,
)

# Non-interactive backend for the whole module, so no window can open, also on a desktop.
# The plot helpers never use pyplot; this guards against a future change that would.
matplotlib.use("Agg")

Metric = Callable[[npt.ArrayLike, npt.ArrayLike], float]  # the metrics' own parameter types

Y = [0, 0, 1, 1]
PERFECT = [0.1, 0.2, 0.8, 0.9]  # every default scores above every non-default
REVERSED = [0.9, 0.8, 0.2, 0.1]  # every default scores below every non-default
CONSTANT = [0.5, 0.5, 0.5, 0.5]  # no ranking information at all

# Mixed example, worked out by hand:
# AUC: 3 of the 4 (default, non-default) pairs are ordered correctly -> 0.75, so Gini = 0.5.
# KS: at threshold 0.9, TPR = 0.5 and FPR = 0, the largest gap -> 0.5.
# AP: precision 1/1 at the first default and 2/3 at the second -> (1 + 2/3) / 2 = 5/6.
MIXED_Y = [1, 0, 1, 0]
MIXED_SCORES = [0.9, 0.8, 0.7, 0.1]


@pytest.mark.parametrize(
    ("metric", "scores", "expected"),
    [
        pytest.param(roc_auc, PERFECT, 1.0, id="auc-perfect"),
        pytest.param(gini, PERFECT, 1.0, id="gini-perfect"),
        pytest.param(ks_statistic, PERFECT, 1.0, id="ks-perfect"),
        pytest.param(pr_auc, PERFECT, 1.0, id="pr_auc-perfect"),
        pytest.param(roc_auc, REVERSED, 0.0, id="auc-reversed"),
        pytest.param(gini, REVERSED, -1.0, id="gini-reversed"),
        pytest.param(ks_statistic, REVERSED, 1.0, id="ks-reversed-absolute"),
        pytest.param(roc_auc, CONSTANT, 0.5, id="auc-constant"),
        pytest.param(gini, CONSTANT, 0.0, id="gini-constant"),
        pytest.param(ks_statistic, CONSTANT, 0.0, id="ks-constant"),
        pytest.param(pr_auc, CONSTANT, 0.5, id="pr_auc-constant-equals-default-share"),
    ],
)
def test_ranking_metrics_on_reference_scores(
    metric: Metric, scores: list[float], expected: float
) -> None:
    assert metric(Y, scores) == pytest.approx(expected)


@pytest.mark.parametrize(
    ("metric", "expected"),
    [
        pytest.param(roc_auc, 0.75, id="auc"),
        pytest.param(gini, 0.5, id="gini"),
        pytest.param(ks_statistic, 0.5, id="ks"),
        pytest.param(pr_auc, 5 / 6, id="pr_auc"),
    ],
)
def test_ranking_metrics_on_the_mixed_example(metric: Metric, expected: float) -> None:
    assert metric(MIXED_Y, MIXED_SCORES) == pytest.approx(expected)


def test_ks_matches_scipy_two_sample_ks() -> None:
    rng = np.random.default_rng(42)
    y = rng.integers(0, 2, size=200)
    scores = rng.normal(loc=0.8 * y, scale=1.0)
    expected = ks_2samp(scores[y == 1], scores[y == 0]).statistic
    assert ks_statistic(y, scores) == pytest.approx(expected)


@pytest.mark.parametrize(
    ("y_true", "proba", "expected"),
    [
        # (0.1^2 + 0.2^2 + 0.4^2 + 0.5^2) / 4 = (0.01 + 0.04 + 0.16 + 0.25) / 4
        pytest.param([1, 0, 1, 0], [0.9, 0.2, 0.6, 0.5], 0.115, id="hand-computed"),
        pytest.param([1, 0, 1, 0], [1.0, 0.0, 1.0, 0.0], 0.0, id="perfect"),
        # Brier needs no second class: (0.1^2 + 0.3^2) / 2
        pytest.param([0, 0], [0.1, 0.3], 0.05, id="one-class"),
    ],
)
def test_brier(y_true: list[int], proba: list[float], expected: float) -> None:
    assert brier(y_true, proba) == pytest.approx(expected)


@pytest.mark.parametrize("metric", [roc_auc, gini, ks_statistic, pr_auc])
def test_ranking_metrics_need_both_classes(metric: Metric) -> None:
    with pytest.raises(ValueError, match="both classes"):
        metric([1, 1, 1], [0.2, 0.5, 0.9])


@pytest.mark.parametrize(
    ("y_true", "scores", "message"),
    [
        pytest.param([0, 2], [0.1, 0.9], "only 0 and 1", id="label-2"),
        pytest.param([0, 1, 1], [0.1, 0.9], "same non-zero length", id="length-mismatch"),
        pytest.param([], [], "same non-zero length", id="empty"),
        pytest.param([0, 1], [0.1, float("nan")], "finite", id="nan-score"),
    ],
)
def test_invalid_inputs_raise(y_true: list[int], scores: list[float], message: str) -> None:
    with pytest.raises(ValueError, match=message):
        roc_auc(y_true, scores)


def test_brier_rejects_probabilities_outside_0_1() -> None:
    with pytest.raises(ValueError, match=r"\[0, 1\]"):
        brier([0, 1], [0.2, 1.2])


def test_metrics_return_python_floats() -> None:
    for metric in (roc_auc, gini, ks_statistic, pr_auc, brier):
        assert type(metric(MIXED_Y, MIXED_SCORES)) is float


# Cutoff table. Hand-computed example: 10 applicants, 4 of them defaulters (PD 0.07, 0.16,
# 0.22 and 0.40). Approval needs PD < cutoff, so the applicant at exactly 0.10 is rejected at
# the 0.10 cutoff.
CUTOFF_Y = [0, 0, 1, 0, 0, 1, 0, 1, 0, 1]
CUTOFF_PD = [0.02, 0.04, 0.07, 0.10, 0.12, 0.16, 0.18, 0.22, 0.27, 0.40]


def test_cutoff_table_on_the_hand_computed_example() -> None:
    # cutoff  approved PDs        approved  defaults among them  defaulters rejected
    # 0.05    0.02 0.04           2 of 10   0 of 2               4 of 4
    # 0.10    + 0.07 (not 0.10)   3 of 10   1 of 3               3 of 4
    # 0.15    + 0.10 0.12         5 of 10   1 of 5               3 of 4
    # 0.20    + 0.16 0.18         7 of 10   2 of 7               2 of 4
    # 0.25    + 0.22              8 of 10   3 of 8               1 of 4
    # 0.30    + 0.27              9 of 10   3 of 9               1 of 4
    expected = pd.DataFrame(
        {
            "cutoff": [0.05, 0.10, 0.15, 0.20, 0.25, 0.30],
            "approval_rate": [0.2, 0.3, 0.5, 0.7, 0.8, 0.9],
            "bad_rate_among_approved": [0.0, 1 / 3, 0.2, 2 / 7, 0.375, 1 / 3],
            "share_of_defaulters_caught": [1.0, 0.75, 0.75, 0.5, 0.25, 0.25],
        }
    )
    pd.testing.assert_frame_equal(cutoff_table(CUTOFF_Y, CUTOFF_PD), expected)


def test_cutoff_table_when_nobody_or_everybody_is_approved() -> None:
    # Nobody has PD < 0.01, so the bad rate among the approved is undefined: NaN, not 0.
    # Everybody has PD < 0.5: the bad rate is the overall 4 of 10, and no defaulter is caught.
    expected = pd.DataFrame(
        {
            "cutoff": [0.01, 0.5],
            "approval_rate": [0.0, 1.0],
            "bad_rate_among_approved": [np.nan, 0.4],
            "share_of_defaulters_caught": [1.0, 0.0],
        }
    )
    actual = cutoff_table(CUTOFF_Y, CUTOFF_PD, cutoffs=[0.01, 0.5])
    pd.testing.assert_frame_equal(actual, expected)


@pytest.mark.parametrize(
    ("cutoffs", "message"),
    [
        pytest.param([], "non-empty 1-D", id="empty"),
        pytest.param(0.1, "non-empty 1-D", id="scalar"),
        pytest.param([[0.1, 0.2]], "non-empty 1-D", id="2-D"),
        pytest.param([0.1, 1.5], r"in \[0, 1\]", id="above-1"),
        pytest.param([-0.05], r"in \[0, 1\]", id="negative"),
        pytest.param([0.1, float("nan")], r"in \[0, 1\]", id="nan"),
    ],
)
def test_cutoff_table_rejects_invalid_cutoffs(cutoffs: npt.ArrayLike, message: str) -> None:
    with pytest.raises(ValueError, match=message):
        cutoff_table(CUTOFF_Y, CUTOFF_PD, cutoffs=cutoffs)


@pytest.mark.parametrize(
    ("y_true", "pd_score", "message"),
    [
        pytest.param([0, 1], [0.2, 1.2], r"\[0, 1\]", id="pd-above-1"),
        pytest.param([0, 0], [0.2, 0.3], "both classes", id="one-class"),
    ],
)
def test_cutoff_table_rejects_invalid_inputs(
    y_true: list[int], pd_score: list[float], message: str
) -> None:
    with pytest.raises(ValueError, match=message):
        cutoff_table(y_true, pd_score)


# The data behind the KS plot.


def test_cumulative_shares_on_the_mixed_example() -> None:
    # Non-defaulters score 0.1 and 0.8, defaulters 0.7 and 0.9. Share of each group scoring at
    # or below each distinct score:
    #   score           0.1  0.7  0.8  0.9
    #   non-defaulters  1/2  1/2   1    1
    #   defaulters       0   1/2  1/2   1
    # The largest gap is 0.5, the KS of the mixed example.
    labels, scores = np.array(MIXED_Y), np.array(MIXED_SCORES)
    grid, share_goods, share_bads = _cumulative_shares(labels, scores)
    np.testing.assert_allclose(grid, [0.1, 0.7, 0.8, 0.9])
    np.testing.assert_allclose(share_goods, [0.5, 0.5, 1.0, 1.0])
    np.testing.assert_allclose(share_bads, [0.0, 0.5, 0.5, 1.0])


def test_largest_cumulative_gap_equals_ks_statistic_with_ties() -> None:
    # Rounded scores give many ties, where counting "at or below" (not "below") matters.
    rng = np.random.default_rng(42)
    y = rng.integers(0, 2, size=500)
    scores = np.round(rng.normal(loc=0.8 * y, scale=1.0), 1)
    _, share_goods, share_bads = _cumulative_shares(y, scores)
    assert np.max(np.abs(share_goods - share_bads)) == pytest.approx(ks_statistic(y, scores))


# Figures: the tests check that a PNG file is written, never its pixels.

PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"
ToyData = tuple[npt.NDArray[np.int_], npt.NDArray[np.float64]]
Plot = Callable[[npt.ArrayLike, npt.ArrayLike, Path], Path]
PLOTS = [pytest.param(plot_reliability_curve, id="reliability"), pytest.param(plot_ks, id="ks")]


@pytest.fixture
def toy_pd() -> ToyData:
    """300 made-up applicants, each defaulting with their own PD: a calibrated toy model."""
    rng = np.random.default_rng(42)
    pd_score = rng.uniform(0.01, 0.4, size=300)
    return rng.binomial(1, pd_score), pd_score


def assert_png_written(path: Path) -> None:
    assert path.is_file()
    assert path.read_bytes()[:8] == PNG_SIGNATURE


@pytest.mark.parametrize("strategy", ["quantile", "uniform"])
def test_reliability_curve_writes_a_png(
    tmp_path: Path, toy_pd: ToyData, strategy: Literal["quantile", "uniform"]
) -> None:
    y, pd_score = toy_pd
    path = tmp_path / "reliability.png"
    assert plot_reliability_curve(y, pd_score, path, n_bins=5, strategy=strategy) == path
    assert_png_written(path)


def test_ks_plot_writes_a_png_and_takes_a_string_path(tmp_path: Path, toy_pd: ToyData) -> None:
    y, pd_score = toy_pd
    path = tmp_path / "ks.png"
    returned = plot_ks(y, pd_score, str(path))
    assert isinstance(returned, Path)
    assert returned == path
    assert_png_written(path)


@pytest.mark.parametrize("plot", PLOTS)
def test_plots_create_missing_folders(tmp_path: Path, toy_pd: ToyData, plot: Plot) -> None:
    y, pd_score = toy_pd
    path = tmp_path / "reports" / "figures" / "figure.png"
    plot(y, pd_score, path)
    assert_png_written(path)


@pytest.mark.parametrize("plot", PLOTS)
@pytest.mark.parametrize("filename", ["figure.pdf", "figure"])
def test_plots_reject_a_path_that_is_not_png(
    tmp_path: Path, toy_pd: ToyData, plot: Plot, filename: str
) -> None:
    y, pd_score = toy_pd
    with pytest.raises(ValueError, match=r"\.png"):
        plot(y, pd_score, tmp_path / filename)
    assert list(tmp_path.iterdir()) == []


@pytest.mark.parametrize(
    ("options", "message"),
    [
        pytest.param({"strategy": "deciles"}, "strategy", id="unknown-strategy"),
        pytest.param({"n_bins": 0}, "n_bins", id="zero-bins"),
    ],
)
def test_reliability_curve_rejects_bad_binning(
    tmp_path: Path, toy_pd: ToyData, options: dict[str, Any], message: str
) -> None:
    y, pd_score = toy_pd
    # sklearn validates these and raises InvalidParameterError, a subclass of ValueError.
    with pytest.raises(ValueError, match=message):
        plot_reliability_curve(y, pd_score, tmp_path / "reliability.png", **options)
    assert list(tmp_path.iterdir()) == []


def test_reliability_curve_rejects_probabilities_outside_0_1(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match=r"\[0, 1\]"):
        plot_reliability_curve([0, 1], [0.2, 1.2], tmp_path / "reliability.png")


def test_ks_plot_needs_both_classes(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="both classes"):
        plot_ks([1, 1, 1], [0.2, 0.5, 0.9], tmp_path / "ks.png")


def test_plots_leave_no_pyplot_figure_open(tmp_path: Path, toy_pd: ToyData) -> None:
    import matplotlib.pyplot as plt  # imported here, after the module has switched to Agg

    y, pd_score = toy_pd
    plot_reliability_curve(y, pd_score, tmp_path / "reliability.png")
    plot_ks(y, pd_score, tmp_path / "ks.png")
    # An open pyplot figure is what a notebook displays at the end of a cell.
    assert plt.get_fignums() == []


def test_reliability_curves_of_three_models_write_a_png(tmp_path: Path, toy_pd: ToyData) -> None:
    y, pd_score = toy_pd
    path = tmp_path / "calibration.png"
    pds = {"calibrated": pd_score, "too high": np.sqrt(pd_score), "too low": pd_score / 2}
    assert plot_reliability_curves(y, pds, path, title="Three models") == path
    assert_png_written(path)


@pytest.mark.parametrize(
    ("n_models", "message"),
    [pytest.param(0, "at least one", id="none"), pytest.param(4, "at most 3", id="four")],
)
def test_reliability_curves_reject_too_few_or_too_many_models(
    tmp_path: Path, toy_pd: ToyData, n_models: int, message: str
) -> None:
    y, pd_score = toy_pd
    with pytest.raises(ValueError, match=message):
        plot_reliability_curves(
            y, {f"m{i}": pd_score for i in range(n_models)}, tmp_path / "calibration.png"
        )
    assert list(tmp_path.iterdir()) == []


def test_reliability_curves_reject_a_model_of_the_wrong_length(
    tmp_path: Path, toy_pd: ToyData
) -> None:
    y, pd_score = toy_pd
    with pytest.raises(ValueError, match="same non-zero length"):
        plot_reliability_curves(y, {"ok": pd_score, "short": pd_score[:-1]}, tmp_path / "c.png")


def test_ks_panels_write_a_png(tmp_path: Path, toy_pd: ToyData) -> None:
    y, pd_score = toy_pd
    path = tmp_path / "ks.png"
    assert plot_ks_panels(y, {"model a": pd_score, "model b": pd_score**2}, path) == path
    assert_png_written(path)


def test_ks_panels_reject_no_models_and_one_class(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="at least one"):
        plot_ks_panels([0, 1], {}, tmp_path / "ks.png")
    with pytest.raises(ValueError, match="both classes"):
        plot_ks_panels([1, 1], {"model": [0.2, 0.4]}, tmp_path / "ks.png")
    assert list(tmp_path.iterdir()) == []


# --- metric_summary and update_metrics_json ---


def test_metric_summary_matches_the_single_metrics() -> None:
    summary = metric_summary(MIXED_Y, MIXED_SCORES)
    assert summary["roc_auc"] == roc_auc(MIXED_Y, MIXED_SCORES)
    assert summary["gini"] == gini(MIXED_Y, MIXED_SCORES)
    assert summary["ks"] == ks_statistic(MIXED_Y, MIXED_SCORES)
    assert summary["pr_auc"] == pr_auc(MIXED_Y, MIXED_SCORES)
    assert summary["brier"] == brier(MIXED_Y, MIXED_SCORES)


def test_metric_summary_compares_mean_pd_with_the_default_rate() -> None:
    # Mean PD = (0.9 + 0.8 + 0.7 + 0.1) / 4 = 0.625; 2 defaults of 4 -> observed rate 0.5.
    summary = metric_summary(MIXED_Y, MIXED_SCORES)
    assert summary["mean_pd"] == pytest.approx(0.625)
    assert summary["observed_default_rate"] == 0.5
    assert summary["mean_pd_minus_observed"] == pytest.approx(0.125)
    assert (summary["n_rows"], summary["n_defaults"]) == (4, 2)
    assert all(type(value) in (float, int) for value in summary.values())


def test_metric_summary_rejects_probabilities_outside_0_1() -> None:
    with pytest.raises(ValueError, match=r"\[0, 1\]"):
        metric_summary([0, 1], [0.2, 1.5])


def test_update_metrics_json_creates_the_file(tmp_path: Path) -> None:
    path = tmp_path / "reports" / "metrics.json"
    assert update_metrics_json(path, {"model_a": {"gini": 0.5}}) == path
    assert json.loads(path.read_text(encoding="utf-8")) == {"model_a": {"gini": 0.5}}


def test_update_metrics_json_keeps_other_sections_and_replaces_its_own(tmp_path: Path) -> None:
    path = tmp_path / "metrics.json"
    update_metrics_json(path, {"model_a": {"gini": 0.5, "ks": 0.4}, "model_b": {"gini": 0.3}})
    update_metrics_json(path, {"model_a": {"gini": 0.6}})
    assert json.loads(path.read_text(encoding="utf-8")) == {
        "model_a": {"gini": 0.6},  # the whole section is replaced, so "ks" is gone
        "model_b": {"gini": 0.3},
    }


def test_update_metrics_json_rejects_nan_and_leaves_the_file_intact(tmp_path: Path) -> None:
    path = tmp_path / "metrics.json"
    update_metrics_json(path, {"model_a": {"gini": 0.5}})
    with pytest.raises(ValueError):
        update_metrics_json(path, {"model_b": {"gini": float("nan")}})
    assert json.loads(path.read_text(encoding="utf-8")) == {"model_a": {"gini": 0.5}}


# --- paired_bootstrap ---

ALL_METRICS: dict[str, Metric] = {"gini": gini, "ks": ks_statistic, "pr_auc": pr_auc, "brier": brier}


@pytest.fixture
def bootstrap_data() -> ToyData:
    """400 made-up applicants with about 10% defaults and a calibrated PD."""
    rng = np.random.default_rng(7)
    pd_score = rng.uniform(0.0, 0.2, size=400)
    return rng.binomial(1, pd_score), pd_score


def test_identical_scores_give_a_zero_difference(bootstrap_data: ToyData) -> None:
    y, pd_score = bootstrap_data
    result = paired_bootstrap(y, pd_score, pd_score.copy(), ALL_METRICS, n_resamples=100)
    for name in ALL_METRICS:
        assert result[name] == {
            "difference": 0.0,
            "ci_low": 0.0,
            "ci_high": 0.0,
            "share_a_greater": 0.0,
        }, name


def test_perfect_against_random_gives_an_interval_above_zero(bootstrap_data: ToyData) -> None:
    y, _ = bootstrap_data
    perfect = np.where(y == 1, 0.9, 0.1)  # every default above every non-default
    random = np.random.default_rng(3).uniform(size=y.size)
    result = paired_bootstrap(y, perfect, random, {"gini": gini, "ks": ks_statistic}, n_resamples=200)
    for name in ("gini", "ks"):
        assert result[name]["ci_low"] > 0
        assert result[name]["ci_low"] <= result[name]["difference"] <= result[name]["ci_high"]
        assert result[name]["share_a_greater"] == 1.0


def test_the_same_seed_gives_the_same_result(bootstrap_data: ToyData) -> None:
    y, pd_score = bootstrap_data
    other = np.sqrt(pd_score)
    first = paired_bootstrap(y, pd_score, other, ALL_METRICS, n_resamples=50, seed=42)
    assert first == paired_bootstrap(y, pd_score, other, ALL_METRICS, n_resamples=50, seed=42)
    assert first != paired_bootstrap(y, pd_score, other, ALL_METRICS, n_resamples=50, seed=7)


def test_result_is_json_ready(bootstrap_data: ToyData) -> None:
    y, pd_score = bootstrap_data
    result = paired_bootstrap(y, pd_score, pd_score / 2, ALL_METRICS, n_resamples=20)
    json.dumps(result, allow_nan=False)
    assert list(result) == list(ALL_METRICS)


def test_stratified_resamples_keep_the_number_of_defaults() -> None:
    labels = np.array([0] * 90 + [1] * 10)
    rng = np.random.default_rng(0)
    for _ in range(20):
        rows = _resample_rows(labels, rng, stratified=True)
        assert rows.size == 100
        assert labels[rows].sum() == 10
    # Without stratification the number of defaults varies between resamples.
    counts = {int(labels[_resample_rows(labels, rng, stratified=False)].sum()) for _ in range(20)}
    assert len(counts) > 1


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        pytest.param({"metrics": {}}, "at least one metric", id="no-metrics"),
        pytest.param({"n_resamples": 0}, "at least 1", id="zero-resamples"),
        pytest.param({"score_b": [0.1, 0.2]}, "same non-zero length", id="wrong-length"),
    ],
)
def test_paired_bootstrap_rejects_bad_input(
    bootstrap_data: ToyData, kwargs: dict[str, Any], message: str
) -> None:
    y, pd_score = bootstrap_data
    arguments: dict[str, Any] = {
        "y_true": y,
        "score_a": pd_score,
        "score_b": pd_score,
        "metrics": {"gini": gini},
        "n_resamples": 5,
    }
    with pytest.raises(ValueError, match=message):
        paired_bootstrap(**{**arguments, **kwargs})


# --- bootstrap_interval (one model) ---

INTERVAL_METRICS: dict[str, Metric] = {"roc_auc": roc_auc, **ALL_METRICS}


def test_perfect_scores_give_a_degenerate_interval_at_the_top(bootstrap_data: ToyData) -> None:
    # Every default scores above every non-default. A stratified resample still holds both
    # classes, and its rows keep that order, so every resample is perfect too.
    y, _ = bootstrap_data
    perfect = np.where(y == 1, 0.9, 0.1)
    result = bootstrap_interval(y, perfect, INTERVAL_METRICS, n_resamples=100)
    for name in ("roc_auc", "gini", "ks", "pr_auc"):
        assert result[name] == {"value": 1.0, "ci_low": 1.0, "ci_high": 1.0}, name


def test_constant_scores_give_known_values_in_every_stratified_resample() -> None:
    # 20 defaults among 100 applicants, all scored 0.5. Stratification keeps 20 defaults in each
    # resample, so every resample has AUC 0.5, Gini 0, KS 0, average precision 0.2 (the
    # default share) and Brier 0.25 ((0.5)^2 for everyone): the interval collapses to the value.
    y = np.array([0] * 80 + [1] * 20)
    constant = np.full(y.size, 0.5)
    expected = {"roc_auc": 0.5, "gini": 0.0, "ks": 0.0, "pr_auc": 0.2, "brier": 0.25}
    result = bootstrap_interval(y, constant, INTERVAL_METRICS, n_resamples=50)
    for name, value in expected.items():
        assert result[name]["value"] == pytest.approx(value), name
        assert result[name]["ci_low"] == pytest.approx(value), name
        assert result[name]["ci_high"] == pytest.approx(value), name


def test_value_is_the_metric_on_all_rows_and_lies_in_the_interval(bootstrap_data: ToyData) -> None:
    y, pd_score = bootstrap_data
    result = bootstrap_interval(y, pd_score, INTERVAL_METRICS, n_resamples=200)
    for name, metric in INTERVAL_METRICS.items():
        assert result[name]["value"] == metric(y, pd_score), name
        assert result[name]["ci_low"] < result[name]["value"] < result[name]["ci_high"], name


def test_interval_uses_the_same_resamples_as_paired_bootstrap(bootstrap_data: ToyData) -> None:
    # Against constant scores, whose Gini is 0 in every stratified resample, the paired
    # difference equals the model's own Gini resample by resample. Same seed, same draws, so
    # the two intervals must be identical.
    y, pd_score = bootstrap_data
    constant = np.full(y.size, 0.5)
    paired = paired_bootstrap(y, pd_score, constant, {"gini": gini}, n_resamples=200, seed=42)
    single = bootstrap_interval(y, pd_score, {"gini": gini}, n_resamples=200, seed=42)
    assert single["gini"]["ci_low"] == pytest.approx(paired["gini"]["ci_low"])
    assert single["gini"]["ci_high"] == pytest.approx(paired["gini"]["ci_high"])


def test_interval_seed_reproducibility_and_json(bootstrap_data: ToyData) -> None:
    y, pd_score = bootstrap_data
    first = bootstrap_interval(y, pd_score, INTERVAL_METRICS, n_resamples=50, seed=42)
    assert first == bootstrap_interval(y, pd_score, INTERVAL_METRICS, n_resamples=50, seed=42)
    assert first != bootstrap_interval(y, pd_score, INTERVAL_METRICS, n_resamples=50, seed=7)
    json.dumps(first, allow_nan=False)
    assert list(first) == list(INTERVAL_METRICS)
    assert all(type(v) is float for entry in first.values() for v in entry.values())


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        pytest.param({"metrics": {}}, "at least one metric", id="no-metrics"),
        pytest.param({"n_resamples": 0}, "at least 1", id="zero-resamples"),
        pytest.param({"y_score": [0.1, 0.2]}, "same non-zero length", id="wrong-length"),
        pytest.param({"y_true": np.zeros(400, dtype=int)}, "both classes", id="one-class"),
    ],
)
def test_bootstrap_interval_rejects_bad_input(
    bootstrap_data: ToyData, kwargs: dict[str, Any], message: str
) -> None:
    y, pd_score = bootstrap_data
    arguments: dict[str, Any] = {
        "y_true": y,
        "y_score": pd_score,
        "metrics": {"gini": gini},
        "n_resamples": 5,
    }
    with pytest.raises(ValueError, match=message):
        bootstrap_interval(**{**arguments, **kwargs})


class TestCutoffTableMarkdown:
    def test_percentages_and_nan_known_answer(self) -> None:
        table = cutoff_table([0, 1, 0, 1], [0.2, 0.4, 0.6, 0.8], [0.1, 0.5])
        lines = cutoff_table_markdown(table).splitlines()
        assert lines[0].startswith("| PD cutoff | Approval rate |")
        # 0.1: nobody approved, so the bad rate is n/a and every defaulter is caught.
        assert lines[2] == "| 0.10 | 0.0% | n/a | 100.0% |"
        # 0.5: 0.2 and 0.4 approved; one of them defaulted; one of two defaulters caught.
        assert lines[3] == "| 0.50 | 50.0% | 50.0% | 50.0% |"

    def test_other_frames_raise(self) -> None:
        with pytest.raises(ValueError, match="cutoff_table"):
            cutoff_table_markdown(pd.DataFrame({"cutoff": [0.1]}))
