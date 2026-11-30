"""Evaluation of a binary probability-of-default model: metrics, a cutoff table and figures.

Everything here is stateless, so it is plain functions (CLAUDE.md). Each function takes
``y_true`` (0/1 labels, 1 = default) and a score or predicted probability, and checks the inputs.

- The metrics return a Python float, ready for reports/metrics.json. Definitions chosen by
  Andrew (2026-11-27): KS is the absolute two-sample statistic max |TPR - FPR|; PR-AUC is
  average precision.
- ``cutoff_table`` lays out the approval-versus-risk trade-off at several PD cutoffs. It does
  not pick a cutoff.
- ``plot_reliability_curve`` and ``plot_ks`` write a PNG and return its path. They draw on a
  bare matplotlib Figure, never pyplot, so no window or notebook output appears and no figure
  stays open. ``plot_reliability_curves`` (up to three models on one plot) and
  ``plot_ks_panels`` (one panel per model) compare models in the same style.
- ``metric_summary`` bundles all metrics for one set of predictions, and
  ``update_metrics_json`` writes such results into reports/metrics.json.
- ``paired_bootstrap`` compares two models on the same applicants: the difference of each
  metric with a bootstrap confidence interval over those applicants.
- ``bootstrap_interval`` gives one model's metrics a bootstrap confidence interval, drawn the
  same way as ``paired_bootstrap``.
"""

from __future__ import annotations

import json
import os
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any, Literal

import numpy as np
import numpy.typing as npt
import pandas as pd
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from sklearn.calibration import calibration_curve
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score, roc_curve

from credit_risk.data import PROJECT_ROOT

# Every reported number is written here by code, never typed by hand (CLAUDE.md).
METRICS_PATH = PROJECT_ROOT / "reports" / "metrics.json"
FIGURES_DIR = PROJECT_ROOT / "reports" / "figures"

# PD cutoffs for cutoff_table: 5% to 30% in steps of 5 points. A tuple of literals, so the default
# cannot be changed in place and carries no float noise (np.arange gives 0.15000000000000002).
DEFAULT_CUTOFFS: tuple[float, ...] = (0.05, 0.10, 0.15, 0.20, 0.25, 0.30)

# A metric as the functions below define it: (labels, scores) -> float.
Metric = Callable[[npt.ArrayLike, npt.ArrayLike], float]
# Percentiles of the bootstrap differences that bound a 95% interval. Literals, as for the cutoffs:
# (1 - 0.95) / 2 * 100 would give 2.5000000000000022.
_CI_PERCENTILES = (2.5, 97.5)

# Figure style: the first three slots of a colour-blind-checked categorical palette for the data,
# neutral inks for text, a recessive grid and axes.
_SERIES_1 = "#257de0"  # blue
_SERIES_2 = "#f47230"  # orange; below 3:1 contrast on white, so its line also gets a text label
_SERIES_3 = "#00b894"  # aqua; below 3:1 too, so every series also has its own marker and a legend
_SERIES = (_SERIES_1, _SERIES_2, _SERIES_3)
# Second encoding for the reliability curves: a series is never told apart by colour alone.
_MARKERS = ("o", "s", "^")
_INK = "#191919"
_SECONDARY_INK = "#666666"
_GRID = "#e7e7e7"
_AXIS = "#c2c2c2"
_LINE_WIDTH = 1.0  # points, about 2 px at _DPI
_KS_YLABEL = "Cumulative share (score ≤ x)"
_DPI = 150


def roc_auc(y_true: npt.ArrayLike, y_score: npt.ArrayLike) -> float:
    """Area under the ROC curve: the chance that a random default scores above a random non-default."""
    labels, scores = _check_inputs(y_true, y_score, both_classes=True)
    return float(roc_auc_score(labels, scores))


def gini(y_true: npt.ArrayLike, y_score: npt.ArrayLike) -> float:
    """Gini coefficient, 2 * AUC - 1: -1 for reversed scores, 0 for random, 1 for perfect."""
    return 2.0 * roc_auc(y_true, y_score) - 1.0


def ks_statistic(y_true: npt.ArrayLike, y_score: npt.ArrayLike) -> float:
    """Kolmogorov-Smirnov statistic: the largest gap between the score distributions of
    defaults and non-defaults, max |TPR - FPR| over all thresholds."""
    labels, scores = _check_inputs(y_true, y_score, both_classes=True)
    # drop_intermediate=False keeps every threshold, so no candidate for the maximum is lost.
    fpr, tpr, _ = roc_curve(labels, scores, drop_intermediate=False)
    return float(np.max(np.abs(tpr - fpr)))


def pr_auc(y_true: npt.ArrayLike, y_score: npt.ArrayLike) -> float:
    """Area under the precision-recall curve as average precision (step-wise, no interpolation)."""
    labels, scores = _check_inputs(y_true, y_score, both_classes=True)
    return float(average_precision_score(labels, scores))


def brier(y_true: npt.ArrayLike, y_proba: npt.ArrayLike) -> float:
    """Brier score: mean squared error of the predicted default probabilities (0 is perfect)."""
    labels, proba = _check_inputs(y_true, y_proba, both_classes=False)
    _check_probabilities(proba)
    return float(brier_score_loss(labels, proba))


def metric_summary(y_true: npt.ArrayLike, pd_score: npt.ArrayLike) -> dict[str, float | int]:
    """All reported metrics for one set of predicted PDs, as a JSON-ready dict.

    Besides the ranking metrics and the Brier score, it compares the mean predicted PD with the
    observed default rate: for a calibrated model the two are close (calibration in the large).
    """
    labels, proba = _check_inputs(y_true, pd_score, both_classes=True)
    _check_probabilities(proba)
    mean_pd = float(proba.mean())
    observed = float(labels.mean())
    return {
        "roc_auc": roc_auc(labels, proba),
        "gini": gini(labels, proba),
        "ks": ks_statistic(labels, proba),
        "pr_auc": pr_auc(labels, proba),
        "brier": brier(labels, proba),
        "mean_pd": mean_pd,
        "observed_default_rate": observed,
        "mean_pd_minus_observed": mean_pd - observed,
        "n_rows": int(labels.size),
        "n_defaults": int(labels.sum()),
    }


def paired_bootstrap(
    y_true: npt.ArrayLike,
    score_a: npt.ArrayLike,
    score_b: npt.ArrayLike,
    metrics: Mapping[str, Metric],
    *,
    n_resamples: int = 2000,
    seed: int = 42,
    stratified: bool = True,
) -> dict[str, dict[str, float]]:
    """Paired bootstrap of metric(a) - metric(b) for two models scored on the same applicants.

    Each resample draws applicants with replacement, and both models are measured on the same
    drawn applicants. Whatever makes an applicant easy or hard affects both models alike and
    largely cancels out of the difference, so the interval is much narrower than one built
    from each model's own interval. With ``stratified=True`` defaults and non-defaults are
    drawn separately, so every resample has the observed number of defaults; PR-AUC and the
    Brier score depend on the default rate, which then stays fixed. Without stratification a
    resample may lack a class, and the ranking metrics raise.

    Returns, for each named metric (JSON-ready):

    - ``difference``: metric(a) - metric(b) on all applicants;
    - ``ci_low`` and ``ci_high``: the 2.5th and 97.5th percentiles of the resampled
      differences (a 95% percentile interval);
    - ``share_a_greater``: the share of resamples with a - b > 0. For a metric where lower is
      better (the Brier score) that is the share where a is worse.

    The interval covers the sampling of these applicants only, not the randomness of training.
    """
    labels, a = _check_inputs(y_true, score_a, both_classes=True)
    _, b = _check_inputs(labels, score_b, both_classes=True)
    _check_bootstrap_options(metrics, n_resamples)
    rng = np.random.default_rng(seed)
    functions = tuple(metrics.values())
    differences = np.empty((n_resamples, len(functions)))
    for resample in range(n_resamples):
        rows = _resample_rows(labels, rng, stratified=stratified)
        drawn = labels[rows]
        for column, metric in enumerate(functions):
            differences[resample, column] = metric(drawn, a[rows]) - metric(drawn, b[rows])

    result: dict[str, dict[str, float]] = {}
    for column, (name, metric) in enumerate(metrics.items()):
        low, high = np.percentile(differences[:, column], _CI_PERCENTILES)
        result[name] = {
            "difference": float(metric(labels, a) - metric(labels, b)),
            "ci_low": float(low),
            "ci_high": float(high),
            "share_a_greater": float(np.mean(differences[:, column] > 0)),
        }
    return result


def bootstrap_interval(
    y_true: npt.ArrayLike,
    y_score: npt.ArrayLike,
    metrics: Mapping[str, Metric],
    *,
    n_resamples: int = 2000,
    seed: int = 42,
    stratified: bool = True,
) -> dict[str, dict[str, float]]:
    """Bootstrap interval of each metric for one model's scores.

    Each resample draws applicants with replacement and computes every metric on them. The
    draws are those of ``paired_bootstrap`` (same ``_resample_rows``, same seed handling), so
    with the same labels, seed and settings both functions see the same resamples. With
    ``stratified=True`` every resample keeps the observed number of defaults.

    Returns, for each named metric (JSON-ready):

    - ``value``: the metric on all applicants;
    - ``ci_low`` and ``ci_high``: the 2.5th and 97.5th percentiles of the resampled values
      (a 95% percentile interval).

    The interval covers the sampling of these applicants only, not the randomness of training.
    """
    labels, scores = _check_inputs(y_true, y_score, both_classes=True)
    _check_bootstrap_options(metrics, n_resamples)
    rng = np.random.default_rng(seed)
    functions = tuple(metrics.values())
    values = np.empty((n_resamples, len(functions)))
    for resample in range(n_resamples):
        rows = _resample_rows(labels, rng, stratified=stratified)
        drawn = labels[rows]
        for column, metric in enumerate(functions):
            values[resample, column] = metric(drawn, scores[rows])

    result: dict[str, dict[str, float]] = {}
    for column, (name, metric) in enumerate(metrics.items()):
        low, high = np.percentile(values[:, column], _CI_PERCENTILES)
        result[name] = {
            "value": float(metric(labels, scores)),
            "ci_low": float(low),
            "ci_high": float(high),
        }
    return result


def update_metrics_json(
    path: str | os.PathLike[str], updates: Mapping[str, Mapping[str, Any]]
) -> Path:
    """Write ``updates`` into the JSON file at ``path`` and return the path.

    Each key of ``updates`` is a top-level section (e.g. ``"logreg_baseline"``) and replaces
    that whole section; sections not named are kept, so stages can add their results one by
    one. The file is created if it does not exist. NaN or inf raise ValueError instead of being
    written, because they are not valid JSON.
    """
    output = Path(path)
    existing: dict[str, Any] = (
        json.loads(output.read_text(encoding="utf-8")) if output.exists() else {}
    )
    merged = {**existing, **{name: dict(section) for name, section in updates.items()}}
    # Serialise before touching the file, so a NaN leaves the old file intact.
    text = json.dumps(merged, indent=2, allow_nan=False) + "\n"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(text, encoding="utf-8")
    return output


def cutoff_table(
    y_true: npt.ArrayLike,
    pd_score: npt.ArrayLike,
    cutoffs: npt.ArrayLike = DEFAULT_CUTOFFS,
) -> pd.DataFrame:
    """Approval-versus-risk trade-off at each PD cutoff: one row per cutoff, in the given order.

    An applicant is approved when PD < cutoff and rejected otherwise. This is the sklearn
    convention, where a score at or above the threshold is the positive class (here a predicted
    default). The table lays out the options; it does not pick a cutoff.

    Columns, all shares in [0, 1]:

    - ``approval_rate``: share of all applicants who are approved.
    - ``bad_rate_among_approved``: share of the approved who defaulted; NaN when nobody is approved.
    - ``share_of_defaulters_caught``: share of all defaulters whom the cutoff rejects.
    """
    labels, proba = _check_inputs(y_true, pd_score, both_classes=True)
    _check_probabilities(proba)
    levels = _check_cutoffs(cutoffs)
    is_default = labels == 1
    n_defaults = int(is_default.sum())
    rows = []
    for cutoff in levels:
        approved = proba < cutoff
        n_approved = int(approved.sum())
        defaults_approved = int((approved & is_default).sum())
        rows.append(
            {
                "cutoff": float(cutoff),
                "approval_rate": n_approved / len(proba),
                # With nobody approved the bad rate is 0/0: NaN, not a misleading 0.
                "bad_rate_among_approved": (
                    defaults_approved / n_approved if n_approved else float("nan")
                ),
                "share_of_defaulters_caught": (n_defaults - defaults_approved) / n_defaults,
            }
        )
    return pd.DataFrame(rows)


def cutoff_table_markdown(table: pd.DataFrame) -> str:
    """A ``cutoff_table`` result as a Markdown table: the cutoff with two decimals and every
    share as a percentage with one decimal ("n/a" for the NaN bad rate when nobody is approved)."""
    columns = ("cutoff", "approval_rate", "bad_rate_among_approved", "share_of_defaulters_caught")
    missing = [column for column in columns if column not in table.columns]
    if missing:
        raise ValueError(f"not a cutoff_table result: missing columns {missing}")
    lines = [
        "| PD cutoff | Approval rate | Bad rate among approved | Share of defaulters caught |",
        "| ---: | ---: | ---: | ---: |",
    ]
    for row in table.itertuples(index=False):
        shares = (row.approval_rate, row.bad_rate_among_approved, row.share_of_defaulters_caught)
        cells = [f"{row.cutoff:.2f}", *("n/a" if np.isnan(v) else f"{v:.1%}" for v in shares)]
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines) + "\n"


def plot_reliability_curve(
    y_true: npt.ArrayLike,
    pd_score: npt.ArrayLike,
    path: str | os.PathLike[str],
    *,
    n_bins: int = 10,
    strategy: Literal["quantile", "uniform"] = "quantile",
) -> Path:
    """Write a reliability curve to ``path`` (PNG) and return the path. Nothing is shown.

    Applicants are grouped into ``n_bins`` bins of predicted PD. Each point is one bin's mean
    predicted PD against its observed default rate, so a calibrated model lies on the diagonal.
    ``strategy="quantile"`` makes bins with equal numbers of applicants; ``"uniform"`` splits
    [0, 1] into bins of equal width. Empty bins are dropped (sklearn's ``calibration_curve``), so
    there can be fewer than ``n_bins`` points; the legend gives the number drawn.
    """
    return plot_reliability_curves(
        y_true, {"Model": pd_score}, path, n_bins=n_bins, strategy=strategy
    )


def plot_reliability_curves(
    y_true: npt.ArrayLike,
    pd_scores: Mapping[str, npt.ArrayLike],
    path: str | os.PathLike[str],
    *,
    n_bins: int = 10,
    strategy: Literal["quantile", "uniform"] = "quantile",
    title: str = "Reliability curve",
) -> Path:
    """Reliability curves of up to three models on the same applicants, one series per entry
    of ``pd_scores`` (label -> predicted PD), on the same axes. Binning as in
    ``plot_reliability_curve``; each model is binned on its own PDs. Writes a PNG to ``path``
    and returns the path. Nothing is shown.

    Three is the cap because the first three palette slots stay distinguishable in every
    pairing, also for colour-blind readers; each series also gets its own marker.
    """
    if not pd_scores:
        raise ValueError("pd_scores must name at least one model")
    if len(pd_scores) > len(_SERIES):
        raise ValueError(f"at most {len(_SERIES)} models fit on one plot, got {len(pd_scores)}")
    curves = []
    for label, pd_score in pd_scores.items():
        labels, proba = _check_inputs(y_true, pd_score, both_classes=False)
        _check_probabilities(proba)
        observed, predicted = calibration_curve(labels, proba, n_bins=n_bins, strategy=strategy)
        curves.append((label, observed, predicted))
    output = _check_png_path(path)
    # One range for both axes, so the diagonal runs corner to corner. It stops just above the
    # data, because PDs crowd near 0 when the default rate is about 8%. The cap of 1.05 rather
    # than 1 keeps a point at a default rate of 1.0 from being cut in half by the frame.
    highest = max(float(max(observed.max(), predicted.max())) for _, observed, predicted in curves)
    limit = min(1.05, 1.1 * highest) if highest > 0 else 1.0

    fig, ax = _new_axes(
        (5.5, 5.8),
        title=title,
        xlabel="Mean predicted PD in bin",
        ylabel="Observed default rate in bin",
    )
    ax.plot(
        [0, limit],
        [0, limit],
        color=_SECONDARY_INK,
        linewidth=_LINE_WIDTH,
        linestyle="--",
        label="Perfect calibration",
    )
    for (label, observed, predicted), color, marker in zip(curves, _SERIES, _MARKERS):
        ax.plot(
            predicted,
            observed,
            color=color,
            linewidth=_LINE_WIDTH,
            marker=marker,
            markersize=6,
            markeredgecolor="white",
            markeredgewidth=1,
            label=f"{label} ({predicted.size} {strategy} bins)",
        )
    ax.set_xlim(0, limit)
    ax.set_ylim(0, limit)
    # Model labels can be long ("lightgbm + isotonic (8 quantile bins)"): two side by side
    # would be cut off at the figure edge, so several models get one legend row each.
    _add_legend(fig, ncols=2 if len(curves) == 1 else 1)
    return _save_png(fig, output)


def plot_ks(
    y_true: npt.ArrayLike,
    y_score: npt.ArrayLike,
    path: str | os.PathLike[str],
) -> Path:
    """Write a KS plot to ``path`` (PNG) and return the path. Nothing is shown.

    The two lines are the cumulative shares of non-defaulters (goods) and of defaulters (bads)
    with a score at or below x, i.e. their empirical CDFs. The vertical segment marks the KS
    point, the largest gap between the lines, which equals ``ks_statistic(y_true, y_score)``.
    When several scores share the largest gap, the lowest one is marked.
    """
    labels, scores = _check_inputs(y_true, y_score, both_classes=True)
    output = _check_png_path(path)
    fig, ax = _new_axes(
        (6.4, 4.8),
        title="",
        xlabel="Score (predicted PD)",
        ylabel=_KS_YLABEL,
    )
    ks, at = _draw_ks(ax, labels, scores)
    ax.set_title(f"KS plot: KS = {ks:.3f} at score {at:.3f}", color=_INK, loc="left")
    _add_legend(fig, ncols=3)
    return _save_png(fig, output)


def plot_ks_panels(
    y_true: npt.ArrayLike,
    scores: Mapping[str, npt.ArrayLike],
    path: str | os.PathLike[str],
) -> Path:
    """KS plots of several models on the same applicants, one panel per entry of ``scores``
    (label -> score), side by side with a shared y axis. Each panel is drawn as in ``plot_ks``.
    Writes a PNG to ``path`` and returns the path. Nothing is shown.
    """
    if not scores:
        raise ValueError("scores must name at least one model")
    checked = {
        label: _check_inputs(y_true, score, both_classes=True) for label, score in scores.items()
    }
    output = _check_png_path(path)
    fig = Figure(figsize=(5.2 * len(checked), 4.8), layout="constrained")
    axes = fig.subplots(1, len(checked), sharey=True, squeeze=False)[0]
    for index, (ax, (label, (labels, model_scores))) in enumerate(zip(axes, checked.items())):
        _style_axes(
            ax,
            title="",
            xlabel="Score (predicted PD)",
            ylabel=_KS_YLABEL if index == 0 else "",
        )
        ks, at = _draw_ks(ax, labels, model_scores)
        ax.set_title(f"{label}: KS = {ks:.3f} at {at:.3f}", color=_INK, loc="left")
    # The panels share their line styles, so the legend takes the first panel's entries only.
    _add_legend(fig, ncols=3, axes=axes[0])
    return _save_png(fig, output)


def _draw_ks(
    ax: Axes, labels: npt.NDArray[np.int_], scores: npt.NDArray[np.float64]
) -> tuple[float, float]:
    """Draw both cumulative shares and the KS gap on ``ax``; return the KS and its score."""
    grid, share_goods, share_bads = _cumulative_shares(labels, scores)
    gaps = np.abs(share_goods - share_bads)
    best = int(np.argmax(gaps))  # argmax returns the first maximum, i.e. the lowest score
    ks, at = float(gaps[best]), float(grid[best])
    goods_on_top = bool(share_goods[best] >= share_bads[best])
    high = float(max(share_goods[best], share_bads[best]))
    low = float(min(share_goods[best], share_bads[best]))

    # Each line starts from 0 at the lowest score, so its first jump is drawn too.
    steps_x = np.concatenate(([grid[0]], grid))
    for label, share, color in (
        ("Non-defaulters (goods)", share_goods, _SERIES_1),
        ("Defaulters (bads)", share_bads, _SERIES_2),
    ):
        steps_y = np.concatenate(([0.0], share))
        ax.step(steps_x, steps_y, where="post", color=color, linewidth=_LINE_WIDTH, label=label)
    ax.plot(
        [at, at],
        [low, high],
        color=_INK,
        linewidth=_LINE_WIDTH,
        marker="o",
        markersize=5,
        markeredgecolor="white",
        markeredgewidth=1,
        label="KS gap",
    )
    # Name both lines at the KS point, where they are furthest apart. Both are CDFs and never
    # fall, so no line passes above-left of the upper point or below-right of the lower point.
    upper, lower = ("goods", "bads") if goods_on_top else ("bads", "goods")
    for name, y, offset, ha, va in (
        (upper, high, (-6, 6), "right", "bottom"),
        (lower, low, (6, -6), "left", "top"),
    ):
        ax.annotate(
            name,
            (at, y),
            xytext=offset,
            textcoords="offset points",
            ha=ha,
            va=va,
            color=_SECONDARY_INK,
        )
    ax.set_ylim(0, 1.02)
    return ks, at


def _check_inputs(
    y_true: npt.ArrayLike, y_score: npt.ArrayLike, *, both_classes: bool
) -> tuple[npt.NDArray[np.int_], npt.NDArray[np.float64]]:
    labels = np.asarray(y_true)
    scores = np.asarray(y_score, dtype=float)
    if labels.ndim != 1 or scores.ndim != 1:
        raise ValueError("y_true and the scores must be 1-D arrays")
    if len(labels) == 0 or len(labels) != len(scores):
        raise ValueError(
            f"y_true and the scores must have the same non-zero length, got {len(labels)} and {len(scores)}"
        )
    if not np.isin(labels, (0, 1)).all():
        raise ValueError("y_true must contain only 0 and 1")
    if not np.isfinite(scores).all():
        raise ValueError("scores must be finite (no NaN or inf)")
    if both_classes and np.unique(labels).size < 2:
        # sklearn 1.9.1 only warns here and returns nan (ROC AUC) or 0.0 (average precision).
        raise ValueError("y_true must contain both classes (0 and 1) for this metric")
    return labels.astype(int), scores


def _check_probabilities(proba: npt.NDArray[np.float64]) -> None:
    if ((proba < 0) | (proba > 1)).any():
        raise ValueError("predicted probabilities must lie in [0, 1]")


def _check_cutoffs(cutoffs: npt.ArrayLike) -> npt.NDArray[np.float64]:
    levels = np.asarray(cutoffs, dtype=float)
    if levels.ndim != 1 or levels.size == 0:
        raise ValueError("cutoffs must be a non-empty 1-D sequence of PD levels")
    if not (np.isfinite(levels) & (levels >= 0) & (levels <= 1)).all():
        raise ValueError("cutoffs must be finite PD levels in [0, 1]")
    return levels


def _check_bootstrap_options(metrics: Mapping[str, Metric], n_resamples: int) -> None:
    if not metrics:
        raise ValueError("metrics must name at least one metric")
    if n_resamples < 1:
        raise ValueError(f"n_resamples must be at least 1, got {n_resamples}")


def _resample_rows(
    labels: npt.NDArray[np.int_], rng: np.random.Generator, *, stratified: bool
) -> npt.NDArray[np.intp]:
    """Row positions of one bootstrap resample, drawn with replacement, as many as ``labels``.

    Stratified: non-defaults and defaults are drawn separately, each as many times as there
    are of them, so the resample has exactly the observed number of defaults.
    """
    if not stratified:
        return rng.integers(0, labels.size, size=labels.size)
    groups = (np.flatnonzero(labels == 0), np.flatnonzero(labels == 1))
    return np.concatenate([rng.choice(group, size=group.size, replace=True) for group in groups])


def _cumulative_shares(
    labels: npt.NDArray[np.int_], scores: npt.NDArray[np.float64]
) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64], npt.NDArray[np.float64]]:
    """Each distinct score, and the shares of goods and of bads scoring at or below it."""
    grid = np.unique(scores)  # sorted distinct scores
    goods = np.sort(scores[labels == 0])
    bads = np.sort(scores[labels == 1])
    # side="right" counts the scores <= each grid value, so ties at that value are included.
    share_goods = np.searchsorted(goods, grid, side="right") / goods.size
    share_bads = np.searchsorted(bads, grid, side="right") / bads.size
    return grid, share_goods, share_bads


def _check_png_path(path: str | os.PathLike[str]) -> Path:
    # Without this check, savefig("figure") would quietly write figure.png, so the returned
    # path would not be the file.
    output = Path(path)
    if output.suffix.lower() != ".png":
        raise ValueError(
            f"figures are saved as PNG, so the path must end in .png, got {output.name!r}"
        )
    return output


def _new_axes(
    figsize: tuple[float, float], *, title: str, xlabel: str, ylabel: str
) -> tuple[Figure, Axes]:
    # A bare Figure, not pyplot: pyplot would hand the figure to the active backend (a window,
    # or a notebook cell's output) and keep it open until closed. This one is never shown and is
    # freed once the plot function returns.
    fig = Figure(figsize=figsize, layout="constrained")
    ax: Axes = fig.subplots()
    _style_axes(ax, title=title, xlabel=xlabel, ylabel=ylabel)
    return fig, ax


def _style_axes(ax: Axes, *, title: str, xlabel: str, ylabel: str) -> None:
    ax.set_title(title, color=_INK, loc="left")
    ax.set_xlabel(xlabel, color=_SECONDARY_INK)
    ax.set_ylabel(ylabel, color=_SECONDARY_INK)
    ax.grid(color=_GRID, linewidth=0.5)
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color(_AXIS)
    ax.tick_params(color=_AXIS, labelcolor=_SECONDARY_INK)


def _add_legend(fig: Figure, *, ncols: int, axes: Axes | None = None) -> None:
    # Below the plot, outside the axes, so it can never cover a line or a label. With ``axes``
    # only that panel's entries are listed; otherwise every panel's.
    handles = axes.get_legend_handles_labels() if axes is not None else ()
    fig.legend(
        *handles,
        loc="outside lower center",
        ncols=ncols,
        frameon=False,
        labelcolor=_SECONDARY_INK,
    )


def _save_png(fig: Figure, output: Path) -> Path:
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, format="png", dpi=_DPI)
    return output
