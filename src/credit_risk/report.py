"""SHAP report of the D-14 model on valid: figures, docs/factors.md and metrics.json["shap"].

Plots with an applicant's feature values stay in the gitignored reports/figures/private/ (D-17).
Usage: ``uv run python -m credit_risk.explain`` (or ``-m credit_risk.report``).
"""

from __future__ import annotations

import json
import re
import warnings
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import shap
from sklearn.pipeline import Pipeline

from credit_risk.data import APPLICATION_TRAIN, PROJECT_ROOT, DataPaths, ParquetStore
from credit_risk.diagnostics import (
    MIN_CATEGORY_ROWS,
    MONOTONIC_RHO,
    TAIL_CHECK_FEATURES,
    TAIL_QUANTILE,
    credit_split_entry,
    describe_direction,
    global_importance,
    tail_checks_entry,
)
from credit_risk.evaluate import FIGURES_DIR, METRICS_PATH, update_metrics_json
from credit_risk.explain import (
    DESCRIPTIONS_FILE,
    FeatureNames,
    ShapExplainer,
    additivity_error,
    check_reported_model,
    expit,
    require_aligned,
)
from credit_risk.split import SplitStore, select_rows
from credit_risk.train import LIGHTGBM, MODELS_DIR, SEED, ModelStore, features_and_target

SUMMARY_TOP = 15  # features in the beeswarm
FACTORS_MD_TOP = 10  # features in docs/factors.md
WATERFALL_MAX_DISPLAY = 10  # features drawn in a waterfall; the rest are summed in one bar

FACTORS_MD = PROJECT_ROOT / "docs" / "factors.md"
PRIVATE_FIGURES_DIR = FIGURES_DIR / "private"  # gitignored (D-17)
INTERPRETATION_HEADER = "Economic interpretation"


@dataclass(frozen=True)
class WaterfallTarget:
    """Which valid applicant a waterfall shows: the one whose PD is closest to a target, given
    either as a quantile of the valid PDs or as a PD level."""

    label: str
    title: str
    pd_quantile: float | None = None
    pd_level: float | None = None

    def __post_init__(self) -> None:
        if (self.pd_quantile is None) == (self.pd_level is None):
            raise ValueError("give exactly one of pd_quantile and pd_level")


# Near the 1st and 99th percentiles rather than the extremes, which are often unusual rows.
WATERFALL_TARGETS: tuple[WaterfallTarget, ...] = (
    WaterfallTarget("low", "Clearly low risk (PD near the 1st percentile)", pd_quantile=0.01),
    WaterfallTarget("pd010", "PD near 0.10", pd_level=0.10),
    WaterfallTarget("high", "Clearly high risk (PD near the 99th percentile)", pd_quantile=0.99),
)


def pick_waterfall_applicants(
    pd_by_id: pd.Series, targets: Sequence[WaterfallTarget] = WATERFALL_TARGETS
) -> dict[str, dict[str, float | int]]:
    """For each target, the applicant (index = SK_ID_CURR) whose PD is closest to it; ties go
    to the smallest SK_ID_CURR. Returns label -> {sk_id, pd, target_pd}."""
    if pd_by_id.empty:
        raise ValueError("pd_by_id is empty")
    ids = pd_by_id.index.to_numpy()
    proba = pd_by_id.to_numpy(dtype=float)
    picked: dict[str, dict[str, float | int]] = {}
    for target in targets:
        level = (
            float(np.quantile(proba, target.pd_quantile))
            if target.pd_quantile is not None
            else float(target.pd_level)  # type: ignore[arg-type]
        )
        # lexsort sorts by the last key first: distance to the target, then the id.
        best = np.lexsort((ids, np.abs(proba - level)))[0]
        picked[target.label] = {
            "sk_id": int(ids[best]),
            "pd": float(proba[best]),
            "target_pd": level,
        }
    return picked


def plot_beeswarm(
    values: pd.DataFrame,
    inputs: pd.DataFrame,
    path: str | Path,
    *,
    max_display: int = SUMMARY_TOP,
    seed: int = SEED,
) -> Path:
    """Write a SHAP beeswarm of the ``max_display`` features with the largest mean |SHAP| to
    ``path`` (PNG) and return the path. Nothing is shown.

    Points are coloured by feature value. Categorical features are passed as missing values,
    which shap draws in grey: their integer codes have no order, so colouring them would mislead.
    """
    output = _png_path(path)
    require_aligned(values, inputs)
    data = inputs.copy()
    for column in data.columns:
        if isinstance(data[column].dtype, pd.CategoricalDtype):
            data[column] = np.nan
    explanation = shap.Explanation(
        values=values.to_numpy(),
        base_values=np.zeros(len(values)),  # not drawn by a beeswarm
        data=data.to_numpy(dtype=float),
        feature_names=[str(c) for c in values.columns],
    )
    # shap jitters the points with NumPy's global RNG: seed it, then give the caller's state back.
    state = np.random.get_state()
    np.random.seed(seed)
    try:
        with warnings.catch_warnings():
            # The all-NaN categorical columns warn in shap's colour scale; they are drawn grey.
            warnings.filterwarnings("ignore", message="All-NaN slice", category=RuntimeWarning)
            return _draw_and_save(
                lambda: shap.plots.beeswarm(
                    explanation,
                    max_display=max_display,
                    group_remaining_features=False,
                    show=False,
                ),
                output,
                title=(
                    f"SHAP on valid (n = {len(values):,}): top {max_display} by mean |SHAP|\n"
                    "grey: missing value or categorical feature"
                ),
                xlabel="SHAP value (log-odds of default)",
            )
    finally:
        np.random.set_state(state)


def plot_waterfall(
    shap_row: pd.Series,
    input_row: pd.Series,
    base_value: float,
    path: str | Path,
    *,
    title: str,
    show_values: bool,
    max_display: int = WATERFALL_MAX_DISPLAY,
) -> Path:
    """Write one applicant's SHAP waterfall to ``path`` (PNG) and return the path.

    From the base value E[f(X)] the bars add each feature's SHAP value up to f(x), the
    applicant's log-odds; the title also gives PD = expit(f(x)). With ``show_values=False`` the
    feature values are left out (D-17: those plots are the ones that may be published).
    """
    output = _png_path(path)
    require_aligned(shap_row, input_row)
    log_odds = base_value + float(shap_row.sum())
    data = (
        np.array(["missing" if pd.isna(v) else v for v in input_row.tolist()], dtype=object)
        if show_values
        else None
    )
    explanation = shap.Explanation(
        values=shap_row.to_numpy(dtype=float),
        base_values=base_value,
        data=data,
        feature_names=[str(f) for f in shap_row.index],
    )
    pd_value = float(expit(log_odds))
    return _draw_and_save(
        lambda: shap.plots.waterfall(explanation, max_display=max_display, show=False),
        output,
        title=f"{title}\nf(x) = {log_odds:+.3f} log-odds, PD = expit(f(x)) = {pd_value:.3f}",
        xlabel=None,
    )


def write_factors_md(entries: Sequence[Mapping[str, Any]], path: Path, *, n_rows: int) -> Path:
    """Write the global top factors to ``path`` as a Markdown table and return the path.

    ``entries``: one mapping per feature, in rank order, with feature, name, mean_abs_shap and
    direction_text. The "Economic interpretation" column is filled in by hand: text already
    written there for a feature that is still listed is kept, so a rerun never erases it.
    """
    kept = _read_interpretations(path)
    lines = [
        "# Global factors",
        "",
        f"Top {len(entries)} features of the D-14 model (LightGBM with the D-04 ratios, "
        f"uncalibrated per D-15) by mean |SHAP| in log-odds over the {n_rows:,} valid applicants "
        "(D-05).",
        "Generated by `uv run python -m credit_risk.explain`; every column except "
        f'"{INTERPRETATION_HEADER}" is rewritten on each run.',
        "",
        "Direction: for a numeric feature, the Spearman rho between its value and its SHAP value "
        f"on valid (missing values left out); |rho| < {MONOTONIC_RHO} is called non-monotonic. "
        "A trend whose top decile (values at or above the "
        f"{TAIL_QUANTILE:.0%} quantile) has a mean SHAP of the opposite sign to rho is called "
        '"non-monotonic at the tail". '
        "For a categorical feature, the categories with the highest and lowest mean SHAP among "
        f"those with at least {MIN_CATEGORY_ROWS} valid rows.",
        "",
        f"| Rank | Feature | Description | Mean abs SHAP | Direction | {INTERPRETATION_HEADER} |",
        "| ---: | --- | --- | ---: | --- | --- |",
    ]
    for rank, entry in enumerate(entries, start=1):
        feature = str(entry["feature"])
        cells = (
            str(rank),
            f"`{feature}`",
            _md_cell(str(entry["name"])),
            f"{float(entry['mean_abs_shap']):.4f}",
            _md_cell(str(entry["direction_text"])),
            kept.get(feature, ""),
        )
        lines.append("| " + " | ".join(cells) + " |")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def _read_interpretations(path: Path) -> dict[str, str]:
    """feature -> the non-empty interpretation cell of an existing factors.md (else empty)."""
    if not path.is_file():
        return {}
    kept: dict[str, str] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        # A table row: | rank | `FEATURE` | ... | interpretation |; escaped pipes are not splits.
        cells = [c.strip() for c in re.split(r"(?<!\\)\|", line.strip())[1:-1]]
        if len(cells) == 6 and cells[1].startswith("`") and cells[5]:
            kept[cells[1].strip("`")] = cells[5]
    return kept


def _md_cell(text: str) -> str:
    return text.replace("|", "\\|")


def _png_path(path: str | Path) -> Path:
    output = Path(path)
    if output.suffix.lower() != ".png":
        raise ValueError(
            f"figures are saved as PNG, so the path must end in .png, got {output.name!r}"
        )
    return output


def _draw_and_save(draw: Any, output: Path, *, title: str, xlabel: str | None) -> Path:
    # pyplot is imported here, so that importing this module does not pick a GUI backend.
    import matplotlib.pyplot as plt

    # shap draws on pyplot's current figure (waterfall takes no ax): open a fresh one, always close.
    plt.figure()
    try:
        draw()
        fig = plt.gcf()
        ax = fig.axes[0]
        ax.set_title(title, loc="left")
        if xlabel is not None:
            ax.set_xlabel(xlabel)
        output.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(output, format="png", dpi=150, bbox_inches="tight")
    finally:
        plt.close("all")
    return output


def load_checked_model(
    paths: DataPaths,
) -> tuple[Pipeline, pd.DataFrame, pd.Series, dict[str, float]]:
    """The saved D-14 model, the valid features and labels, and the check that the model's
    valid Gini equals the one in metrics.json."""
    model = ModelStore(MODELS_DIR).load(LIGHTGBM.name)
    application = ParquetStore(paths.processed_dir).load(APPLICATION_TRAIN)
    split = SplitStore(paths.processed_dir).load()
    x_valid, y_valid = features_and_target(select_rows(application, split.valid))
    metrics = json.loads(METRICS_PATH.read_text(encoding="utf-8"))
    gini_check = check_reported_model(model, x_valid, y_valid, metrics)
    return model, x_valid, y_valid, gini_check


def write_top_factors(
    names: FeatureNames,
    importance: pd.Series,
    directions: Mapping[str, Mapping[str, Any]],
    *,
    n_rows: int,
) -> Path:
    """docs/factors.md for the features in ``directions``, in the order of ``importance``."""
    entries = [
        {
            "feature": f,
            "name": names.name(f),
            "mean_abs_shap": importance[f],
            "direction_text": directions[f]["text"],
        }
        for f in importance.index
        if f in directions
    ]
    return write_factors_md(entries, FACTORS_MD, n_rows=n_rows)


def write_figures(
    values: pd.DataFrame,
    inputs: pd.DataFrame,
    base_value: float,
    waterfalls: Mapping[str, Mapping[str, float | int]],
) -> list[Path]:
    """The beeswarm and, for every waterfall target, a private and a published waterfall."""
    figures = [plot_beeswarm(values, inputs, FIGURES_DIR / "shap_summary.png")]
    for target in WATERFALL_TARGETS:
        sk_id = waterfalls[target.label]["sk_id"]
        for folder, show_values in ((PRIVATE_FIGURES_DIR, True), (FIGURES_DIR, False)):
            figures.append(
                plot_waterfall(
                    values.loc[sk_id],
                    inputs.loc[sk_id],
                    base_value,
                    folder / f"shap_waterfall_{target.label}.png",
                    title=target.title,
                    show_values=show_values,
                )
            )
    return figures


def shap_section(
    explainer: ShapExplainer,
    names: FeatureNames,
    inputs: pd.DataFrame,
    values: pd.DataFrame,
    base_value: float,
    *,
    labels: pd.Series,
    importance: pd.Series,
    directions: Mapping[str, Any],
    waterfalls: Mapping[str, Any],
    gini_check: Mapping[str, float],
) -> dict[str, Any]:
    """metrics.json["shap"]: the explainer settings, the global factors and every diagnostic."""
    return {
        "model": {
            "name": LIGHTGBM.name,
            "decision": "D-14",
            "calibration": "none (D-15)",
            "artifact": f"models/{LIGHTGBM.name}.joblib (D-16)",
        },
        "explainer": {
            "library": f"shap {shap.__version__}",
            "algorithm": "TreeExplainer, feature_perturbation=tree_path_dependent",
            "output": "raw: log-odds of default",
            "background": "none drawn: tree cover counts of the bagged train_roles.fit rows",
        },
        "rows": {"explained": "split.valid", "n_rows": len(values)},
        "n_features": int(values.shape[1]),
        "base_value": base_value,
        "expit_base_value": float(expit(base_value)),
        "additivity_max_abs_error": additivity_error(
            values, base_value, explainer.log_odds(inputs)
        ),
        "valid_gini_check": dict(gini_check),
        "global_top": [
            {"rank": rank, "feature": f, "mean_abs_shap": float(importance[f])}
            for rank, f in enumerate(importance.index[:SUMMARY_TOP], start=1)
        ],
        "factors_md_directions": dict(directions),
        "tail_checks": tail_checks_entry(explainer, inputs, values, labels),
        "credit_split": credit_split_entry(explainer.booster, inputs, values, importance),
        "waterfalls": {
            "rule": (
                "valid applicant with PD closest to the target; ties to the smallest SK_ID_CURR"
            ),
            **waterfalls,
        },
        "undescribed_features": names.undescribed(explainer.feature_names),
    }


def main() -> None:
    """Explain the saved D-14 model on valid; write the figures, factors.md and
    metrics.json["shap"]. Prints aggregates only (no feature values of any applicant)."""
    import matplotlib

    matplotlib.use("Agg")  # files only, no windows
    paths = DataPaths.default()
    model, x_valid, y_valid, gini_check = load_checked_model(paths)
    names = FeatureNames.from_csv(paths.raw_dir / DESCRIPTIONS_FILE)
    explainer = ShapExplainer(model, names)
    inputs = explainer.model_inputs(x_valid)
    values, base_value = explainer.shap_values(inputs)
    importance = global_importance(values)
    directions = {
        f: describe_direction(f, inputs[f], values[f]) for f in importance.index[:FACTORS_MD_TOP]
    }
    factors_md = write_top_factors(names, importance, directions, n_rows=len(values))
    waterfalls = pick_waterfall_applicants(
        pd.Series(explainer.predict_pd(inputs), index=inputs.index)
    )
    figures = write_figures(values, inputs, base_value, waterfalls)
    section = shap_section(
        explainer,
        names,
        inputs,
        values,
        base_value,
        labels=y_valid,
        importance=importance,
        directions=directions,
        waterfalls=waterfalls,
        gini_check=gini_check,
    )
    update_metrics_json(METRICS_PATH, {"shap": section})
    _print_report(section, factors_md, figures)


def _print_tail_checks(checks: Mapping[str, Any]) -> None:
    by = checks["by"]
    for feature in TAIL_CHECK_FEATURES:
        if feature not in checks:
            continue
        check = checks[feature]
        print(
            f"tail check {feature}: bin, rows, value range, mean SHAP, share SHAP < 0, default rate"
        )
        for b in check["deciles"]:
            print(
                f"  {b['bin']:>2} {b['n_rows']:>6,} "
                f"[{b['value_min']:>11,.1f}, {b['value_max']:>11,.1f}] "
                f"{b['mean_shap']:+.4f} {b['share_negative_shap']:.3f} {b['default_rate']:.4f}"
            )
        tercile = ", ".join(
            f"{group} {g['mean_shap']:+.4f} (n = {g['n_rows']:,})"
            for group, g in check[f"tail_by_{by}_tercile"].items()
        )
        print(f"  top decile, mean SHAP by {by} tercile: {tercile}")
        shift = check["tail_moved_to_decile_9_median"]
        print(
            "  top decile moved to the decile-9 median: log-odds "
            f"{shift['mean_log_odds_change']:+.4f}, "
            f"PD rises on {shift['share_of_rows_pd_rises']:.1%} of rows, mean PD "
            f"{shift['mean_pd_before']:.4f} -> {shift['mean_pd_after']:.4f}"
        )


def _print_credit_split(section: Mapping[str, Any]) -> None:
    for name, part in section["credit_split"].items():
        print(
            f"{name}: ranks of {section['n_features']}: {part['rank']}; booster {part['booster']}"
        )
        if "shap_spearman_rho" in part:
            print(
                "  Spearman rho between the two features' SHAP values: "
                f"{part['shap_spearman_rho']:+.3f}"
            )
        for rows_name in ("placeholder_rows", "other_rows", "all_rows"):
            if rows_name not in part:
                continue
            rows = part[rows_name]
            group = rows["group"]
            print(
                f"  {rows_name} (n = {rows['n_rows']:,}): sum of mean|.| "
                f"{group['sum_of_mean_abs_shap']:.4f}, "
                f"mean|sum| {group['mean_abs_of_summed_shap']:.4f}"
            )
            for feature, numbers in rows["features"].items():
                print(
                    f"    {feature:<30} mean {numbers['mean_shap']:+.4f}  "
                    f"mean|.| {numbers['mean_abs_shap']:.4f}  "
                    f"share {numbers['share_of_group']:.3f}"
                )


def _print_report(section: Mapping[str, Any], factors_md: Path, figures: Sequence[Path]) -> None:
    print(f"valid rows explained: {section['rows']['n_rows']:,}")
    print(
        f"base value {section['base_value']:+.4f} log-odds "
        f"(expit {section['expit_base_value']:.4f}); "
        f"additivity max error {section['additivity_max_abs_error']:.2e}"
    )
    check = section["valid_gini_check"]
    print(
        f"valid Gini of the saved model {check['model']:.6f} = "
        f"metrics.json {check['metrics_json']:.6f}"
    )
    print(f"top {SUMMARY_TOP} by mean |SHAP|:")
    for entry in section["global_top"]:
        print(f"  {entry['rank']:>2} {entry['feature']:<32} {entry['mean_abs_shap']:.4f}")
    print("factors.md directions:")
    for feature, direction in section["factors_md_directions"].items():
        print(f"  {feature:<32} {direction['text']}")
    _print_tail_checks(section["tail_checks"])
    _print_credit_split(section)
    for target in WATERFALL_TARGETS:
        picked = section["waterfalls"][target.label]
        print(
            f"waterfall {target.label}: target PD {picked['target_pd']:.4f}, PD {picked['pd']:.4f}"
        )
    print(f"undescribed features: {section['undescribed_features']}")
    print(f"metrics -> {METRICS_PATH.relative_to(PROJECT_ROOT)} ['shap']")
    print(f"factors -> {factors_md.relative_to(PROJECT_ROOT)}")
    for figure in figures:
        print(f"figure  -> {figure.relative_to(PROJECT_ROOT)}")


if __name__ == "__main__":
    main()
