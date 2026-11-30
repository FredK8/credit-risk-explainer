"""Global SHAP diagnostics: importance, directions, tail checks and how features share credit.

Plain functions over a SHAP matrix and the model inputs it explains (index SK_ID_CURR); every
result is JSON-ready for reports/metrics.json["shap"].
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import lightgbm as lgb
import numpy as np
import pandas as pd

from credit_risk.explain import (
    LOWERS_RISK,
    RAISES_RISK,
    ShapExplainer,
    expit,
    require_aligned,
)
from credit_risk.features import AFFORDABILITY_RATIOS, DAYS_EMPLOYED, PLACEHOLDER_FLAG

# Below this |Spearman rho| between a feature and its SHAP values, it is called non-monotonic.
MONOTONIC_RHO = 0.3
# Rows at or above this quantile of a feature form its tail, checked for a reversed trend.
TAIL_QUANTILE = 0.9
# Rows a category needs to count in a direction, as LightGBM's min_data_per_group.
MIN_CATEGORY_ROWS = 100

# Features that share credit for "not working" (D-02) and for affordability (D-04).
EMPLOYMENT_GROUP: tuple[str, ...] = (DAYS_EMPLOYED, PLACEHOLDER_FLAG)
AFFORDABILITY_GROUP: tuple[str, ...] = (
    *(ratio.name for ratio in AFFORDABILITY_RATIOS),
    "AMT_CREDIT",
    "AMT_ANNUITY",
    "AMT_INCOME_TOTAL",
    "AMT_GOODS_PRICE",  # moves almost one-for-one with AMT_CREDIT
)
# Two raw amounts the trees can combine into the share of the goods price that is financed.
CREDIT_GOODS_PAIR: tuple[str, ...] = ("AMT_CREDIT", "AMT_GOODS_PRICE")
# Features whose top values get negative SHAP although rho > 0, and the feature splitting them.
TAIL_CHECK_FEATURES: tuple[str, ...] = ("DAYS_BIRTH", "AMT_ANNUITY")
TAIL_CHECK_BY = "EXT_SOURCE_2"
TERCILE_LABELS: tuple[str, ...] = ("T1 low", "T2", "T3 high")


def global_importance(values: pd.DataFrame) -> pd.Series:
    """Mean |SHAP| of each feature over the rows, largest first (ties by feature code)."""
    mean_abs = values.abs().mean()
    order = sorted(mean_abs.index, key=lambda f: (-mean_abs[f], str(f)))
    return mean_abs[order]


def describe_direction(
    feature: str,
    values: pd.Series,
    shap_values: pd.Series,
    *,
    monotonic_rho: float = MONOTONIC_RHO,
    tail_quantile: float = TAIL_QUANTILE,
    min_category_rows: int = MIN_CATEGORY_ROWS,
) -> dict[str, Any]:
    """How a feature's SHAP value moves with its value, JSON-ready, with a ``text`` for factors.md.

    - Numeric: Spearman rho between value and SHAP on the rows where the value is present.
      |rho| >= ``monotonic_rho`` gives "higher -> raises/lowers risk", below it
      "non-monotonic". A trend whose top values turn back, i.e. the rows at or above the
      ``tail_quantile`` of the feature have a mean SHAP of the opposite sign to rho, is
      "non-monotonic at the tail": rho is dominated by the bulk of the rows, so "higher ->"
      would be wrong exactly for the applicants with the highest values. DAYS_* columns get a
      note, because their values are negative days before the application, so a higher value
      is a more recent date.
    - Categorical: the categories with the highest and the lowest mean SHAP among those with
      at least ``min_category_rows`` rows.
    """
    require_aligned(shap_values, values)
    if isinstance(values.dtype, pd.CategoricalDtype):
        return _categorical_direction(values, shap_values, min_category_rows)
    present = values.notna()
    x, shap_present = values[present], shap_values[present]
    rho = float(x.corr(shap_present, method="spearman"))
    if np.isnan(rho):
        return {"kind": "numeric", "rho": None, "text": "no variation on these rows"}
    tail_mean = float(shap_present[x >= x.quantile(tail_quantile)].mean())
    tail_reversal = abs(rho) >= monotonic_rho and np.sign(tail_mean) == -np.sign(rho)
    if abs(rho) < monotonic_rho:
        text = f"non-monotonic (rho = {rho:+.2f})"
    elif tail_reversal:
        text = f"non-monotonic at the tail (rho = {rho:+.2f})"
    else:
        text = f"higher -> {RAISES_RISK if rho > 0 else LOWERS_RISK} (rho = {rho:+.2f})"
    if feature.startswith("DAYS_"):
        text += " (negative days, higher = more recent)"
    return {
        "kind": "numeric",
        "rho": rho,
        "top_decile_mean_shap": tail_mean,
        "tail_reversal": bool(tail_reversal),
        "monotonic": abs(rho) >= monotonic_rho and not tail_reversal,
        "text": text,
    }


def _categorical_direction(
    values: pd.Series, shap_values: pd.Series, min_category_rows: int
) -> dict[str, Any]:
    grouped = shap_values.groupby(values.astype(object), dropna=True).agg(["mean", "size"])
    frequent = grouped.loc[grouped["size"] >= min_category_rows, "mean"]
    if len(frequent) < 2:
        return {
            "kind": "categorical",
            "text": f"by category: fewer than two categories with >={min_category_rows} rows",
        }
    # Ties by category name, so the choice is reproducible.
    ordered = sorted(frequent.index, key=lambda c: (-frequent[c], str(c)))
    highest, lowest = ordered[0], ordered[-1]
    return {
        "kind": "categorical",
        "highest": {"category": str(highest), "mean_shap": float(frequent[highest])},
        "lowest": {"category": str(lowest), "mean_shap": float(frequent[lowest])},
        "text": (
            f"by category: highest risk '{highest}' (mean SHAP {frequent[highest]:+.2f}), "
            f"lowest '{lowest}' ({frequent[lowest]:+.2f})"
        ),
    }


def credit_split(values: pd.DataFrame, features: Sequence[str]) -> dict[str, Any]:
    """How the given features share credit on these rows, JSON-ready.

    For each feature: mean SHAP (signed: the net push), mean |SHAP| (how much it moves PDs) and
    its share of the group's total mean |SHAP|. Features the model does not have are skipped.

    For the group: the sum of the features' mean |SHAP| and the mean |sum of their SHAP| per
    row. When the second is much smaller, the features push in opposite directions on the
    same rows and partly cancel: each looks important alone, their joint effect is smaller.
    """
    present = [feature for feature in features if feature in values.columns]
    mean_abs = values[present].abs().mean()
    total = float(mean_abs.sum())
    return {
        "n_rows": len(values),
        "features": {
            feature: {
                "mean_shap": float(values[feature].mean()),
                "mean_abs_shap": float(mean_abs[feature]),
                "share_of_group": float(mean_abs[feature] / total) if total > 0 else None,
            }
            for feature in present
        },
        "group": {
            "sum_of_mean_abs_shap": total,
            "mean_abs_of_summed_shap": float(values[present].sum(axis=1).abs().mean()),
        },
    }


def shap_rho(values: pd.DataFrame, pair: Sequence[str]) -> float | None:
    """Spearman rho between the SHAP values of two features over the rows (None if one is
    missing from the model). Strongly negative: when one pushes the PD up, the other pulls it
    down."""
    first, second = pair
    if first not in values.columns or second not in values.columns:
        return None
    return float(values[first].corr(values[second], method="spearman"))


def split_usage(
    booster: lgb.LGBMClassifier, features: Sequence[str]
) -> dict[str, dict[str, float]]:
    """How often the trees split on each feature and the total gain of those splits."""
    names = [str(name) for name in booster.booster_.feature_name()]
    splits = booster.booster_.feature_importance(importance_type="split")
    gains = booster.booster_.feature_importance(importance_type="gain")
    usage = {name: (int(s), float(g)) for name, s, g in zip(names, splits, gains, strict=True)}
    return {
        feature: {"splits": usage[feature][0], "gain": usage[feature][1]}
        for feature in features
        if feature in usage
    }


def decile_profile(
    values: pd.Series,
    shap_values: pd.Series,
    labels: pd.Series | None = None,
    *,
    n_bins: int = 10,
) -> list[dict[str, float | int]]:
    """Row count, value range and mean SHAP per quantile bin of a numeric feature, lowest values
    first, JSON-ready; with ``labels`` (0/1, same index) also the observed default rate.

    Missing values are left out. Repeated values can merge bins (``pd.qcut`` with
    ``duplicates="drop"``), so there can be fewer than ``n_bins``.
    """
    require_aligned(shap_values, values)
    if labels is not None and not labels.index.equals(values.index):
        raise ValueError("labels and feature values have different index labels or order")
    present = values.notna()
    frame = pd.DataFrame(
        {
            "bin": pd.qcut(values[present], n_bins, labels=False, duplicates="drop") + 1,
            "value": values[present],
            "shap": shap_values[present],
        }
    )
    if labels is not None:
        frame["label"] = labels[present]
    profile = []
    for number, rows in frame.groupby("bin", sort=True):
        entry: dict[str, float | int] = {
            "bin": int(number),
            "n_rows": len(rows),
            "value_min": float(rows["value"].min()),
            "value_max": float(rows["value"].max()),
            "mean_shap": float(rows["shap"].mean()),
            "share_negative_shap": float((rows["shap"] < 0).mean()),
        }
        if labels is not None:
            entry["default_rate"] = float(rows["label"].mean())
        profile.append(entry)
    return profile


def tail_by_tercile(
    values: pd.Series,
    shap_values: pd.Series,
    by: pd.Series,
    *,
    tail_quantile: float = TAIL_QUANTILE,
) -> dict[str, dict[str, float | int]]:
    """Mean SHAP of a feature on its tail rows (value at or above ``tail_quantile``), split by
    the terciles of another feature ``by``, JSON-ready.

    The terciles are cut on all rows, not on the tail only, so "T1 low" means a low value of
    ``by`` among all applicants; rows where ``by`` is missing form their own group.
    """
    require_aligned(shap_values, values)
    if not by.index.equals(values.index):
        raise ValueError(f"{by.name} and feature values have different index labels or order")
    groups = pd.Series("missing", index=by.index, dtype=object)
    present = by.notna()
    groups.loc[present] = pd.qcut(by[present], 3, labels=list(TERCILE_LABELS)).astype(str)
    tail = values >= values.dropna().quantile(tail_quantile)  # NaN >= q is False
    grouped = shap_values[tail].groupby(groups[tail], sort=True).agg(["size", "mean"])
    return {
        str(group): {"n_rows": int(row["size"]), "mean_shap": float(row["mean"])}
        for group, row in grouped.iterrows()
    }


def shift_tail(
    explainer: ShapExplainer,
    inputs: pd.DataFrame,
    feature: str,
    *,
    tail_quantile: float = TAIL_QUANTILE,
) -> dict[str, float | int]:
    """What the model does when only ``feature`` changes, JSON-ready: the tail rows (value at
    or above ``tail_quantile``) get the median value of the decile just below the tail, all
    other inputs unchanged.

    SHAP shares credit among correlated features, so a negative SHAP on the tail could be an
    artefact of that sharing. A PD that rises when the tail is moved down shows that the model
    function itself treats the top values as less risky than the ones just below.
    """
    x = inputs[feature]
    present = x.dropna()
    top_edge = present.quantile(tail_quantile)
    below = (x >= present.quantile(tail_quantile - 0.1)) & (x < top_edge)
    tail = x >= top_edge
    moved = inputs.loc[tail].assign(**{feature: float(x[below].median())})
    before = explainer.log_odds(inputs.loc[tail])
    after = explainer.log_odds(moved)
    return {
        "n_rows": int(tail.sum()),
        "mean_log_odds_change": float(np.mean(after - before)),
        "share_of_rows_pd_rises": float(np.mean(after > before)),
        "mean_pd_before": float(np.mean(expit(before))),
        "mean_pd_after": float(np.mean(expit(after))),
    }


def tail_check(
    explainer: ShapExplainer,
    inputs: pd.DataFrame,
    values: pd.DataFrame,
    labels: pd.Series,
    feature: str,
    *,
    by: str = TAIL_CHECK_BY,
) -> dict[str, Any]:
    """Deciles, the tail by terciles of ``by`` and the shift check for one numeric feature."""
    require_aligned(values, inputs)
    return {
        "deciles": decile_profile(inputs[feature], values[feature], labels),
        f"tail_by_{by}_tercile": tail_by_tercile(inputs[feature], values[feature], inputs[by]),
        "tail_moved_to_decile_9_median": shift_tail(explainer, inputs, feature),
    }


def tail_checks_entry(
    explainer: ShapExplainer, inputs: pd.DataFrame, values: pd.DataFrame, labels: pd.Series
) -> dict[str, Any]:
    """The tail check of every TAIL_CHECK_FEATURES feature the model has, for metrics.json."""
    checks = {
        feature: tail_check(explainer, inputs, values, labels, feature)
        for feature in TAIL_CHECK_FEATURES
        if feature in values.columns
    }
    return {
        "rows": "split.valid",
        "tail": f"value at or above the {TAIL_QUANTILE} quantile of the feature",
        "by": TAIL_CHECK_BY,
        **checks,
    }


def credit_split_entry(
    booster: lgb.LGBMClassifier,
    inputs: pd.DataFrame,
    values: pd.DataFrame,
    importance: pd.Series,
) -> dict[str, Any]:
    """How the employment and affordability features share credit, for metrics.json: tree
    usage, the credit split and each feature's rank in ``importance``."""
    placeholder = inputs[PLACEHOLDER_FLAG] == 1
    ranks = {f: rank for rank, f in enumerate(importance.index, start=1)}
    return {
        "days_employed_vs_flag": {
            "booster": split_usage(booster, EMPLOYMENT_GROUP),
            "placeholder_rows": credit_split(values[placeholder], EMPLOYMENT_GROUP),
            "other_rows": credit_split(values[~placeholder], EMPLOYMENT_GROUP),
            "rank": {f: ranks[f] for f in EMPLOYMENT_GROUP if f in ranks},
        },
        "ratios_vs_amounts": {
            "booster": split_usage(booster, AFFORDABILITY_GROUP),
            "all_rows": credit_split(values, AFFORDABILITY_GROUP),
            "rank": {f: ranks[f] for f in AFFORDABILITY_GROUP if f in ranks},
        },
        "credit_vs_goods_price": {
            "booster": split_usage(booster, CREDIT_GOODS_PAIR),
            "all_rows": credit_split(values, CREDIT_GOODS_PAIR),
            "rank": {f: ranks[f] for f in CREDIT_GOODS_PAIR if f in ranks},
            "shap_spearman_rho": shap_rho(values, CREDIT_GOODS_PAIR),
        },
    }
