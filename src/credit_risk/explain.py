"""SHAP explanations of a credit decision: the factors behind a predicted PD.

Model: the fitted Pipeline(preprocess, LightGBM) that credit_risk.train saves to ``models/``
(D-16): LightGBM with the D-04 ratios (D-14), uncalibrated (D-15). No feature is named in the
explanation code: the features come from the fitted pipeline, so the module works unchanged
on whatever pipeline train.py produces, also after Stage 3 adds bureau features.

SHAP: ``shap.TreeExplainer`` with ``feature_perturbation="tree_path_dependent"`` (no
background data) on the model's raw output, the log-odds of default. For every row,
``sum(SHAP) + base value = log-odds``, and PD = expit(log-odds). shap does not check this for
LightGBM, so ``ShapExplainer.shap_values`` does, against the model's own predict_proba.

Rows used:

- background: none is drawn. Path-dependent Tree SHAP weights each branch by the cover counts
  LightGBM stored while growing the tree, i.e. the bagged D-11 fit rows of that tree, so the
  base value is about the mean log-odds on the fit rows (its expit is not the mean PD, because
  expit is not linear);
- explained rows (``main``): the D-05 valid part, for the global summary, factors.md, the
  D-13/D-14 checks and the waterfall plots. Train rows are not explained; test is not loaded.

Waterfall plots (D-17): the full versions, with one applicant's feature values, go to the
gitignored ``reports/figures/private/``; ``reports/figures/`` gets versions without values.

Usage: ``uv run python -m credit_risk.explain`` (after ``python -m credit_risk.train``) writes
``reports/figures/shap_summary.png``, the waterfall plots, ``docs/factors.md`` and the
``shap`` section of ``reports/metrics.json``. Its output feeds the explain_decision tool.
"""

from __future__ import annotations

import json
import re
import warnings
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from types import MappingProxyType
from typing import Any, Literal

import lightgbm as lgb
import numpy as np
import numpy.typing as npt
import pandas as pd
import shap
from sklearn.pipeline import Pipeline

from credit_risk.data import (
    APPLICATION_TRAIN,
    ID_COLUMN,
    PROJECT_ROOT,
    DataPaths,
    ParquetStore,
)
from credit_risk.evaluate import FIGURES_DIR, METRICS_PATH, gini, update_metrics_json
from credit_risk.features import (
    AFFORDABILITY_RATIOS,
    DAYS_EMPLOYED,
    DESCRIPTION_NOTES,
    DESCRIPTION_OVERRIDES,
    ENGINEERED_DESCRIPTIONS,
    PLACEHOLDER_FLAG,
)
from credit_risk.split import SplitStore, select_rows
from credit_risk.train import LIGHTGBM, MODELS_DIR, SEED, ModelStore, features_and_target

Direction = Literal["raises risk", "lowers risk"]
RAISES_RISK: Direction = "raises risk"
LOWERS_RISK: Direction = "lowers risk"
# A factor's value as the model saw it: a number, a category, or None for a missing value.
FeatureValue = float | str | None

TOP_FACTORS = 5  # factors per applicant, as the explain_decision tool will return them
SUMMARY_TOP = 15  # features in the beeswarm
FACTORS_MD_TOP = 10  # features in docs/factors.md
WATERFALL_MAX_DISPLAY = 10  # features drawn in a waterfall; the rest are summed in one bar
# Largest |sum(SHAP) + base - log-odds| accepted. Tree SHAP is exact, so any gap above
# rounding error means the explainer and the model disagree.
ADDITIVITY_TOLERANCE = 1e-6

# factors.md direction of a numeric feature: Spearman rho between its value and its SHAP value
# on valid; below this |rho| the feature is called non-monotonic (Andrew, Stage 4).
MONOTONIC_RHO = 0.3
# factors.md direction of a numeric feature with |rho| >= MONOTONIC_RHO: if the mean SHAP of the
# rows at or above this quantile of the feature has the opposite sign to rho, the top values
# reverse the trend and the feature is called "non-monotonic at the tail" (Andrew, Stage 4).
TAIL_QUANTILE = 0.9
# A category takes part in a categorical feature's direction only with this many valid rows
# (as LightGBM's min_data_per_group), so a rare category cannot be the headline.
MIN_CATEGORY_ROWS = 100

DESCRIPTIONS_FILE = "HomeCredit_columns_description.csv"
DESCRIPTIONS_TABLE = "application_{train|test}.csv"  # exact match: not previous_application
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
# D-13/D-14 checks: which features share credit for "not working" and for affordability.
EMPLOYMENT_GROUP: tuple[str, ...] = (DAYS_EMPLOYED, PLACEHOLDER_FLAG)
# AMT_GOODS_PRICE is in the group because it moves almost one-for-one with AMT_CREDIT.
AFFORDABILITY_GROUP: tuple[str, ...] = (
    *(ratio.name for ratio in AFFORDABILITY_RATIOS),
    "AMT_CREDIT",
    "AMT_ANNUITY",
    "AMT_INCOME_TOTAL",
    "AMT_GOODS_PRICE",
)
# Two raw amounts the trees can combine into "share of the goods price that is financed".
CREDIT_GOODS_PAIR: tuple[str, ...] = ("AMT_CREDIT", "AMT_GOODS_PRICE")
# Stage 4 check: features whose top values the beeswarm shows at negative SHAP although their
# rho is positive, and the feature whose terciles split that tail (metrics.json "tail_checks").
TAIL_CHECK_FEATURES: tuple[str, ...] = ("DAYS_BIRTH", "AMT_ANNUITY")
TAIL_CHECK_BY = "EXT_SOURCE_2"
TERCILE_LABELS: tuple[str, ...] = ("T1 low", "T2", "T3 high")


class AdditivityError(ValueError):
    """SHAP values plus the base value do not add up to the model's log-odds."""


@dataclass(frozen=True)
class Factor:
    """One reason behind a PD: a feature, its value and its SHAP value in log-odds.

    A group factor (see FeatureGroup) has the group code as ``feature``, no single ``value``,
    the sum of its members' SHAP values as ``shap_value`` and the members as their own factors.
    """

    feature: str
    name: str
    value: FeatureValue
    shap_value: float
    direction: Direction
    members: tuple[Factor, ...] = ()


@dataclass(frozen=True)
class FeatureGroup:
    """Features reported as one factor: their SHAP values are summed before the factors are
    ranked, and each member keeps its own SHAP value inside the group factor.

    Summing is exact for SHAP: the values are additive, so a group's sum is the joint
    contribution of its members and the total over all features does not change.
    """

    code: str
    name: str
    members: tuple[str, ...]

    def __post_init__(self) -> None:
        if not self.members:
            raise ValueError(f"group {self.code} has no members")
        if len(set(self.members)) != len(self.members):
            raise ValueError(f"group {self.code} lists a member twice")
        if self.code in self.members:
            raise ValueError(f"group code {self.code} is also one of its members")


# Andrew's choice (option (в), Stage 5): the six amounts and ratios move together (D-04, D-14:
# AMT_CREDIT and AMT_GOODS_PRICE often push in opposite directions), so an analyst gets one
# affordability factor instead of several partly cancelling ones.
AFFORDABILITY = FeatureGroup(
    code="AFFORDABILITY",
    name="Affordability: loan size relative to income and goods price",
    members=(
        "AMT_CREDIT",
        "AMT_GOODS_PRICE",
        "AMT_ANNUITY",
        "AMT_INCOME_TOTAL",
        "CREDIT_TO_INCOME",
        "ANNUITY_TO_INCOME",
    ),
)


@dataclass(frozen=True)
class ApplicantExplanation:
    """The PD of one applicant and the factors that moved it most.

    ``log_odds = base_value + the SHAP values of all features`` (not only of the factors).
    """

    sk_id: int
    pd: float
    log_odds: float
    base_value: float
    factors: tuple[Factor, ...]


@dataclass(frozen=True)
class FeatureNames:
    """Human-readable descriptions of the model's features, by feature code.

    Like TableSpec, the mapping is stored as a read-only copy and left out of the hash.
    """

    descriptions: Mapping[str, str] = field(hash=False)

    def __post_init__(self) -> None:
        object.__setattr__(self, "descriptions", MappingProxyType(dict(self.descriptions)))

    @classmethod
    def from_csv(
        cls,
        path: Path,
        engineered: Mapping[str, str] = ENGINEERED_DESCRIPTIONS,
        notes: Mapping[str, str] = DESCRIPTION_NOTES,
        overrides: Mapping[str, str] = DESCRIPTION_OVERRIDES,
    ) -> FeatureNames:
        """Kaggle descriptions of the application columns, with ``overrides`` replacing the
        Kaggle text of some columns, ``notes`` appended to the columns the pipeline changes,
        plus the ``engineered`` columns' descriptions."""
        table = pd.read_csv(path, usecols=["Table", "Row", "Description"])
        rows = table.loc[table["Table"] == DESCRIPTIONS_TABLE]
        codes = rows["Row"].astype(str).str.strip()
        if codes.duplicated().any():
            raise ValueError(f"{path.name}: repeated columns {sorted(codes[codes.duplicated()])}")
        # " ".join(text.split()) collapses the stray spaces and line breaks of the Kaggle file.
        kaggle = {
            code: " ".join(str(text).split()) for code, text in zip(codes, rows["Description"])
        }
        kaggle.update(overrides)
        for code, note in notes.items():
            if code in kaggle:
                kaggle[code] = f"{kaggle[code]}; {note}"
        return cls({**kaggle, **engineered})

    def name(self, feature: str) -> str:
        """The description of ``feature``, or its code when there is none."""
        return self.descriptions.get(feature, feature)

    def undescribed(self, features: Iterable[str]) -> list[str]:
        """The features without a description, in the given order."""
        return [feature for feature in features if feature not in self.descriptions]


class ShapExplainer:
    """Tree SHAP for a fitted ``Pipeline([("preprocess", ...), ("model", LGBMClassifier)])``,
    in log-odds. The TreeExplainer is built once; the applicants are passed to each call."""

    def __init__(
        self, model: Pipeline, names: FeatureNames, *, tolerance: float = ADDITIVITY_TOLERANCE
    ) -> None:
        booster = model.named_steps["model"]
        if not isinstance(booster, lgb.LGBMClassifier):
            raise TypeError(f"expected an LGBMClassifier step, got {type(booster).__name__}")
        self._preprocess = model.named_steps["preprocess"]
        self._booster = booster
        self._names = names
        self._tolerance = tolerance
        self._tree = shap.TreeExplainer(booster)

    @property
    def feature_names(self) -> list[str]:
        """The model's features, in the order the booster sees them."""
        return [str(name) for name in self._booster.feature_name_]

    @property
    def booster(self) -> lgb.LGBMClassifier:
        """The fitted LightGBM step."""
        return self._booster

    def model_inputs(self, features: pd.DataFrame) -> pd.DataFrame:
        """Raw application columns (index SK_ID_CURR) -> the frame the booster sees."""
        inputs: pd.DataFrame = self._preprocess.transform(features)
        return inputs

    def predict_pd(self, inputs: pd.DataFrame) -> npt.NDArray[np.float64]:
        """PD from the model inputs; the same numbers as the pipeline's predict_proba."""
        default_column = list(self._booster.classes_).index(1)
        # lightgbm types predict_proba as array or list; for a classifier it is a 2-D array.
        proba = np.asarray(self._booster.predict_proba(inputs), dtype=np.float64)
        column: npt.NDArray[np.float64] = proba[:, default_column]
        return column

    def log_odds(self, inputs: pd.DataFrame) -> npt.NDArray[np.float64]:
        """The model's log-odds of default: logit of its PD."""
        return logit(self.predict_pd(inputs))

    def shap_values(self, inputs: pd.DataFrame) -> tuple[pd.DataFrame, float]:
        """SHAP values (index and columns of ``inputs``) and the base value, in log-odds.

        Raises AdditivityError unless every row's SHAP values plus the base value equal the
        model's log-odds within the tolerance.
        """
        with warnings.catch_warnings():
            # shap 0.54 warns on every LightGBM binary call that the output "has changed to a
            # list of ndarray"; for a binary model it is one (rows, features) array (checked).
            warnings.filterwarnings(
                "ignore", message="LightGBM binary classifier", category=UserWarning
            )
            raw = np.asarray(self._tree.shap_values(inputs), dtype=float)
        if raw.shape != inputs.shape:
            raise ValueError(f"expected SHAP values of shape {inputs.shape}, got {raw.shape}")
        # For LightGBM, shap takes the base value from the bias column of LightGBM's own
        # pred_contrib output during the call above.
        base_value = float(np.ravel(self._tree.expected_value)[0])
        values = pd.DataFrame(raw, index=inputs.index, columns=inputs.columns)
        assert_additive(values, base_value, self.log_odds(inputs), tolerance=self._tolerance)
        return values, base_value

    def explain_applicant(
        self,
        sk_id: int,
        applicants: pd.DataFrame,
        top_k: int = TOP_FACTORS,
        groups: Sequence[FeatureGroup] = (),
    ) -> ApplicantExplanation:
        """The PD of applicant ``sk_id`` and its ``top_k`` factors by |SHAP|, each of the
        ``groups`` counted as one factor.

        ``applicants`` holds raw application columns with SK_ID_CURR as the index, as
        ``train.features_and_target`` returns them.
        """
        if sk_id not in applicants.index:
            raise KeyError(f"{ID_COLUMN} {sk_id} is not among the given applicants")
        row = applicants.loc[[sk_id]]
        if len(row) != 1:
            raise ValueError(f"{ID_COLUMN} {sk_id} appears {len(row)} times")
        inputs = self.model_inputs(row)
        values, base_value = self.shap_values(inputs)
        applicant_pd = float(self.predict_pd(inputs)[0])
        return ApplicantExplanation(
            sk_id=int(sk_id),
            pd=applicant_pd,
            log_odds=float(logit(np.array([applicant_pd]))[0]),
            base_value=base_value,
            factors=top_factors(values.iloc[0], inputs.iloc[0], self._names, top_k, groups),
        )


def logit(proba: npt.ArrayLike) -> npt.NDArray[np.float64]:
    """log(p / (1 - p)); log1p keeps precision for small PDs."""
    p = np.asarray(proba, dtype=float)
    result: npt.NDArray[np.float64] = np.log(p) - np.log1p(-p)
    return result


def expit(log_odds: npt.ArrayLike) -> npt.NDArray[np.float64]:
    """1 / (1 + exp(-x)), the inverse of logit."""
    x = np.asarray(log_odds, dtype=float)
    result: npt.NDArray[np.float64] = 1.0 / (1.0 + np.exp(-x))
    return result


def require_aligned(
    shap_part: pd.DataFrame | pd.Series, input_part: pd.DataFrame | pd.Series
) -> None:
    """Raise ValueError unless SHAP values and the feature values they explain line up.

    The plots hand shap bare arrays, so a frame in another row order would colour each point
    with another applicant's value without any error. Checked:

    - frames (applicants x features): the same SK_ID_CURR index in the same order and the same
      columns in the same order;
    - one applicant's row (a Series over features): the same features in the same order and the
      same name, i.e. the same SK_ID_CURR when the row was taken with ``.loc`` or ``.iloc``;
    - one feature over applicants (a Series over SK_ID_CURR): the same ids in the same order and
      the same name, i.e. the same feature.
    """
    if type(shap_part) is not type(input_part):
        raise ValueError(
            f"SHAP values are a {type(shap_part).__name__}, feature values a "
            f"{type(input_part).__name__}"
        )
    if not shap_part.index.equals(input_part.index):
        raise ValueError("SHAP values and feature values have different index labels or order")
    if isinstance(shap_part, pd.DataFrame):
        if list(shap_part.columns) != list(input_part.columns):
            raise ValueError("SHAP values and feature values have different columns or order")
    elif shap_part.name != input_part.name:
        raise ValueError(
            f"SHAP values are for {shap_part.name}, feature values for {input_part.name}"
        )


def additivity_error(
    values: pd.DataFrame, base_value: float, log_odds: npt.ArrayLike
) -> float:
    """Largest |sum of a row's SHAP values + base value - its log-odds| over the rows."""
    target = np.asarray(log_odds, dtype=float)
    if target.shape != (len(values),):
        raise ValueError(f"expected {len(values)} log-odds, got shape {target.shape}")
    return float(np.max(np.abs(values.to_numpy().sum(axis=1) + base_value - target)))


def assert_additive(
    values: pd.DataFrame,
    base_value: float,
    log_odds: npt.ArrayLike,
    *,
    tolerance: float = ADDITIVITY_TOLERANCE,
) -> float:
    """Raise AdditivityError if the SHAP values do not add up to the log-odds; return the
    largest gap."""
    error = additivity_error(values, base_value, log_odds)
    if not error <= tolerance:  # also catches NaN
        raise AdditivityError(
            f"SHAP values + base value differ from the model's log-odds by up to {error:.3g} "
            f"(tolerance {tolerance:.1g})"
        )
    return error


def direction_of(shap_value: float) -> Direction:
    """"raises risk" for a positive SHAP value (higher log-odds of default), "lowers risk" for
    a negative one. Zero or NaN has no direction and raises."""
    if shap_value > 0:
        return RAISES_RISK
    if shap_value < 0:
        return LOWERS_RISK
    raise ValueError(f"a SHAP value of {shap_value} has no direction")


def feature_value(value: object) -> FeatureValue:
    """A model input as a JSON-ready value: None when missing, text for a category, else float."""
    if value is None or (not isinstance(value, str) and bool(pd.isna(value))):
        return None
    if isinstance(value, str):
        return value
    return float(value)  # type: ignore[arg-type]


def group_shap(shap_row: pd.Series, groups: Sequence[FeatureGroup]) -> pd.Series:
    """One applicant's SHAP values with the members of each group replaced by one entry, named
    by the group code, that holds their sum. The total does not change, so the base value plus
    the grouped values still equals the log-odds.

    Members the model does not have are skipped, and a group none of whose members is in the
    model is left out. Groups may not share members or use a feature's name as their code.
    """
    _check_groups(groups, shap_row.index)
    grouped = shap_row.copy()
    for group in groups:
        present = [member for member in group.members if member in shap_row.index]
        if present:
            total = float(shap_row[present].sum())
            grouped = grouped.drop(present)
            grouped[group.code] = total
    return grouped


def _check_groups(groups: Sequence[FeatureGroup], features: pd.Index) -> None:
    seen: set[str] = set()
    for group in groups:
        if group.code in features:
            raise ValueError(f"group code {group.code} is also a feature")
        shared = seen & set(group.members)
        if shared:
            raise ValueError(f"features {sorted(shared)} are in more than one group")
        seen |= set(group.members)


def top_factors(
    shap_row: pd.Series,
    input_row: pd.Series,
    names: FeatureNames,
    top_k: int = TOP_FACTORS,
    groups: Sequence[FeatureGroup] = (),
) -> tuple[Factor, ...]:
    """The ``top_k`` features of one applicant with the largest |SHAP|, largest first; each of
    the ``groups`` competes as one feature with the sum of its members' SHAP values.

    A feature with a SHAP value of exactly 0 did not move the PD, so it is never a factor (nor
    a member inside a group factor); fewer than ``top_k`` factors come back only if fewer
    features have a non-zero SHAP value. Ties in |SHAP| are broken by feature code, so the order
    is reproducible.
    """
    if top_k < 1:
        raise ValueError(f"top_k must be at least 1, got {top_k}")
    require_aligned(shap_row, input_row)
    grouped = group_shap(shap_row, groups)
    by_code = {group.code: group for group in groups}
    nonzero = {str(f): float(v) for f, v in grouped.items() if v != 0 and not np.isnan(v)}
    chosen = sorted(nonzero, key=lambda f: (-abs(nonzero[f]), f))[:top_k]
    factors = []
    for feature in chosen:
        group = by_code.get(feature)
        if group is None:
            factors.append(
                Factor(
                    feature=feature,
                    name=names.name(feature),
                    value=feature_value(input_row[feature]),
                    shap_value=nonzero[feature],
                    direction=direction_of(nonzero[feature]),
                )
            )
            continue
        present = [member for member in group.members if member in shap_row.index]
        factors.append(
            Factor(
                feature=group.code,
                name=group.name,
                value=None,
                shap_value=nonzero[feature],
                direction=direction_of(nonzero[feature]),
                members=top_factors(shap_row[present], input_row[present], names, len(present)),
            )
        )
    return tuple(factors)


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
        "n_rows": int(len(values)),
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
    missing from the model). Strongly negative: when one pushes the PD up, the other pulls it down."""
    first, second = pair
    if first not in values.columns or second not in values.columns:
        return None
    return float(values[first].corr(values[second], method="spearman"))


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
            "n_rows": int(len(rows)),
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


def split_usage(booster: lgb.LGBMClassifier, features: Sequence[str]) -> dict[str, dict[str, float]]:
    """How often the trees split on each feature and the total gain of those splits."""
    names = [str(name) for name in booster.booster_.feature_name()]
    splits = booster.booster_.feature_importance(importance_type="split")
    gains = booster.booster_.feature_importance(importance_type="gain")
    usage = {name: (int(s), float(g)) for name, s, g in zip(names, splits, gains)}
    return {
        feature: {"splits": usage[feature][0], "gain": usage[feature][1]}
        for feature in features
        if feature in usage
    }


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
    # shap jitters the points with NumPy's global generator; seed it for a reproducible PNG
    # and put the caller's state back afterwards.
    state = np.random.get_state()
    np.random.seed(seed)
    try:
        with warnings.catch_warnings():
            # shap takes percentiles of each feature's values for the colour scale; for the
            # all-NaN categorical columns that warns "All-NaN slice", and they are drawn grey.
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


def write_factors_md(
    entries: Sequence[Mapping[str, Any]], path: Path, *, n_rows: int
) -> Path:
    """Write the global top factors to ``path`` as a Markdown table and return the path.

    ``entries``: one mapping per feature, in rank order, with feature, name, mean_abs_shap and
    direction_text. The "Economic interpretation" column is left for Andrew to fill in. Text
    already written there for a feature that is still listed is kept, so a rerun never erases it.
    """
    kept = _read_interpretations(path)
    lines = [
        "# Global factors",
        "",
        f"Top {len(entries)} features of the D-14 model (LightGBM with the D-04 ratios, uncalibrated "
        f"per D-15) by mean |SHAP| in log-odds over the {n_rows:,} valid applicants (D-05).",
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
        raise ValueError(f"figures are saved as PNG, so the path must end in .png, got {output.name!r}")
    return output


def _draw_and_save(draw: Any, output: Path, *, title: str, xlabel: str | None) -> Path:
    # shap draws on pyplot's current figure (waterfall has no ax argument), so pyplot is used
    # here, unlike evaluate.py. A fresh figure is opened and always closed, so none stays open.
    # pyplot is imported here, so that importing this module does not pick a GUI backend.
    import matplotlib.pyplot as plt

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


def check_reported_model(
    model: Pipeline, x_valid: pd.DataFrame, y_valid: pd.Series, metrics: Mapping[str, Any]
) -> dict[str, float]:
    """Check that ``model`` is the lightgbm model whose valid Gini metrics.json reports."""
    default_column = list(model.classes_).index(1)
    model_gini = gini(y_valid, model.predict_proba(x_valid)[:, default_column])
    reported = float(metrics[LIGHTGBM.name]["valid"]["gini"])
    if abs(model_gini - reported) > 1e-12:
        raise RuntimeError(
            f"the saved model has valid Gini {model_gini:.6f}, metrics.json reports "
            f"{reported:.6f}: rerun `uv run python -m credit_risk.train`"
        )
    return {"model": model_gini, "metrics_json": reported}


def main() -> None:
    """Explain the saved D-14 model on valid; write figures, factors.md and metrics.json["shap"].
    Prints aggregates only (no feature values of any applicant)."""
    import matplotlib

    matplotlib.use("Agg")  # files only, no windows
    paths = DataPaths.default()
    store = ModelStore(MODELS_DIR)
    model = store.load(LIGHTGBM.name)
    application = ParquetStore(paths.processed_dir).load(APPLICATION_TRAIN)
    split = SplitStore(paths.processed_dir).load()
    x_valid, y_valid = features_and_target(select_rows(application, split.valid))
    metrics = json.loads(METRICS_PATH.read_text(encoding="utf-8"))
    gini_check = check_reported_model(model, x_valid, y_valid, metrics)

    names = FeatureNames.from_csv(paths.raw_dir / DESCRIPTIONS_FILE)
    explainer = ShapExplainer(model, names)
    inputs = explainer.model_inputs(x_valid)
    values, base_value = explainer.shap_values(inputs)
    error = additivity_error(values, base_value, explainer.log_odds(inputs))
    importance = global_importance(values)
    pd_by_id = pd.Series(explainer.predict_pd(inputs), index=inputs.index)

    top = importance.index[:FACTORS_MD_TOP]
    directions = {f: describe_direction(f, inputs[f], values[f]) for f in top}
    factors_md = write_factors_md(
        [
            {
                "feature": f,
                "name": names.name(f),
                "mean_abs_shap": importance[f],
                "direction_text": directions[f]["text"],
            }
            for f in top
        ],
        FACTORS_MD,
        n_rows=len(values),
    )

    figures = [plot_beeswarm(values, inputs, FIGURES_DIR / "shap_summary.png")]
    waterfalls = pick_waterfall_applicants(pd_by_id)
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

    tail_checks = {
        feature: tail_check(explainer, inputs, values, y_valid, feature)
        for feature in TAIL_CHECK_FEATURES
        if feature in values.columns
    }
    placeholder = inputs[PLACEHOLDER_FLAG] == 1
    ranks = {f: rank for rank, f in enumerate(importance.index, start=1)}
    section = {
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
        "rows": {"explained": "split.valid", "n_rows": int(len(values))},
        "n_features": int(values.shape[1]),
        "base_value": base_value,
        "expit_base_value": float(expit(base_value)),
        "additivity_max_abs_error": error,
        "valid_gini_check": gini_check,
        "global_top": [
            {"rank": rank, "feature": f, "mean_abs_shap": float(importance[f])}
            for rank, f in enumerate(importance.index[:SUMMARY_TOP], start=1)
        ],
        "factors_md_directions": directions,
        "tail_checks": {
            "rows": "split.valid",
            "tail": f"value at or above the {TAIL_QUANTILE} quantile of the feature",
            "by": TAIL_CHECK_BY,
            **tail_checks,
        },
        "credit_split": {
            "days_employed_vs_flag": {
                "booster": split_usage(explainer.booster, EMPLOYMENT_GROUP),
                "placeholder_rows": credit_split(values[placeholder], EMPLOYMENT_GROUP),
                "other_rows": credit_split(values[~placeholder], EMPLOYMENT_GROUP),
                "rank": {f: ranks[f] for f in EMPLOYMENT_GROUP if f in ranks},
            },
            "ratios_vs_amounts": {
                "booster": split_usage(explainer.booster, AFFORDABILITY_GROUP),
                "all_rows": credit_split(values, AFFORDABILITY_GROUP),
                "rank": {f: ranks[f] for f in AFFORDABILITY_GROUP if f in ranks},
            },
            "credit_vs_goods_price": {
                "booster": split_usage(explainer.booster, CREDIT_GOODS_PAIR),
                "all_rows": credit_split(values, CREDIT_GOODS_PAIR),
                "rank": {f: ranks[f] for f in CREDIT_GOODS_PAIR if f in ranks},
                "shap_spearman_rho": shap_rho(values, CREDIT_GOODS_PAIR),
            },
        },
        "waterfalls": {
            "rule": "valid applicant with PD closest to the target; ties to the smallest SK_ID_CURR",
            **waterfalls,
        },
        "undescribed_features": names.undescribed(explainer.feature_names),
    }
    update_metrics_json(METRICS_PATH, {"shap": section})
    _print_report(section, factors_md, figures)


def _print_tail_checks(checks: Mapping[str, Any]) -> None:
    by = checks["by"]
    for feature in TAIL_CHECK_FEATURES:
        if feature not in checks:
            continue
        check = checks[feature]
        print(f"tail check {feature}: bin, rows, value range, mean SHAP, share SHAP < 0, default rate")
        for b in check["deciles"]:
            print(
                f"  {b['bin']:>2} {b['n_rows']:>6,} [{b['value_min']:>11,.1f}, {b['value_max']:>11,.1f}] "
                f"{b['mean_shap']:+.4f} {b['share_negative_shap']:.3f} {b['default_rate']:.4f}"
            )
        tercile = ", ".join(
            f"{group} {g['mean_shap']:+.4f} (n = {g['n_rows']:,})"
            for group, g in check[f"tail_by_{by}_tercile"].items()
        )
        print(f"  top decile, mean SHAP by {by} tercile: {tercile}")
        shift = check["tail_moved_to_decile_9_median"]
        print(
            f"  top decile moved to the decile-9 median: log-odds {shift['mean_log_odds_change']:+.4f}, "
            f"PD rises on {shift['share_of_rows_pd_rises']:.1%} of rows, mean PD "
            f"{shift['mean_pd_before']:.4f} -> {shift['mean_pd_after']:.4f}"
        )


def _print_report(section: Mapping[str, Any], factors_md: Path, figures: Sequence[Path]) -> None:
    print(f"valid rows explained: {section['rows']['n_rows']:,}")
    print(
        f"base value {section['base_value']:+.4f} log-odds (expit {section['expit_base_value']:.4f}); "
        f"additivity max error {section['additivity_max_abs_error']:.2e}"
    )
    check = section["valid_gini_check"]
    print(f"valid Gini of the saved model {check['model']:.6f} = metrics.json {check['metrics_json']:.6f}")
    print(f"top {SUMMARY_TOP} by mean |SHAP|:")
    for entry in section["global_top"]:
        print(f"  {entry['rank']:>2} {entry['feature']:<32} {entry['mean_abs_shap']:.4f}")
    print("factors.md directions:")
    for feature, direction in section["factors_md_directions"].items():
        print(f"  {feature:<32} {direction['text']}")
    _print_tail_checks(section["tail_checks"])
    for name, part in section["credit_split"].items():
        print(f"{name}: ranks of {section['n_features']}: {part['rank']}; booster {part['booster']}")
        if "shap_spearman_rho" in part:
            print(f"  Spearman rho between the two features' SHAP values: {part['shap_spearman_rho']:+.3f}")
        for rows_name in ("placeholder_rows", "other_rows", "all_rows"):
            if rows_name in part:
                rows = part[rows_name]
                group = rows["group"]
                print(
                    f"  {rows_name} (n = {rows['n_rows']:,}): sum of mean|.| "
                    f"{group['sum_of_mean_abs_shap']:.4f}, mean|sum| {group['mean_abs_of_summed_shap']:.4f}"
                )
                for feature, numbers in rows["features"].items():
                    print(
                        f"    {feature:<30} mean {numbers['mean_shap']:+.4f}  "
                        f"mean|.| {numbers['mean_abs_shap']:.4f}  share {numbers['share_of_group']:.3f}"
                    )
    for target in WATERFALL_TARGETS:
        picked = section["waterfalls"][target.label]
        print(f"waterfall {target.label}: target PD {picked['target_pd']:.4f}, PD {picked['pd']:.4f}")
    print(f"undescribed features: {section['undescribed_features']}")
    print(f"metrics -> {METRICS_PATH.relative_to(PROJECT_ROOT)} ['shap']")
    print(f"factors -> {factors_md.relative_to(PROJECT_ROOT)}")
    for figure in figures:
        print(f"figure  -> {figure.relative_to(PROJECT_ROOT)}")


if __name__ == "__main__":
    main()
