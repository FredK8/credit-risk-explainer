"""Preprocessing for the PD models: custom feature steps and encoders, one Pipeline each.

Drop protected attributes (D-03, D-08), DAYS_EMPLOYED placeholder -> NaN + flag (D-02), two
ratios (D-04); then impute/scale/one-hot for logistic regression (D-07), native for LightGBM.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from types import MappingProxyType
from typing import Literal, get_args

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer, make_column_selector
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.utils.validation import check_is_fitted

from credit_risk.bureau import BUREAU_FEATURES, HAS_BUREAU, TOTAL_DEBT
from credit_risk.data import ID_COLUMN, TARGET_COLUMN

# The id and the label, dropped defensively so neither can leak into the model.
NON_FEATURE_COLUMNS: tuple[str, ...] = (ID_COLUMN, TARGET_COLUMN)
# D-03, D-08; CNT_FAM_MEMBERS minus CNT_CHILDREN would rebuild marital status exactly.
PROTECTED_COLUMNS: tuple[str, ...] = ("CODE_GENDER", "NAME_FAMILY_STATUS", "CNT_FAM_MEMBERS")

DAYS_EMPLOYED = "DAYS_EMPLOYED"
DAYS_EMPLOYED_PLACEHOLDER = 365243  # D-02
PLACEHOLDER_FLAG = "DAYS_EMPLOYED_IS_PLACEHOLDER"
MISSING_CATEGORY = "MISSING"  # D-07, D-13


@dataclass(frozen=True)
class Ratio:
    """A new column ``name`` = ``numerator`` / ``denominator``."""

    name: str
    numerator: str
    denominator: str


# D-04: debt-to-income and payment-to-income.
AFFORDABILITY_RATIOS: tuple[Ratio, ...] = (
    Ratio("CREDIT_TO_INCOME", "AMT_CREDIT", "AMT_INCOME_TOTAL"),
    Ratio("ANNUITY_TO_INCOME", "AMT_ANNUITY", "AMT_INCOME_TOTAL"),
)

# Descriptions of the columns created here; the Kaggle file describes only the raw columns.
ENGINEERED_DESCRIPTIONS: Mapping[str, str] = MappingProxyType(
    {
        "CREDIT_TO_INCOME": "Loan amount divided by the client's income (loan-to-income, D-04)",
        "ANNUITY_TO_INCOME": (
            "Loan annuity divided by the client's income (payment-to-income, D-04)"
        ),
        PLACEHOLDER_FLAG: (
            "Applicant not employed (pensioner or unemployed): DAYS_EMPLOYED held the "
            "placeholder 365243 (D-02)"
        ),
    }
)
# Notes appended to the Kaggle description of a raw column whose values this module changes.
DESCRIPTION_NOTES: Mapping[str, str] = MappingProxyType(
    {DAYS_EMPLOYED: "missing for pensioners and unemployed (D-02)"}
)
# Kaggle's one text for all three scores hides that they differ and that their source is unknown.
DESCRIPTION_OVERRIDES: Mapping[str, str] = MappingProxyType(
    {
        f"EXT_SOURCE_{n}": f"External score {n} (normalized; source not disclosed by Home Credit)"
        for n in (1, 2, 3)
    }
)


NoHistory = Literal["nan", "zero"]
NegativeDebt = Literal["keep", "nan", "zero"]
MissingDebt = Literal["nan", "zero"]


@dataclass(frozen=True)
class BureauOptions:
    """How the bureau features are treated before LightGBM (D-19 uses the values as the SQL
    returns them).

    - ``no_history``: the four features of applicants without bureau records (has_bureau = 0):
      "nan" leaves them missing, "zero" sets them to 0 (no credits, no overdue, no debt).
    - ``negative_debt``: BUREAU_TOTAL_DEBT below 0: "keep", "nan" or "zero".
    - ``missing_debt``: BUREAU_TOTAL_DEBT missing for an applicant who has bureau records
      (every credit's debt was missing): "nan" or "zero".

    No defaults: each choice changes the model, so it is always written out.
    """

    no_history: NoHistory
    negative_debt: NegativeDebt
    missing_debt: MissingDebt

    def __post_init__(self) -> None:
        for name, kind in (
            ("no_history", NoHistory),
            ("negative_debt", NegativeDebt),
            ("missing_debt", MissingDebt),
        ):
            value = getattr(self, name)
            if value not in get_args(kind):
                raise ValueError(f"{name} must be one of {get_args(kind)}, got {value!r}")


class DropColumns(TransformerMixin, BaseEstimator):
    """Remove the given columns. Columns that are absent are ignored, because a frame scored
    later (e.g. one applicant) need not carry the label or the protected attributes."""

    def __init__(self, columns: tuple[str, ...] = ()) -> None:
        self.columns = columns

    def fit(self, X: pd.DataFrame, y: object = None) -> DropColumns:
        _remember_input(self, X)
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        _require_frame(self, X)
        return X.drop(columns=[column for column in self.columns if column in X.columns])


class PlaceholderToNaN(TransformerMixin, BaseEstimator):
    """Replace a placeholder code in one column with NaN and add a 0/1 flag for those rows (D-02).

    The input frame is not changed; a new frame is returned.
    """

    def __init__(
        self,
        column: str = DAYS_EMPLOYED,
        placeholder: float = DAYS_EMPLOYED_PLACEHOLDER,
        flag: str = PLACEHOLDER_FLAG,
    ) -> None:
        self.column = column
        self.placeholder = placeholder
        self.flag = flag

    def fit(self, X: pd.DataFrame, y: object = None) -> PlaceholderToNaN:
        _remember_input(self, X, required=(self.column,))
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        _require_frame(self, X, required=(self.column,))
        is_placeholder = X[self.column] == self.placeholder
        return X.assign(
            **{
                self.column: X[self.column].mask(is_placeholder),  # an int column becomes float
                self.flag: is_placeholder.astype("int8"),
            }
        )


class AddRatios(TransformerMixin, BaseEstimator):
    """Add one column per Ratio (D-04). A zero denominator gives NaN, not inf, so the ratio
    goes through the same imputer as any other missing value."""

    def __init__(self, ratios: tuple[Ratio, ...] = AFFORDABILITY_RATIOS) -> None:
        self.ratios = ratios

    def fit(self, X: pd.DataFrame, y: object = None) -> AddRatios:
        _remember_input(self, X, required=self._inputs())
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        _require_frame(self, X, required=self._inputs())
        new_columns = {}
        for ratio in self.ratios:
            denominator = X[ratio.denominator]
            new_columns[ratio.name] = X[ratio.numerator] / denominator.where(denominator != 0)
        return X.assign(**new_columns)

    def _inputs(self) -> tuple[str, ...]:
        return tuple(column for r in self.ratios for column in (r.numerator, r.denominator))


class CleanBureau(TransformerMixin, BaseEstimator):
    """Apply BureauOptions to the joined bureau columns (see bureau.join_bureau_features).

    Row by row, nothing is learned in fit. Order: negative debts first, then debts the SQL
    returned as missing for applicants with records (a negative debt set to NaN stays NaN),
    then the features of applicants without records.
    """

    def __init__(self, *, no_history: str, negative_debt: str, missing_debt: str) -> None:
        self.no_history = no_history
        self.negative_debt = negative_debt
        self.missing_debt = missing_debt

    def fit(self, X: pd.DataFrame, y: object = None) -> CleanBureau:
        BureauOptions(self.no_history, self.negative_debt, self.missing_debt)  # type: ignore[arg-type]
        _remember_input(self, X, required=(*BUREAU_FEATURES, HAS_BUREAU))
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        check_is_fitted(self, "n_features_in_")
        _require_frame(self, X, required=(*BUREAU_FEATURES, HAS_BUREAU))
        no_history = X[HAS_BUREAU] == 0
        debt = X[TOTAL_DEBT].astype(float)
        # Missing as the SQL returned it, so a negative debt set to NaN below stays NaN.
        missing_with_records = debt.isna() & ~no_history
        if self.negative_debt != "keep":
            debt = debt.mask(debt < 0, np.nan if self.negative_debt == "nan" else 0.0)
        if self.missing_debt == "zero":
            debt = debt.mask(missing_with_records, 0.0)
        cleaned = X.assign(**{TOTAL_DEBT: debt})
        if self.no_history == "zero":
            cleaned = cleaned.assign(
                **{
                    column: cleaned[column].astype(float).mask(no_history, 0.0)
                    for column in BUREAU_FEATURES
                }
            )
        return cleaned


class AsCategory(TransformerMixin, BaseEstimator):
    """Turn every non-numeric column into a pandas category whose categories are fixed in fit
    (D-12, D-13). Numeric columns pass through unchanged, NaN included.

    - NaN becomes the category ``missing`` before the cast. In a categorical split LightGBM
      always sends NaN to the side of the categories it did not pick, so an explicit category
      lets the model group missing values with any categories.
    - The categories are the sorted values seen in fit plus ``missing``, so every frame gets the
      same integer codes. A value not seen in fit becomes NaN, which LightGBM treats as missing.
    """

    def __init__(self, missing: str = MISSING_CATEGORY) -> None:
        self.missing = missing

    def fit(self, X: pd.DataFrame, y: object = None) -> AsCategory:
        _remember_input(self, X)
        # A plain dict, not a MappingProxyType: a fitted model must stay picklable (joblib).
        self.categories_: dict[str, tuple[str, ...]] = {
            str(column): tuple(sorted(set(X[column].dropna().astype(str)) | {self.missing}))
            for column in X.select_dtypes(exclude="number").columns
        }
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        check_is_fitted(self, "categories_")
        _require_frame(self, X, required=tuple(self.categories_))
        return X.assign(
            **{
                column: self._encode(X[column], categories)
                for column, categories in self.categories_.items()
            }
        )

    def _encode(self, values: pd.Series, categories: tuple[str, ...]) -> pd.Series:
        # The NaN mask comes from the input, so NaN is found whatever astype(str) does with it.
        text = values.astype(str).where(values.notna(), self.missing)
        # Unseen values become NaN before the cast: pandas deprecates casting them (Pandas4Warning).
        known = text.where(text.isin(categories))
        return known.astype(pd.CategoricalDtype(categories=list(categories)))


def build_column_transformer() -> ColumnTransformer:
    """Impute, scale and one-hot encode (D-07). Column groups are chosen when it is fitted.

    - ``days_employed``: median, then scaling; no missing indicator, the D-02 flag is that.
    - ``numeric``: every other numeric column; median plus a missing indicator for each column
      with NaN in the fitting data, then scaling.
    - ``categorical``: every non-numeric column; NaN becomes the category "MISSING", then
      one-hot. A category not seen in fitting becomes all zeros instead of an error.
    """
    not_days_employed = rf"^(?!{re.escape(DAYS_EMPLOYED)}$)"
    return ColumnTransformer(
        [
            (
                "days_employed",
                Pipeline(
                    [("impute", SimpleImputer(strategy="median")), ("scale", StandardScaler())]
                ),
                [DAYS_EMPLOYED],
            ),
            (
                "numeric",
                Pipeline(
                    [
                        ("impute", SimpleImputer(strategy="median", add_indicator=True)),
                        ("scale", StandardScaler()),
                    ]
                ),
                make_column_selector(pattern=not_days_employed, dtype_include="number"),
            ),
            (
                "categorical",
                Pipeline(
                    [
                        ("impute", SimpleImputer(strategy="constant", fill_value=MISSING_CATEGORY)),
                        # Dense: the numeric block is dense anyway, and one output type is simpler.
                        ("one_hot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
                    ]
                ),
                make_column_selector(dtype_exclude="number"),
            ),
        ]
    )


def build_preprocessor(*, with_ratios: bool = True) -> Pipeline:
    """Preprocessing for logistic regression. ``with_ratios=False`` leaves out the D-04 ratios.

    Columns are dropped first, so no later step can read a protected attribute. Everything that
    learns from data sits in the Pipeline, so it is fitted only on the rows the Pipeline is.
    """
    return Pipeline([*_feature_steps(with_ratios), ("encode", build_column_transformer())])


def build_tree_preprocessor(
    *, with_ratios: bool = True, bureau: BureauOptions | None = None
) -> Pipeline:
    """Preprocessing for LightGBM (D-12, D-13): the same feature steps, then native categories.

    No imputation, no indicators and no scaling: trees split on NaN directly and do not care
    about scale. Column names stay the raw names, so they are valid LightGBM feature names.
    With ``bureau``, the joined bureau columns are cleaned by CleanBureau first (D-19).
    """
    steps = _feature_steps(with_ratios)
    if bureau is not None:
        steps.append(
            (
                "bureau",
                CleanBureau(
                    no_history=bureau.no_history,
                    negative_debt=bureau.negative_debt,
                    missing_debt=bureau.missing_debt,
                ),
            )
        )
    return Pipeline([*steps, ("categories", AsCategory())])


def _feature_steps(with_ratios: bool) -> list[tuple[str, BaseEstimator]]:
    # Shared by both preprocessors: drop first, then the D-02 placeholder, then the D-04 ratios.
    steps: list[tuple[str, BaseEstimator]] = [
        ("drop", DropColumns(NON_FEATURE_COLUMNS + PROTECTED_COLUMNS)),
        ("days_employed", PlaceholderToNaN()),
    ]
    if with_ratios:
        steps.append(("ratios", AddRatios()))
    return steps


def model_feature_names(preprocessor: Pipeline) -> list[str]:
    """Names of the model's columns from a fitted preprocessor (e.g. numeric__AMT_CREDIT)."""
    return [str(name) for name in preprocessor.named_steps["encode"].get_feature_names_out()]


def count_missing_indicators(feature_names: Iterable[str]) -> int:
    """How many of the model's columns are missing indicators added by the numeric imputer."""
    return sum("__missingindicator_" in name for name in feature_names)


def _require_frame(step: BaseEstimator, X: object, required: Iterable[str] = ()) -> None:
    # The custom steps work on column names, so a bare array would silently lose them.
    if not isinstance(X, pd.DataFrame):
        raise TypeError(f"{type(step).__name__} needs a pandas DataFrame, got {type(X).__name__}")
    missing = sorted(set(required) - set(X.columns))
    if missing:
        raise ValueError(f"{type(step).__name__} needs the columns {missing}")


def _remember_input(step: BaseEstimator, X: pd.DataFrame, required: Iterable[str] = ()) -> None:
    # The sklearn convention for a fitted transformer: it records what it was fitted on.
    _require_frame(step, X, required)
    step.feature_names_in_ = np.asarray(X.columns, dtype=object)
    step.n_features_in_ = X.shape[1]
