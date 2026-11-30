"""Preprocessing for the PD model: custom feature steps and the column encoder, as one Pipeline.

Decisions applied (DECISIONS.md):

- D-02: DAYS_EMPLOYED = 365243 is a code for "not working": it becomes NaN plus a 0/1 flag.
- D-03, D-08: CODE_GENDER, NAME_FAMILY_STATUS and CNT_FAM_MEMBERS never reach the model.
- D-04: two affordability ratios, credit/income and annuity/income.
- D-07: categoricals get their own "MISSING" category; numerics get the median plus a missing
  indicator, except DAYS_EMPLOYED, whose only missingness is the placeholder, already flagged.
- D-10: features come from application_train only.

Everything that learns from data (medians, means and scales, categories) sits inside the
Pipeline, so it is fitted on whatever the Pipeline is fitted on, which is train only.
The custom steps are stateless sklearn transformers: DataFrame in, DataFrame out.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer, make_column_selector
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from credit_risk.data import ID_COLUMN, TARGET_COLUMN

# Not features: the applicant id and the label. Dropped defensively, so that neither can leak
# into the model even if a caller forgets to remove them.
NON_FEATURE_COLUMNS: tuple[str, ...] = (ID_COLUMN, TARGET_COLUMN)
# Protected attributes (D-03, D-08). CNT_FAM_MEMBERS is here because CNT_FAM_MEMBERS minus
# CNT_CHILDREN rebuilds marital status exactly.
PROTECTED_COLUMNS: tuple[str, ...] = ("CODE_GENDER", "NAME_FAMILY_STATUS", "CNT_FAM_MEMBERS")

DAYS_EMPLOYED = "DAYS_EMPLOYED"
DAYS_EMPLOYED_PLACEHOLDER = 365243  # D-02
PLACEHOLDER_FLAG = "DAYS_EMPLOYED_IS_PLACEHOLDER"
MISSING_CATEGORY = "MISSING"  # D-07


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
                Pipeline([("impute", SimpleImputer(strategy="median")), ("scale", StandardScaler())]),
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
                        # Dense output: the numeric block is dense anyway, and a fixed output
                        # type keeps later steps (explanations) simple.
                        ("one_hot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
                    ]
                ),
                make_column_selector(dtype_exclude="number"),
            ),
        ]
    )


def build_preprocessor(*, with_ratios: bool = True) -> Pipeline:
    """The full preprocessing Pipeline. ``with_ratios=False`` leaves out the D-04 ratios.

    Columns are dropped first, so no later step can read a protected attribute.
    """
    steps: list[tuple[str, BaseEstimator]] = [
        ("drop", DropColumns(NON_FEATURE_COLUMNS + PROTECTED_COLUMNS)),
        ("days_employed", PlaceholderToNaN()),
    ]
    if with_ratios:
        steps.append(("ratios", AddRatios()))
    steps.append(("encode", build_column_transformer()))
    return Pipeline(steps)


def model_feature_names(preprocessor: Pipeline) -> list[str]:
    """Names of the columns the model sees, from a fitted preprocessor (e.g. numeric__AMT_CREDIT)."""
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
