"""SHAP explanations of one credit decision: the factors behind a predicted PD.

Exact Tree SHAP (tree_path_dependent, no background data) on the fitted D-14 pipeline, in
log-odds; every call checks that the SHAP values plus the base value equal the model's log-odds.
"""

from __future__ import annotations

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

from credit_risk.data import ID_COLUMN
from credit_risk.evaluate import gini
from credit_risk.features import (
    DESCRIPTION_NOTES,
    DESCRIPTION_OVERRIDES,
    ENGINEERED_DESCRIPTIONS,
)
from credit_risk.train import LIGHTGBM

Direction = Literal["raises risk", "lowers risk"]
RAISES_RISK: Direction = "raises risk"
LOWERS_RISK: Direction = "lowers risk"
# A factor's value as the model saw it: a number, a category, or None for a missing value.
FeatureValue = float | str | None

TOP_FACTORS = 5  # factors per applicant, as explain_decision returns them
# Tree SHAP is exact, so a gap above rounding error means the explainer and the model disagree.
ADDITIVITY_TOLERANCE = 1e-6

DESCRIPTIONS_FILE = "HomeCredit_columns_description.csv"
DESCRIPTIONS_TABLE = "application_{train|test}.csv"  # exact match: not previous_application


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


# D-18: the six amounts and ratios move together and partly cancel (D-14), so they form one factor.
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
            code: " ".join(str(text).split())
            for code, text in zip(codes, rows["Description"], strict=True)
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
    in log-odds. The TreeExplainer is built once; the applicants are passed to each call.

    No background data: path-dependent Tree SHAP weights each branch by the cover counts of the
    rows each tree was grown on, so the base value is about the mean log-odds on those rows.
    """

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
            # shap 0.54 warns that LightGBM binary output "changed to a list"; it is one 2-D array.
            warnings.filterwarnings(
                "ignore", message="LightGBM binary classifier", category=UserWarning
            )
            raw = np.asarray(self._tree.shap_values(inputs), dtype=float)
        if raw.shape != inputs.shape:
            raise ValueError(f"expected SHAP values of shape {inputs.shape}, got {raw.shape}")
        # Set by the call above, from the bias column of LightGBM's own pred_contrib output.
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


def additivity_error(values: pd.DataFrame, base_value: float, log_odds: npt.ArrayLike) -> float:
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
    """ "raises risk" for a positive SHAP value (higher log-odds of default), "lowers risk" for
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


if __name__ == "__main__":
    # The documented command `python -m credit_risk.explain` runs the SHAP report.
    from credit_risk.report import main

    main()
