"""Model training on the D-05 split: fit on train, measure on validation.

Stage 1 is the logistic regression baseline: Pipeline(preprocess, LogisticRegression) with
class_weight=None (D-06) and C = 1.0 (D-09). Two variants are fitted for comparison only:
without the D-04 ratios, and with class_weight="balanced". Neither is used downstream.

Only the train and valid parts are loaded; the test part is not touched before Stage 8.

Usage: ``uv run python -m credit_risk.train`` (after ``python -m credit_risk.split``) writes
the validation metrics to ``reports/metrics.json``.
"""

from __future__ import annotations

import warnings
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, Literal

import numpy as np
import numpy.typing as npt
import pandas as pd
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from credit_risk.data import (
    APPLICATION_TRAIN,
    ID_COLUMN,
    PROJECT_ROOT,
    TARGET_COLUMN,
    DataPaths,
    ParquetStore,
)
from credit_risk.evaluate import METRICS_PATH, metric_summary, update_metrics_json
from credit_risk.features import build_preprocessor, count_missing_indicators, model_feature_names
from credit_risk.split import DataSplit, SplitStore, select_rows

SEED = 42
LOGREG_C = 1.0  # D-09: sklearn's default L2 strength, not tuned
# Enough iterations for lbfgs to converge on ~215k rows; it does not change the optimum.
# A fit that still does not converge raises instead of being reported (see run_experiment).
MAX_ITER = 1000


@dataclass(frozen=True)
class Experiment:
    """One model variant: its name in metrics.json and how it differs from the baseline."""

    name: str
    class_weight: Literal["balanced"] | None = None
    with_ratios: bool = True
    note: str = ""


BASELINE = Experiment("logreg_baseline")
EXPERIMENTS: tuple[Experiment, ...] = (
    BASELINE,
    Experiment(
        "logreg_no_ratios",
        with_ratios=False,
        note="D-04 check: the baseline without CREDIT_TO_INCOME and ANNUITY_TO_INCOME",
    ),
    Experiment(
        "logreg_balanced",
        class_weight="balanced",
        note="comparison only: D-06 keeps class_weight=None; not used downstream",
    ),
)


def build_model(experiment: Experiment) -> Pipeline:
    """Preprocessing and logistic regression in one Pipeline, so fit() fits both on the same data."""
    return Pipeline(
        [
            ("preprocess", build_preprocessor(with_ratios=experiment.with_ratios)),
            (
                "model",
                LogisticRegression(
                    C=LOGREG_C,
                    class_weight=experiment.class_weight,
                    max_iter=MAX_ITER,
                    random_state=SEED,
                ),
            ),
        ]
    )


def features_and_target(rows: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    """Features with SK_ID_CURR as the index (an id, never a feature) and the TARGET labels."""
    indexed = rows.set_index(ID_COLUMN)
    return indexed.drop(columns=TARGET_COLUMN), indexed[TARGET_COLUMN]


def train_and_valid_rows(
    application: pd.DataFrame, split: DataSplit
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """The train and valid rows of application_train. The test part is never selected here."""
    return select_rows(application, split.train), select_rows(application, split.valid)


def predict_pd(model: Pipeline, features: pd.DataFrame) -> npt.NDArray[np.float64]:
    """Predicted probability of default (the probability of class 1)."""
    default_column = list(model.classes_).index(1)
    proba: npt.NDArray[np.float64] = model.predict_proba(features)[:, default_column]
    return proba


def run_experiment(
    experiment: Experiment, train_rows: pd.DataFrame, valid_rows: pd.DataFrame
) -> dict[str, Any]:
    """Fit on train, score valid, and return a JSON-ready result for metrics.json."""
    x_train, y_train = features_and_target(train_rows)
    x_valid, y_valid = features_and_target(valid_rows)
    model = build_model(experiment)
    with warnings.catch_warnings():
        # Turn sklearn's warning into an error: an unconverged fit must not be reported.
        warnings.simplefilter("error", ConvergenceWarning)
        model.fit(x_train, y_train)
    names = model_feature_names(model.named_steps["preprocess"])
    result: dict[str, Any] = {
        "config": {
            "class_weight": experiment.class_weight,
            "with_ratios": experiment.with_ratios,
            "C": LOGREG_C,
            "max_iter": MAX_ITER,
        },
        "n_features": len(names),
        "n_missing_indicators": count_missing_indicators(names),
        "n_iter": int(model.named_steps["model"].n_iter_[0]),
        "valid": metric_summary(y_valid, predict_pd(model, x_valid)),
    }
    if experiment.note:
        result["note"] = experiment.note
    return result


def with_gini_deltas(
    results: Mapping[str, Mapping[str, Any]], baseline: str = BASELINE.name
) -> dict[str, dict[str, Any]]:
    """Copy of ``results`` where every non-baseline entry gets its validation Gini minus the
    baseline's, so the comparison in the report comes from code too."""
    baseline_gini = results[baseline]["valid"]["gini"]
    updated: dict[str, dict[str, Any]] = {}
    for name, result in results.items():
        entry = dict(result)
        if name != baseline:
            entry["gini_minus_baseline"] = result["valid"]["gini"] - baseline_gini
        updated[name] = entry
    return updated


def main() -> None:
    """Fit the Stage 1 experiments and write their validation metrics; print aggregates only."""
    paths = DataPaths.default()
    application = ParquetStore(paths.processed_dir).load(APPLICATION_TRAIN)
    split = SplitStore(paths.processed_dir).load()
    train_rows, valid_rows = train_and_valid_rows(application, split)
    results = with_gini_deltas(
        {exp.name: run_experiment(exp, train_rows, valid_rows) for exp in EXPERIMENTS}
    )
    update_metrics_json(METRICS_PATH, results)

    print(f"{'valid':<17} {'AUC':>6} {'Gini':>6} {'KS':>6} {'PR-AUC':>6} {'Brier':>6} {'mean PD':>7} {'obs':>6}")
    for name, result in results.items():
        m = result["valid"]
        print(
            f"{name:<17} {m['roc_auc']:6.4f} {m['gini']:6.4f} {m['ks']:6.4f} {m['pr_auc']:6.4f} "
            f"{m['brier']:6.4f} {m['mean_pd']:7.4f} {m['observed_default_rate']:6.4f}"
        )
    print(f"metrics -> {METRICS_PATH.relative_to(PROJECT_ROOT)}")


if __name__ == "__main__":
    main()
