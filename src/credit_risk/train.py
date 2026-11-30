"""Model training on the D-05 split: fit on train, measure on validation, save the D-14 model.

Logistic regression and LightGBM on the D-11 roles, calibrators (D-15), paired bootstraps and
the bureau experiment (D-19); test is never loaded. ``python -m credit_risk.train``.
"""

from __future__ import annotations

import argparse
import importlib.metadata
import json
import platform
import warnings
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from types import MappingProxyType
from typing import Any, Literal

import joblib
import lightgbm as lgb
import numpy as np
import numpy.typing as npt
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.exceptions import ConvergenceWarning
from sklearn.frozen import FrozenEstimator
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from credit_risk.bureau import (
    BUREAU_SQL_PATH,
    HAS_BUREAU,
    join_bureau_features,
    read_bureau_sql,
    run_bureau_sql,
)
from credit_risk.data import (
    APPLICATION_TRAIN,
    BUREAU,
    ID_COLUMN,
    PROJECT_ROOT,
    TARGET_COLUMN,
    DataPaths,
    ParquetStore,
)
from credit_risk.evaluate import (
    FIGURES_DIR,
    METRICS_PATH,
    Metric,
    brier,
    gini,
    ks_statistic,
    metric_summary,
    paired_bootstrap,
    plot_ks_panels,
    plot_reliability_curves,
    pr_auc,
    update_metrics_json,
)
from credit_risk.features import (
    BureauOptions,
    build_preprocessor,
    build_tree_preprocessor,
    count_missing_indicators,
    model_feature_names,
)
from credit_risk.split import (
    ROLES,
    TRAIN_ROLES_SPEC,
    DataSplit,
    SplitStore,
    TrainRoles,
    role_summary,
    select_rows,
    split_train_roles,
)

SEED = 42
LOGREG_C = 1.0  # D-09: sklearn's default L2 strength, not tuned
# Enough for lbfgs to converge on ~215k rows; a fit that still does not converge raises.
MAX_ITER = 1000

# Fixed, untuned parameters without class weights (D-06); early stopping picks the tree count.
LIGHTGBM_PARAMS: Mapping[str, Any] = MappingProxyType(
    {
        "objective": "binary",
        "learning_rate": 0.05,
        "n_estimators": 5000,
        "num_leaves": 31,
        "min_child_samples": 100,
        "subsample": 0.8,
        "subsample_freq": 1,
        "colsample_bytree": 0.8,
        "reg_lambda": 1.0,
        "random_state": SEED,
        "deterministic": True,
        "force_col_wise": True,
        "verbose": -1,
    }
)
# Stops on binary log loss, a proper scoring rule, so the stopping point also suits the PDs.
EARLY_STOPPING_ROUNDS = 100

CalibrationMethod = Literal["sigmoid", "isotonic"]
CALIBRATION_METHODS: tuple[CalibrationMethod, ...] = ("sigmoid", "isotonic")

type Classifier = Pipeline | CalibratedClassifierCV


@dataclass(frozen=True)
class Experiment:
    """One logistic regression variant: its name in metrics.json and how it differs from the
    baseline."""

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


@dataclass(frozen=True)
class LightGBMExperiment:
    """One LightGBM variant: its name in metrics.json, whether it has the D-04 ratios, and how
    the bureau features are treated (None: no bureau features)."""

    name: str
    with_ratios: bool = True
    note: str = ""
    bureau: BureauOptions | None = None


LIGHTGBM = LightGBMExperiment("lightgbm")
LIGHTGBM_NO_RATIOS = LightGBMExperiment(
    "lightgbm_no_ratios",
    with_ratios=False,
    note="D-04 check: LightGBM without CREDIT_TO_INCOME and ANNUITY_TO_INCOME",
)
LIGHTGBM_EXPERIMENTS: tuple[LightGBMExperiment, ...] = (LIGHTGBM, LIGHTGBM_NO_RATIOS)
# D-19: bureau values exactly as the SQL returns them; LightGBM splits on NaN natively (D-13).
BUREAU_AS_RETURNED = BureauOptions(no_history="nan", negative_debt="keep", missing_debt="nan")
LIGHTGBM_WITH_BUREAU = LightGBMExperiment(
    "lightgbm_with_bureau",
    bureau=BUREAU_AS_RETURNED,
    note=(
        "Stage 3: D-14 settings, split and roles plus the sql/bureau_features.sql features and "
        "has_bureau; bureau values as the SQL returns them (D-19); the bureau model is not "
        "adopted, the D-14 model stays (D-19)"
    ),
)

# Paired bootstrap on valid: the model pairs (a, b), the metrics of a - b, and the resamples.
COMPARISONS: tuple[tuple[str, str], ...] = (
    (LIGHTGBM.name, BASELINE.name),
    (LIGHTGBM.name, LIGHTGBM_NO_RATIOS.name),
)
COMPARISON_METRICS: Mapping[str, Metric] = MappingProxyType(
    {"gini": gini, "ks": ks_statistic, "pr_auc": pr_auc, "brier": brier}
)
BOOTSTRAP_RESAMPLES = 2000

MODELS_DIR = PROJECT_ROOT / "models"  # D-16; gitignored
# A pickle loads safely only with the versions that wrote it, so these are recorded and checked.
PICKLED_PACKAGES: tuple[str, ...] = ("joblib", "lightgbm", "numpy", "pandas", "scikit-learn")


def installed_versions() -> dict[str, str]:
    """Python and the versions of PICKLED_PACKAGES installed now."""
    return {
        "python": platform.python_version(),
        **{package: importlib.metadata.version(package) for package in PICKLED_PACKAGES},
    }


def versions_match(saved: Mapping[str, str] | None, installed: Mapping[str, str]) -> bool:
    """Whether a pickle written with the ``saved`` versions may be loaded with ``installed``:
    the same entries, Python equal in major.minor and every package exactly equal."""
    if saved is None or set(saved) != set(installed):
        return False
    return all(
        _major_minor(saved[name]) == _major_minor(version)
        if name == "python"
        else saved[name] == version
        for name, version in installed.items()
    )


def _major_minor(version: str) -> str:
    return ".".join(version.split(".")[:2])


class ModelStore:
    """Saves and loads fitted models in one directory (D-16).

    Each model is two files: ``<name>.joblib`` (the fitted object) and ``<name>.json`` (a card:
    what was fitted on which rows, plus the package versions that wrote the pickle). ``load``
    reads the card first and refuses a pickle written by other versions, because unpickling
    with different library versions can fail or, worse, load a subtly different model.
    Unpickling runs code, so only files this project wrote belong here.
    """

    def __init__(self, models_dir: Path) -> None:
        self._models_dir = models_dir

    def paths(self, name: str) -> tuple[Path, Path]:
        """Locations of the pickle and of the card for ``name``."""
        return self._models_dir / f"{name}.joblib", self._models_dir / f"{name}.json"

    def save(self, name: str, model: Pipeline, card: Mapping[str, Any]) -> Path:
        """Write ``model`` and its card (with the installed versions); return the pickle path."""
        model_path, card_path = self.paths(name)
        model_path.parent.mkdir(parents=True, exist_ok=True)
        text = json.dumps({**card, "versions": installed_versions()}, indent=2, allow_nan=False)
        joblib.dump(model, model_path)
        card_path.write_text(text + "\n", encoding="utf-8")
        return model_path

    def card(self, name: str) -> dict[str, Any]:
        """The card saved with ``name``."""
        _, card_path = self.paths(name)
        if not card_path.is_file():
            raise FileNotFoundError(
                f"{card_path} not found: run `uv run python -m credit_risk.train` first"
            )
        card: dict[str, Any] = json.loads(card_path.read_text(encoding="utf-8"))
        return card

    def load(self, name: str) -> Pipeline:
        """The fitted model saved as ``name``, after checking that the versions match."""
        card = self.card(name)
        installed = installed_versions()
        if not versions_match(card.get("versions"), installed):
            raise RuntimeError(
                f"models/{name}.joblib was written with {card.get('versions')}, but "
                f"{installed} is installed: rerun `uv run python -m credit_risk.train`"
            )
        model_path, _ = self.paths(name)
        model: Pipeline = joblib.load(model_path)
        return model


def lightgbm_card(
    experiment: LightGBMExperiment, model: Pipeline, result: Mapping[str, Any]
) -> dict[str, Any]:
    """The card saved with a LightGBM model: decision, rows, size, features and valid Gini.
    check_reported_model compares that Gini with metrics.json, so a stale pickle is caught."""
    booster = model.named_steps["model"]
    return {
        "name": experiment.name,
        "decision": "D-14",
        "calibration": "none (D-15)",
        "rows": {"fit": "train_roles.fit", "early_stopping": "train_roles.early_stopping"},
        "best_iteration": int(booster.best_iteration_),
        "n_features": int(booster.n_features_in_),
        "feature_names": [str(name) for name in booster.feature_name_],
        "valid_gini": float(result["valid"]["gini"]),
    }


def build_model(experiment: Experiment) -> Pipeline:
    """Preprocessing and logistic regression in one Pipeline, so fit() fits both on the same
    data."""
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


def predict_pd(model: Classifier, features: pd.DataFrame) -> npt.NDArray[np.float64]:
    """Predicted probability of default (the probability of class 1)."""
    default_column = list(model.classes_).index(1)
    proba: npt.NDArray[np.float64] = model.predict_proba(features)[:, default_column]
    return proba


def fit_logreg(experiment: Experiment, train_rows: pd.DataFrame) -> Pipeline:
    """Fit preprocessing and logistic regression on ``train_rows``."""
    model = build_model(experiment)
    with warnings.catch_warnings():
        # Turn sklearn's warning into an error: an unconverged fit must not be reported.
        warnings.simplefilter("error", ConvergenceWarning)
        model.fit(*features_and_target(train_rows))
    return model


def logreg_result(
    experiment: Experiment, model: Pipeline, valid_rows: pd.DataFrame
) -> dict[str, Any]:
    """A JSON-ready entry for metrics.json: the fitted model's config and valid metrics."""
    x_valid, y_valid = features_and_target(valid_rows)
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


def run_experiment(
    experiment: Experiment, train_rows: pd.DataFrame, valid_rows: pd.DataFrame
) -> dict[str, Any]:
    """Fit on train, score valid, and return a JSON-ready result for metrics.json."""
    return logreg_result(experiment, fit_logreg(experiment, train_rows), valid_rows)


def fit_lightgbm(
    experiment: LightGBMExperiment, fit_rows: pd.DataFrame, early_stopping_rows: pd.DataFrame
) -> Pipeline:
    """Fit the tree preprocessor and LightGBM on ``fit_rows``, stopping early on
    ``early_stopping_rows``; return both as one fitted Pipeline.

    Pipeline.fit cannot pass the early-stopping rows through a preprocessor it is still
    fitting, so the two steps are fitted one after the other here: the preprocessor learns its
    categories from ``fit_rows`` only and then transforms both frames. Valid rows are not an
    argument, so they cannot reach the fit.
    """
    x_fit, y_fit = features_and_target(fit_rows)
    x_stop, y_stop = features_and_target(early_stopping_rows)
    preprocess = build_tree_preprocessor(
        with_ratios=experiment.with_ratios, bureau=experiment.bureau
    ).fit(x_fit)
    booster = lgb.LGBMClassifier(**LIGHTGBM_PARAMS)
    booster.fit(
        preprocess.transform(x_fit),
        y_fit,
        eval_X=preprocess.transform(x_stop),
        eval_y=y_stop,
        callbacks=[lgb.early_stopping(EARLY_STOPPING_ROUNDS, verbose=False)],
    )
    if booster.best_iteration_ >= LIGHTGBM_PARAMS["n_estimators"]:
        # Like an unconverged logistic regression: the ceiling, not the data, set the size.
        raise RuntimeError("early stopping never stopped: raise the n_estimators ceiling")
    return Pipeline([("preprocess", preprocess), ("model", booster)])


def lightgbm_result(
    experiment: LightGBMExperiment, model: Pipeline, valid_rows: pd.DataFrame
) -> dict[str, Any]:
    """A JSON-ready entry for metrics.json: config, rows used, model size and valid metrics."""
    x_valid, y_valid = features_and_target(valid_rows)
    booster = model.named_steps["model"]
    result: dict[str, Any] = {
        "config": {
            "with_ratios": experiment.with_ratios,
            "params": dict(LIGHTGBM_PARAMS),
            "early_stopping_rounds": EARLY_STOPPING_ROUNDS,
            "early_stopping_metric": "binary_logloss",
            "categoricals": "native pandas category, MISSING for NaN (D-12, D-13)",
            "numeric_missing": "native NaN, no imputation, no indicators (D-13)",
        },
        "rows": {
            "fit": "train_roles.fit",
            "early_stopping": "train_roles.early_stopping",
            "metrics": "split.valid",
        },
        "n_features": int(booster.n_features_in_),
        "n_categorical": len(model.named_steps["preprocess"].named_steps["categories"].categories_),
        "best_iteration": int(booster.best_iteration_),
        "valid": metric_summary(y_valid, predict_pd(model, x_valid)),
    }
    if experiment.bureau is not None:
        result["config"]["bureau"] = asdict(experiment.bureau)
    if experiment.note:
        result["note"] = experiment.note
    return result


def fit_calibrator(
    model: Pipeline, method: CalibrationMethod, calibration_rows: pd.DataFrame
) -> CalibratedClassifierCV:
    """Fit a calibrator for the already fitted ``model`` on ``calibration_rows``.

    FrozenEstimator keeps the model as it is; only the calibrator is fitted, on all the given
    rows. It works on the model's decision_function, which for LightGBM is the log-odds, so
    "sigmoid" is Platt scaling of the log-odds and "isotonic" a monotone step function of them.
    """
    if method not in CALIBRATION_METHODS:
        raise ValueError(f"method must be one of {CALIBRATION_METHODS}, got {method!r}")
    calibrated = CalibratedClassifierCV(FrozenEstimator(model), method=method)
    return calibrated.fit(*features_and_target(calibration_rows))


def calibration_result(
    method: CalibrationMethod,
    calibrated: CalibratedClassifierCV,
    calibration_rows: pd.DataFrame,
    valid_rows: pd.DataFrame,
) -> dict[str, Any]:
    """A JSON-ready entry for one calibrated model.

    Besides the valid metrics it gives the Brier score on the calibration rows, before and after
    calibration. The calibrator was fitted on those rows, so a gain there that does not carry
    over to valid is overfitting.
    """
    x_cal, y_cal = features_and_target(calibration_rows)
    x_valid, y_valid = features_and_target(valid_rows)
    base_model = calibrated.estimator.estimator  # the model inside FrozenEstimator
    result: dict[str, Any] = {
        "config": {"method": method, "base_model": LIGHTGBM.name, "input": "log-odds"},
        "rows": {"calibrator_fit": "train_roles.calibration", "metrics": "split.valid"},
        "brier_on_calibration_rows": {
            "uncalibrated": brier(y_cal, predict_pd(base_model, x_cal)),
            "calibrated": brier(y_cal, predict_pd(calibrated, x_cal)),
        },
        "valid": metric_summary(y_valid, predict_pd(calibrated, x_valid)),
    }
    if method == "isotonic":
        # The number of steps the isotonic fit kept: its effective number of parameters.
        steps = calibrated.calibrated_classifiers_[0].calibrators[0].X_thresholds_
        result["n_isotonic_steps"] = len(steps)
    return result


def with_gini_deltas(
    results: Mapping[str, Mapping[str, Any]], baseline: str = BASELINE.name
) -> dict[str, dict[str, Any]]:
    """Copy of ``results`` where every non-baseline entry gets its validation Gini minus the
    baseline's, so the comparison in the report comes from code too."""
    updated: dict[str, dict[str, Any]] = {}
    for name, result in results.items():
        entry = dict(result)
        if name != baseline:
            entry["gini_minus_baseline"] = gini_delta(results, name, baseline)
        updated[name] = entry
    return updated


def gini_delta(results: Mapping[str, Mapping[str, Any]], name: str, reference: str) -> float:
    """Validation Gini of ``name`` minus that of ``reference``."""
    return float(results[name]["valid"]["gini"] - results[reference]["valid"]["gini"])


def train_roles_entry(roles: TrainRoles, train_rows: pd.DataFrame) -> dict[str, Any]:
    """The D-11 roles for metrics.json: how they were drawn and their row and default counts."""
    return {
        "spec": {
            "of": "split.train",
            "early_stopping_share": TRAIN_ROLES_SPEC.valid_share,
            "calibration_share": TRAIN_ROLES_SPEC.test_share,
            "seed": TRAIN_ROLES_SPEC.seed,
            "stratify": TARGET_COLUMN,
            "decision": "D-11",
        },
        **role_summary(roles, train_rows),
    }


def comparisons_entry(
    y_valid: npt.ArrayLike,
    valid_pd: Mapping[str, npt.ArrayLike],
    *,
    n_resamples: int = BOOTSTRAP_RESAMPLES,
) -> dict[str, Any]:
    """Paired bootstrap of every pair in COMPARISONS on the valid PDs, for metrics.json."""
    return {
        "method": {
            "type": "paired bootstrap",
            "rows": "split.valid",
            "n_resamples": n_resamples,
            "seed": SEED,
            "stratified": True,
            "interval": "95% percentile",
            "difference": "metric(a) - metric(b)",
            "direction": "higher is better for gini, ks and pr_auc; lower is better for brier",
            "covers": "sampling of the valid rows only, not the randomness of training",
        },
        **{
            f"{a}_vs_{b}": {
                "a": a,
                "b": b,
                "metrics": paired_bootstrap(
                    y_valid,
                    valid_pd[a],
                    valid_pd[b],
                    COMPARISON_METRICS,
                    n_resamples=n_resamples,
                    seed=SEED,
                    stratified=True,
                ),
            }
            for a, b in COMPARISONS
        },
    }


def rows_with_bureau(
    application: pd.DataFrame, bureau: pd.DataFrame, sql: str, ids: Sequence[int]
) -> pd.DataFrame:
    """The application rows of ``ids`` with the bureau features joined (bureau.py).

    Only those applicants' bureau records go into DuckDB, so the test part is never read.
    """
    wanted = set(ids)
    rows = select_rows(application, wanted)
    records = bureau.loc[bureau[ID_COLUMN].isin(wanted)]
    return join_bureau_features(rows, run_bureau_sql(records, sql))


def bureau_coverage(rows: pd.DataFrame, ids: Sequence[int]) -> dict[str, float | int]:
    """How many of the applicants ``ids`` have bureau records, JSON-ready."""
    flags = select_rows(rows, ids)[HAS_BUREAU]
    return {
        "n_rows": len(flags),
        "n_with_bureau": int(flags.sum()),
        "share_with_bureau": float(flags.mean()),
    }


def run_bureau_experiment(
    paths: DataPaths,
    application: pd.DataFrame,
    split: DataSplit,
    roles: TrainRoles,
    reference_valid_pd: npt.ArrayLike,
    *,
    sql_path: Path = BUREAU_SQL_PATH,
    experiment: LightGBMExperiment = LIGHTGBM_WITH_BUREAU,
    n_resamples: int = BOOTSTRAP_RESAMPLES,
) -> dict[str, Any] | None:
    """Fit ``experiment`` on the D-11 fit rows with the bureau features, score valid, and
    compare it with the D-14 model's valid PDs (``reference_valid_pd``, in valid-row order) by
    paired bootstrap. Returns the metrics.json entry, or None (with a message) while the SQL
    file is empty."""
    sql = read_bureau_sql(sql_path)
    if sql is None:
        print(f"{experiment.name}: skipped, {sql_path.relative_to(PROJECT_ROOT)} has no query yet")
        return None
    bureau = ParquetStore(paths.processed_dir).load(BUREAU)
    rows = rows_with_bureau(application, bureau, sql, (*split.train, *split.valid))
    fit_rows, stop_rows = (select_rows(rows, roles.ids(role)) for role in ("fit", "early_stopping"))
    valid_rows = select_rows(rows, split.valid)
    model = fit_lightgbm(experiment, fit_rows, stop_rows)
    result = lightgbm_result(experiment, model, valid_rows)
    x_valid, y_valid = features_and_target(valid_rows)
    result["gini_minus_lightgbm"] = float(
        result["valid"]["gini"] - gini(y_valid, reference_valid_pd)
    )
    result["bureau"] = {
        "sql": str(sql_path.relative_to(PROJECT_ROOT).as_posix()),
        "fit": bureau_coverage(rows, roles.ids("fit")),
        "valid": bureau_coverage(rows, split.valid),
    }
    result["paired_bootstrap_vs_lightgbm"] = {
        "a": experiment.name,
        "b": LIGHTGBM.name,
        "method": {
            "rows": "split.valid",
            "n_resamples": n_resamples,
            "seed": SEED,
            "stratified": True,
            "interval": "95% percentile",
            "difference": "metric(a) - metric(b)",
            "covers": "sampling of the valid rows only, not the randomness of training",
        },
        "metrics": paired_bootstrap(
            y_valid,
            predict_pd(model, x_valid),
            reference_valid_pd,
            COMPARISON_METRICS,
            n_resamples=n_resamples,
            seed=SEED,
            stratified=True,
        ),
    }
    return result


def bureau_main(paths: DataPaths) -> None:
    """Run only the bureau experiment (D-19), against the saved D-14 model (D-16)."""
    from credit_risk.explain import check_reported_model  # explain imports train

    application = ParquetStore(paths.processed_dir).load(APPLICATION_TRAIN)
    split = SplitStore(paths.processed_dir).load()
    train_rows, valid_rows = train_and_valid_rows(application, split)
    roles = split_train_roles(train_rows)
    x_valid, y_valid = features_and_target(valid_rows)
    reference = ModelStore(MODELS_DIR).load(LIGHTGBM.name)
    metrics = json.loads(METRICS_PATH.read_text(encoding="utf-8"))
    check_reported_model(reference, x_valid, y_valid, metrics)
    entry = run_bureau_experiment(paths, application, split, roles, predict_pd(reference, x_valid))
    if entry is not None:
        update_metrics_json(METRICS_PATH, {LIGHTGBM_WITH_BUREAU.name: entry})
        _print_bureau(entry)
        print(
            f"metrics -> {METRICS_PATH.relative_to(PROJECT_ROOT)} ['{LIGHTGBM_WITH_BUREAU.name}']"
        )


def calibrated_name(method: CalibrationMethod) -> str:
    """The metrics.json name of the D-14 model calibrated with ``method``."""
    return f"{LIGHTGBM.name}_{method}"


def fit_logregs(train_rows: pd.DataFrame) -> dict[str, Pipeline]:
    """Every logistic regression experiment, fitted on the whole train part."""
    return {exp.name: fit_logreg(exp, train_rows) for exp in EXPERIMENTS}


def fit_lightgbms(fit_rows: pd.DataFrame, stop_rows: pd.DataFrame) -> dict[str, Pipeline]:
    """Every LightGBM experiment, fitted on the fit role and stopped early on its own role."""
    return {exp.name: fit_lightgbm(exp, fit_rows, stop_rows) for exp in LIGHTGBM_EXPERIMENTS}


def fit_calibrators(
    model: Pipeline, calibration_rows: pd.DataFrame
) -> dict[str, CalibratedClassifierCV]:
    """A calibrator of ``model`` per method, fitted on the calibration role (D-15 check)."""
    return {
        calibrated_name(method): fit_calibrator(model, method, calibration_rows)
        for method in CALIBRATION_METHODS
    }


def validation_results(
    logreg: Mapping[str, Pipeline],
    lightgbm: Mapping[str, Pipeline],
    calibrated: Mapping[str, CalibratedClassifierCV],
    calibration_rows: pd.DataFrame,
    valid_rows: pd.DataFrame,
) -> dict[str, dict[str, Any]]:
    """The metrics.json entry of every fitted model, with the Gini deltas, in report order."""
    results = with_gini_deltas(
        {
            **{exp.name: logreg_result(exp, logreg[exp.name], valid_rows) for exp in EXPERIMENTS},
            **{
                exp.name: lightgbm_result(exp, lightgbm[exp.name], valid_rows)
                for exp in LIGHTGBM_EXPERIMENTS
            },
            **{
                calibrated_name(method): calibration_result(
                    method, calibrated[calibrated_name(method)], calibration_rows, valid_rows
                )
                for method in CALIBRATION_METHODS
            },
        }
    )
    results[LIGHTGBM_NO_RATIOS.name]["gini_minus_lightgbm"] = gini_delta(
        results, LIGHTGBM_NO_RATIOS.name, LIGHTGBM.name
    )
    return results


def write_validation_metrics(
    roles: TrainRoles,
    train_rows: pd.DataFrame,
    results: Mapping[str, Mapping[str, Any]],
    comparisons: Mapping[str, Any],
    bureau_entry: Mapping[str, Any] | None,
) -> Path:
    """Write the train roles, every model's entry, the comparisons and the bureau experiment
    (when it ran) to metrics.json."""
    return update_metrics_json(
        METRICS_PATH,
        {
            "train_roles": train_roles_entry(roles, train_rows),
            **results,
            "comparisons": comparisons,
            **({LIGHTGBM_WITH_BUREAU.name: bureau_entry} if bureau_entry is not None else {}),
        },
    )


def save_d14_model(model: Pipeline, result: Mapping[str, Any]) -> Path:
    """Save the D-14 model and its card to models/ (D-16); return the pickle path."""
    return ModelStore(MODELS_DIR).save(LIGHTGBM.name, model, lightgbm_card(LIGHTGBM, model, result))


def write_validation_figures(
    y_valid: npt.ArrayLike, valid_pd: Mapping[str, npt.ArrayLike]
) -> tuple[Path, ...]:
    """Reliability and KS plots of the baseline and LightGBM, and the D-15 calibration plot."""
    compared = {name: valid_pd[name] for name in (BASELINE.name, LIGHTGBM.name)}
    return (
        plot_reliability_curves(
            y_valid, compared, FIGURES_DIR / "calibration.png", title="Reliability on valid"
        ),
        plot_ks_panels(y_valid, compared, FIGURES_DIR / "ks.png"),
        plot_reliability_curves(
            y_valid,
            {
                "lightgbm, uncalibrated": valid_pd[LIGHTGBM.name],
                "lightgbm + sigmoid": valid_pd[calibrated_name("sigmoid")],
                "lightgbm + isotonic": valid_pd[calibrated_name("isotonic")],
            },
            FIGURES_DIR / "calibration_lightgbm.png",
            title="LightGBM calibration on valid",
        ),
    )


def parse_args(argv: Sequence[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(prog="python -m credit_risk.train")
    parser.add_argument(
        "--bureau-only",
        action="store_true",
        help="run only lightgbm_with_bureau against the saved D-14 model",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> None:
    """Fit every model on train, write the validation metrics and figures, save the D-14 model;
    print aggregates only. ``--bureau-only``: just the bureau experiment."""
    args = parse_args(argv)
    paths = DataPaths.default()
    if args.bureau_only:
        bureau_main(paths)
        return
    application = ParquetStore(paths.processed_dir).load(APPLICATION_TRAIN)
    split = SplitStore(paths.processed_dir).load()
    train_rows, valid_rows = train_and_valid_rows(application, split)
    roles = split_train_roles(train_rows)
    fit_rows, stop_rows, cal_rows = (select_rows(train_rows, roles.ids(role)) for role in ROLES)

    logreg = fit_logregs(train_rows)
    lightgbm = fit_lightgbms(fit_rows, stop_rows)
    calibrated = fit_calibrators(lightgbm[LIGHTGBM.name], cal_rows)
    results = validation_results(logreg, lightgbm, calibrated, cal_rows, valid_rows)

    x_valid, y_valid = features_and_target(valid_rows)
    models: dict[str, Classifier] = {BASELINE.name: logreg[BASELINE.name], **lightgbm, **calibrated}
    valid_pd = {name: predict_pd(model, x_valid) for name, model in models.items()}
    comparisons = comparisons_entry(y_valid, valid_pd)
    bureau_entry = run_bureau_experiment(paths, application, split, roles, valid_pd[LIGHTGBM.name])
    write_validation_metrics(roles, train_rows, results, comparisons, bureau_entry)
    saved_model = save_d14_model(lightgbm[LIGHTGBM.name], results[LIGHTGBM.name])
    figures = write_validation_figures(y_valid, valid_pd)
    _print_report(roles, train_rows, results, comparisons, figures)
    if bureau_entry is not None:
        _print_bureau(bureau_entry)
    print(f"model   -> {saved_model.relative_to(PROJECT_ROOT)} (D-14, D-16)")


def _print_bureau(entry: Mapping[str, Any]) -> None:
    m = entry["valid"]
    print(
        f"lightgbm_with_bureau valid: Gini {m['gini']:.4f}, KS {m['ks']:.4f}, "
        f"PR-AUC {m['pr_auc']:.4f}, Brier {m['brier']:.5f}; {entry['n_features']} features, "
        f"best iteration {entry['best_iteration']}"
    )
    print(
        f"  bureau coverage: fit {entry['bureau']['fit']['share_with_bureau']:.1%}, "
        f"valid {entry['bureau']['valid']['share_with_bureau']:.1%}"
    )
    print("  paired bootstrap vs lightgbm (a - b, 95% CI, share a - b > 0):")
    for metric, c in entry["paired_bootstrap_vs_lightgbm"]["metrics"].items():
        print(
            f"    {metric:<7} {c['difference']:+.4f} [{c['ci_low']:+.4f}, {c['ci_high']:+.4f}]  "
            f"{c['share_a_greater']:.3f}"
        )


def _print_report(
    roles: TrainRoles,
    train_rows: pd.DataFrame,
    results: Mapping[str, Mapping[str, Any]],
    comparisons: Mapping[str, Any],
    figures: tuple[Path, ...],
) -> None:
    for role, counts in role_summary(roles, train_rows).items():
        print(f"{role:>15}: {counts['n_rows']:>7,} rows, {counts['n_defaults']:>6,} defaults")
    print(
        f"{'valid':<19} {'AUC':>6} {'Gini':>6} {'KS':>6} {'PR-AUC':>6} {'Brier':>6} "
        f"{'mean PD':>7} {'obs':>6}"
    )
    for name, result in results.items():
        m = result["valid"]
        print(
            f"{name:<19} {m['roc_auc']:6.4f} {m['gini']:6.4f} {m['ks']:6.4f} {m['pr_auc']:6.4f} "
            f"{m['brier']:6.4f} {m['mean_pd']:7.4f} {m['observed_default_rate']:6.4f}"
        )
    for experiment in LIGHTGBM_EXPERIMENTS:
        print(f"{experiment.name}: best iteration {results[experiment.name]['best_iteration']}")
    print("paired bootstrap on valid (a - b, 95% CI, share a - b > 0):")
    for a, b in COMPARISONS:
        for metric, c in comparisons[f"{a}_vs_{b}"]["metrics"].items():
            print(
                f"  {a} - {b:<19} {metric:<7} {c['difference']:+.4f} "
                f"[{c['ci_low']:+.4f}, {c['ci_high']:+.4f}]  {c['share_a_greater']:.3f}"
            )
    print(f"metrics -> {METRICS_PATH.relative_to(PROJECT_ROOT)}")
    for figure in figures:
        print(f"figure  -> {figure.relative_to(PROJECT_ROOT)}")


if __name__ == "__main__":
    main()
