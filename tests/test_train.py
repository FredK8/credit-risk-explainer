"""Tests for credit_risk.train on synthetic applicants (no Kaggle data needed)."""

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest
from sklearn.calibration import CalibratedClassifierCV
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss
from sklearn.pipeline import Pipeline

from credit_risk.split import DataSplit, TrainRoles
from credit_risk.train import (
    BASELINE,
    CALIBRATION_METHODS,
    EXPERIMENTS,
    LIGHTGBM,
    LIGHTGBM_EXPERIMENTS,
    LIGHTGBM_PARAMS,
    Experiment,
    ModelStore,
    build_model,
    calibration_result,
    comparisons_entry,
    features_and_target,
    fit_calibrator,
    fit_lightgbm,
    gini_delta,
    installed_versions,
    lightgbm_card,
    lightgbm_result,
    predict_pd,
    run_experiment,
    train_and_valid_rows,
    train_roles_entry,
    versions_match,
    with_gini_deltas,
)


def synthetic_applications(n_rows: int, seed: int, first_id: int) -> pd.DataFrame:
    """Made-up applicants whose default risk falls with EXT_SOURCE_3, with gaps and placeholders."""
    rng = np.random.default_rng(seed)
    score = rng.uniform(0, 1, n_rows)
    target = rng.binomial(1, 1 / (1 + np.exp(2 + 3 * (score - 0.5))))
    return pd.DataFrame(
        {
            "SK_ID_CURR": np.arange(first_id, first_id + n_rows),
            "TARGET": target.astype("int8"),
            "CODE_GENDER": pd.array(rng.choice(["M", "F"], n_rows), dtype="str"),
            "EXT_SOURCE_3": np.where(rng.uniform(size=n_rows) < 0.2, np.nan, score),
            "DAYS_EMPLOYED": np.where(
                rng.uniform(size=n_rows) < 0.2, 365243, -rng.integers(100, 10_000, n_rows)
            ),
            "AMT_INCOME_TOTAL": rng.uniform(1e5, 3e5, n_rows),
            "AMT_CREDIT": rng.uniform(2e5, 9e5, n_rows),
            "AMT_ANNUITY": rng.uniform(1e4, 4e4, n_rows),
            "OCCUPATION_TYPE": pd.array(
                rng.choice(["Laborers", "Drivers", "Managers", None], n_rows), dtype="str"
            ),
            # A colon or comma in a one-hot name would make LightGBM raise; native categories not.
            "ORGANIZATION_TYPE": pd.array(
                rng.choice(["Trade: type 7", "Business Entity Type 3", "XNA"], n_rows), dtype="str"
            ),
            "NAME_TYPE_SUITE": pd.array(
                rng.choice(["Spouse, partner", "Unaccompanied", None], n_rows), dtype="str"
            ),
        }
    )


class TestExperiments:
    def test_baseline_follows_d06(self) -> None:
        assert EXPERIMENTS[0] is BASELINE
        assert (BASELINE.name, BASELINE.class_weight, BASELINE.with_ratios) == (
            "logreg_baseline",
            None,
            True,
        )

    def test_logreg_experiments(self) -> None:
        assert {exp.name: (exp.class_weight, exp.with_ratios) for exp in EXPERIMENTS} == {
            "logreg_baseline": (None, True),
            "logreg_no_ratios": (None, False),
            "logreg_balanced": ("balanced", True),
        }

    @pytest.mark.parametrize("experiment", EXPERIMENTS, ids=lambda exp: exp.name)
    def test_build_model_follows_the_experiment(self, experiment: Experiment) -> None:
        model = build_model(experiment)
        assert list(model.named_steps) == ["preprocess", "model"]
        logreg = model.named_steps["model"]
        assert isinstance(logreg, LogisticRegression)
        assert (logreg.C, logreg.class_weight, logreg.random_state) == (
            1.0,
            experiment.class_weight,
            42,
        )
        has_ratios = "ratios" in model.named_steps["preprocess"].named_steps
        assert has_ratios == experiment.with_ratios


class TestData:
    def test_features_and_target(self) -> None:
        rows = synthetic_applications(5, seed=0, first_id=100)
        features, target = features_and_target(rows)
        assert features.index.name == "SK_ID_CURR"
        assert features.index.tolist() == [100, 101, 102, 103, 104]
        assert "TARGET" not in features.columns and "SK_ID_CURR" not in features.columns
        assert target.tolist() == rows["TARGET"].tolist()

    def test_train_and_valid_rows_never_return_test_ids(self) -> None:
        rows = synthetic_applications(10, seed=0, first_id=1)
        split = DataSplit(train=(1, 2, 3, 4, 5, 6), valid=(7, 8), test=(9, 10))
        train, valid = train_and_valid_rows(rows, split)
        assert train["SK_ID_CURR"].tolist() == [1, 2, 3, 4, 5, 6]
        assert valid["SK_ID_CURR"].tolist() == [7, 8]


@pytest.fixture(scope="module")
def parts() -> tuple[pd.DataFrame, pd.DataFrame]:
    return (
        synthetic_applications(400, seed=1, first_id=1),
        synthetic_applications(200, seed=2, first_id=10_000),
    )


class TestRunExperiment:
    def test_result_is_json_ready_and_describes_the_fit(
        self, parts: tuple[pd.DataFrame, pd.DataFrame]
    ) -> None:
        train, valid = parts
        result = run_experiment(BASELINE, train, valid)
        assert result["config"] == {
            "class_weight": None,
            "with_ratios": True,
            "C": 1.0,
            "max_iter": 1000,
        }
        assert result["valid"]["n_rows"] == 200
        assert result["valid"]["n_defaults"] == int(valid["TARGET"].sum())
        # Columns with NaN in train: EXT_SOURCE_3 only (DAYS_EMPLOYED keeps just the D-02 flag).
        assert result["n_missing_indicators"] == 1
        assert 0 < result["n_iter"] < 1000
        assert "note" not in result

    def test_balanced_weights_raise_the_mean_pd(
        self, parts: tuple[pd.DataFrame, pd.DataFrame]
    ) -> None:
        train, valid = parts
        plain = run_experiment(BASELINE, train, valid)["valid"]["mean_pd"]
        balanced_experiment = next(exp for exp in EXPERIMENTS if exp.class_weight == "balanced")
        balanced = run_experiment(balanced_experiment, train, valid)["valid"]["mean_pd"]
        # Balanced weights treat defaults as half the data, so predictions move towards 50%.
        assert balanced > plain

    def test_predict_pd_is_the_probability_of_default(
        self, parts: tuple[pd.DataFrame, pd.DataFrame]
    ) -> None:
        train, valid = parts
        model = build_model(BASELINE).fit(*features_and_target(train))
        features, _ = features_and_target(valid)
        pd_valid = predict_pd(model, features)
        assert pd_valid.shape == (200,)
        assert ((pd_valid >= 0) & (pd_valid <= 1)).all()
        np.testing.assert_allclose(pd_valid, model.predict_proba(features)[:, 1])


def test_with_gini_deltas() -> None:
    results = {
        "logreg_baseline": {"valid": {"gini": 0.5}},
        "logreg_no_ratios": {"valid": {"gini": 0.45}},
    }
    updated = with_gini_deltas(results)
    assert "gini_minus_baseline" not in updated["logreg_baseline"]
    assert updated["logreg_no_ratios"]["gini_minus_baseline"] == pytest.approx(-0.05)
    assert "gini_minus_baseline" not in results["logreg_no_ratios"]  # the input is not changed


class TestLightGBMConfig:
    def test_params_have_no_class_weights_d06(self) -> None:
        for key in ("class_weight", "is_unbalance", "scale_pos_weight"):
            assert key not in LIGHTGBM_PARAMS
        assert LIGHTGBM_PARAMS["random_state"] == 42
        assert LIGHTGBM_PARAMS["objective"] == "binary"

    def test_params_are_read_only(self) -> None:
        with pytest.raises(TypeError):
            LIGHTGBM_PARAMS["learning_rate"] = 0.5  # type: ignore[index]

    def test_the_two_lightgbm_experiments(self) -> None:
        assert LIGHTGBM_EXPERIMENTS[0] is LIGHTGBM
        assert {exp.name: exp.with_ratios for exp in LIGHTGBM_EXPERIMENTS} == {
            "lightgbm": True,
            "lightgbm_no_ratios": False,
        }


@pytest.fixture(scope="module")
def roles_parts() -> dict[str, pd.DataFrame]:
    return {
        "fit": synthetic_applications(3000, seed=11, first_id=1),
        "early_stopping": synthetic_applications(800, seed=12, first_id=10_000),
        "calibration": synthetic_applications(800, seed=13, first_id=20_000),
        "valid": synthetic_applications(800, seed=14, first_id=30_000),
    }


@pytest.fixture(scope="module")
def lightgbm_model(roles_parts: dict[str, pd.DataFrame]) -> Pipeline:
    return fit_lightgbm(LIGHTGBM, roles_parts["fit"], roles_parts["early_stopping"])


class TestFitLightGBM:
    def test_feature_names_are_the_raw_column_names(
        self, lightgbm_model: Pipeline, roles_parts: dict[str, pd.DataFrame]
    ) -> None:
        features, _ = features_and_target(roles_parts["fit"])
        columns = list(lightgbm_model.named_steps["preprocess"].transform(features).columns)
        booster = lightgbm_model.named_steps["model"]
        # LightGBM renames feature names with spaces; none of ours has one, so none changes.
        assert booster.feature_name_ == columns
        assert "CODE_GENDER" not in columns  # D-03
        assert {"ORGANIZATION_TYPE", "NAME_TYPE_SUITE", "CREDIT_TO_INCOME"} <= set(columns)

    def test_early_stopping_used_its_own_rows(
        self, lightgbm_model: Pipeline, roles_parts: dict[str, pd.DataFrame]
    ) -> None:
        booster = lightgbm_model.named_steps["model"]
        assert 0 < booster.best_iteration_ < LIGHTGBM_PARAMS["n_estimators"]
        # The best score LightGBM kept is the log loss on exactly these rows.
        features, target = features_and_target(roles_parts["early_stopping"])
        assert log_loss(target, predict_pd(lightgbm_model, features)) == pytest.approx(
            booster.best_score_["valid_0"]["binary_logloss"]
        )

    def test_categories_come_from_the_fit_rows(self, lightgbm_model: Pipeline) -> None:
        categories = lightgbm_model.named_steps["preprocess"].named_steps["categories"].categories_
        assert categories["ORGANIZATION_TYPE"] == (
            "Business Entity Type 3",
            "MISSING",
            "Trade: type 7",
            "XNA",
        )

    def test_result_is_json_ready_and_describes_the_fit(
        self, lightgbm_model: Pipeline, roles_parts: dict[str, pd.DataFrame]
    ) -> None:
        result = lightgbm_result(LIGHTGBM, lightgbm_model, roles_parts["valid"])
        json.dumps(result, allow_nan=False)
        assert result["valid"]["n_rows"] == 800
        assert result["n_categorical"] == 3  # OCCUPATION_TYPE, ORGANIZATION_TYPE, NAME_TYPE_SUITE
        assert result["best_iteration"] == lightgbm_model.named_steps["model"].best_iteration_
        assert result["rows"]["metrics"] == "split.valid"
        assert result["config"]["params"] == dict(LIGHTGBM_PARAMS)
        assert "note" not in result

    def test_without_ratios(self, roles_parts: dict[str, pd.DataFrame]) -> None:
        experiment = LIGHTGBM_EXPERIMENTS[1]
        model = fit_lightgbm(experiment, roles_parts["fit"], roles_parts["early_stopping"])
        names = model.named_steps["model"].feature_name_
        assert not {"CREDIT_TO_INCOME", "ANNUITY_TO_INCOME"} & set(names)


@pytest.fixture(scope="module")
def calibrated_models(
    lightgbm_model: Pipeline, roles_parts: dict[str, pd.DataFrame]
) -> dict[str, CalibratedClassifierCV]:
    return {
        method: fit_calibrator(lightgbm_model, method, roles_parts["calibration"])
        for method in CALIBRATION_METHODS
    }


class TestCalibration:
    @pytest.mark.parametrize("method", CALIBRATION_METHODS)
    def test_one_calibrator_and_a_frozen_model(
        self,
        method: str,
        calibrated_models: dict[str, CalibratedClassifierCV],
        lightgbm_model: Pipeline,
    ) -> None:
        calibrated = calibrated_models[method]
        assert len(calibrated.calibrated_classifiers_) == 1  # no cross-validation folds
        assert calibrated.estimator.estimator is lightgbm_model  # frozen, not refitted

    @pytest.mark.parametrize("method", CALIBRATION_METHODS)
    def test_calibrated_pd_is_a_monotone_probability(
        self,
        method: str,
        calibrated_models: dict[str, CalibratedClassifierCV],
        lightgbm_model: Pipeline,
        roles_parts: dict[str, pd.DataFrame],
    ) -> None:
        features, _ = features_and_target(roles_parts["valid"])
        raw = predict_pd(lightgbm_model, features)
        calibrated = predict_pd(calibrated_models[method], features)
        assert ((calibrated >= 0) & (calibrated <= 1)).all()
        # Calibration may merge PDs (isotonic steps) but never reverses their order.
        assert (np.diff(calibrated[np.argsort(raw, kind="stable")]) >= -1e-12).all()

    def test_isotonic_keeps_the_mean_on_its_own_rows(
        self,
        calibrated_models: dict[str, CalibratedClassifierCV],
        roles_parts: dict[str, pd.DataFrame],
    ) -> None:
        # Pool adjacent violators: on its own rows the mean prediction is the default rate.
        features, target = features_and_target(roles_parts["calibration"])
        calibrated = predict_pd(calibrated_models["isotonic"], features)
        assert calibrated.mean() == pytest.approx(target.mean(), abs=1e-9)

    def test_unknown_method_raises(
        self, lightgbm_model: Pipeline, roles_parts: dict[str, pd.DataFrame]
    ) -> None:
        with pytest.raises(ValueError, match="method must be one of"):
            fit_calibrator(lightgbm_model, "temperature", roles_parts["calibration"])  # type: ignore[arg-type]

    @pytest.mark.parametrize("method", CALIBRATION_METHODS)
    def test_result_is_json_ready(
        self,
        method: Any,
        calibrated_models: dict[str, CalibratedClassifierCV],
        roles_parts: dict[str, pd.DataFrame],
    ) -> None:
        result = calibration_result(
            method, calibrated_models[method], roles_parts["calibration"], roles_parts["valid"]
        )
        json.dumps(result, allow_nan=False)
        assert set(result["brier_on_calibration_rows"]) == {"uncalibrated", "calibrated"}
        assert result["valid"]["n_rows"] == 800
        assert ("n_isotonic_steps" in result) == (method == "isotonic")


def test_gini_delta() -> None:
    results = {
        "lightgbm": {"valid": {"gini": 0.55}},
        "lightgbm_no_ratios": {"valid": {"gini": 0.54}},
    }
    assert gini_delta(results, "lightgbm_no_ratios", "lightgbm") == pytest.approx(-0.01)


def test_train_roles_entry() -> None:
    frame = pd.DataFrame({"SK_ID_CURR": range(1, 11), "TARGET": [1, 1, 0, 0, 0, 0, 0, 0, 0, 0]})
    roles = TrainRoles(fit=(1, 3, 4, 5, 6, 7, 8, 9), early_stopping=(2,), calibration=(10,))
    entry = train_roles_entry(roles, frame)
    assert entry["spec"] == {
        "of": "split.train",
        "early_stopping_share": 0.10,
        "calibration_share": 0.10,
        "seed": 42,
        "stratify": "TARGET",
        "decision": "D-11",
    }
    assert [entry[role]["n_rows"] for role in ("fit", "early_stopping", "calibration")] == [8, 1, 1]


def test_comparisons_entry() -> None:
    rng = np.random.default_rng(5)
    pd_score = rng.uniform(0.0, 0.3, size=300)
    y = rng.binomial(1, pd_score)
    valid_pd = {
        "lightgbm": pd_score,
        "logreg_baseline": np.clip(pd_score + rng.normal(0, 0.05, 300), 0, 1),
        "lightgbm_no_ratios": pd_score / 2,
    }
    entry = comparisons_entry(y, valid_pd, n_resamples=20)
    json.dumps(entry, allow_nan=False)
    assert entry["method"]["rows"] == "split.valid"
    assert entry["method"]["n_resamples"] == 20
    assert "not the randomness of training" in entry["method"]["covers"]
    assert set(entry) == {"method", "lightgbm_vs_logreg_baseline", "lightgbm_vs_lightgbm_no_ratios"}
    for pair in ("lightgbm_vs_logreg_baseline", "lightgbm_vs_lightgbm_no_ratios"):
        assert list(entry[pair]["metrics"]) == ["gini", "ks", "pr_auc", "brier"]
    # Halving every PD keeps the ranking, so only the Brier score can differ.
    ranking = entry["lightgbm_vs_lightgbm_no_ratios"]["metrics"]
    for metric in ("gini", "ks", "pr_auc"):
        assert ranking[metric]["difference"] == pytest.approx(0.0, abs=1e-12)
    assert ranking["brier"]["difference"] != 0.0


INSTALLED = {"python": "3.12.10", "numpy": "2.5.5"}


class TestVersionsMatch:
    def test_python_patch_release_matches(self) -> None:
        assert versions_match({"python": "3.12.3", "numpy": "2.5.5"}, INSTALLED)

    @pytest.mark.parametrize(
        "saved",
        [
            pytest.param({"python": "3.13.0", "numpy": "2.5.5"}, id="python-minor"),
            pytest.param({"python": "3.12.10", "numpy": "2.5.6"}, id="package-patch"),
            pytest.param({"python": "3.12.10"}, id="package-missing"),
            pytest.param(None, id="no-versions"),
        ],
    )
    def test_mismatch(self, saved: dict[str, str] | None) -> None:
        assert not versions_match(saved, INSTALLED)


def saved_store(tmp_path: Path, model: Pipeline, **versions: str) -> ModelStore:
    """A ModelStore holding ``model`` whose card claims the given versions."""
    store = ModelStore(tmp_path)
    store.save("lightgbm", model, {"name": "lightgbm"})
    _, card_path = store.paths("lightgbm")
    card = json.loads(card_path.read_text(encoding="utf-8"))
    card["versions"].update(versions)
    card_path.write_text(json.dumps(card), encoding="utf-8")
    return store


class TestModelStore:
    def test_round_trip(
        self, tmp_path: Path, lightgbm_model: Pipeline, roles_parts: dict[str, pd.DataFrame]
    ) -> None:
        store = ModelStore(tmp_path / "models")
        result = lightgbm_result(LIGHTGBM, lightgbm_model, roles_parts["valid"])
        card = lightgbm_card(LIGHTGBM, lightgbm_model, result)
        saved = store.save("lightgbm", lightgbm_model, card)
        assert saved == tmp_path / "models" / "lightgbm.joblib"
        loaded = store.load("lightgbm")
        features, _ = features_and_target(roles_parts["valid"])
        np.testing.assert_array_equal(
            predict_pd(loaded, features), predict_pd(lightgbm_model, features)
        )
        card = store.card("lightgbm")
        assert card["decision"] == "D-14"
        assert card["valid_gini"] == result["valid"]["gini"]
        assert card["feature_names"] == lightgbm_model.named_steps["model"].feature_name_
        assert card["versions"] == installed_versions()

    def test_missing_model_raises(self, tmp_path: Path) -> None:
        with pytest.raises(FileNotFoundError, match=r"credit_risk\.train"):
            ModelStore(tmp_path).load("lightgbm")

    def test_other_package_version_is_refused(
        self, tmp_path: Path, lightgbm_model: Pipeline
    ) -> None:
        store = saved_store(tmp_path, lightgbm_model, lightgbm="0.0.1")
        with pytest.raises(RuntimeError, match=r"0\.0\.1"):
            store.load("lightgbm")

    def test_python_patch_release_loads(self, tmp_path: Path, lightgbm_model: Pipeline) -> None:
        major_minor = ".".join(installed_versions()["python"].split(".")[:2])
        store = saved_store(tmp_path, lightgbm_model, python=f"{major_minor}.999")
        assert isinstance(store.load("lightgbm"), Pipeline)

    def test_other_python_minor_is_refused(self, tmp_path: Path, lightgbm_model: Pipeline) -> None:
        store = saved_store(tmp_path, lightgbm_model, python="2.7.18")
        with pytest.raises(RuntimeError, match=r"2\.7\.18"):
            store.load("lightgbm")
