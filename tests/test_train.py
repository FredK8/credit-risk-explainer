"""Tests for credit_risk.train on synthetic applicants (no Kaggle data needed)."""

import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LogisticRegression

from credit_risk.split import DataSplit
from credit_risk.train import (
    BASELINE,
    EXPERIMENTS,
    Experiment,
    build_model,
    features_and_target,
    predict_pd,
    run_experiment,
    train_and_valid_rows,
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

    def test_the_three_stage_1_experiments(self) -> None:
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
    """Synthetic train (400 rows) and valid (200 rows) parts with disjoint ids."""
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
