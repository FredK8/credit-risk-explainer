"""Tests for credit_risk.explain on synthetic applicants and hand-made SHAP values.

The model tests fit a small LightGBM through the real ``fit_lightgbm`` (native categories,
native NaN, early stopping), so the checks cover the same path as the D-14 model. No Kaggle
data is needed. Figures run on the non-interactive Agg backend; only the PNG file is checked.
"""

import json
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from credit_risk.explain import (
    LOWERS_RISK,
    RAISES_RISK,
    AdditivityError,
    FeatureNames,
    ShapExplainer,
    WaterfallTarget,
    additivity_error,
    assert_additive,
    check_reported_model,
    credit_split,
    describe_direction,
    direction_of,
    expit,
    feature_value,
    global_importance,
    logit,
    pick_waterfall_applicants,
    plot_beeswarm,
    plot_waterfall,
    shap_rho,
    split_usage,
    top_factors,
    write_factors_md,
)
from credit_risk.features import PLACEHOLDER_FLAG
from credit_risk.train import LIGHTGBM, features_and_target, fit_lightgbm, predict_pd

matplotlib.use("Agg")

PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"


def synthetic_applications(n_rows: int, seed: int, first_id: int) -> pd.DataFrame:
    """Made-up applicants whose risk depends on several features, with gaps and placeholders."""
    rng = np.random.default_rng(seed)
    ext = rng.uniform(0, 1, n_rows)
    age = -rng.integers(7_000, 25_000, n_rows)
    income = rng.uniform(1e5, 3e5, n_rows)
    credit = rng.uniform(2e5, 9e5, n_rows)
    annuity = credit / rng.uniform(10, 30, n_rows)
    placeholder = rng.uniform(size=n_rows) < 0.2
    occupation = rng.choice(np.array(["Laborers", "Drivers", "Managers", None], dtype=object), n_rows)
    log_odds = (
        -2.0
        - 3.0 * (ext - 0.5)
        + 0.4 * (credit / income - 3.0)
        + 0.6 * (occupation == "Laborers")
        - 0.5 * placeholder
        + (age + 16_000) / 8_000
    )
    target = rng.binomial(1, 1 / (1 + np.exp(-log_odds)))
    return pd.DataFrame(
        {
            "SK_ID_CURR": np.arange(first_id, first_id + n_rows),
            "TARGET": target.astype("int8"),
            "CODE_GENDER": pd.array(rng.choice(["M", "F"], n_rows), dtype="str"),
            "EXT_SOURCE_3": np.where(rng.uniform(size=n_rows) < 0.2, np.nan, ext),
            "DAYS_BIRTH": age,
            "DAYS_EMPLOYED": np.where(placeholder, 365243, -rng.integers(100, 10_000, n_rows)),
            "AMT_INCOME_TOTAL": income,
            "AMT_CREDIT": credit,
            "AMT_ANNUITY": annuity,
            "OCCUPATION_TYPE": pd.array(occupation, dtype="str"),
            "ORGANIZATION_TYPE": pd.array(
                rng.choice(["Trade: type 7", "Business Entity Type 3", "XNA"], n_rows), dtype="str"
            ),
        }
    )


@pytest.fixture(scope="module")
def parts() -> dict[str, pd.DataFrame]:
    return {
        "fit": synthetic_applications(3000, seed=21, first_id=1),
        "early_stopping": synthetic_applications(800, seed=22, first_id=10_000),
        "valid": synthetic_applications(300, seed=23, first_id=20_000),
    }


@pytest.fixture(scope="module")
def model(parts: dict[str, pd.DataFrame]) -> Pipeline:
    return fit_lightgbm(LIGHTGBM, parts["fit"], parts["early_stopping"])


@pytest.fixture(scope="module")
def names() -> FeatureNames:
    return FeatureNames({"EXT_SOURCE_3": "Normalized score from external data source"})


@pytest.fixture(scope="module")
def explainer(model: Pipeline, names: FeatureNames) -> ShapExplainer:
    return ShapExplainer(model, names)


@pytest.fixture(scope="module")
def valid_features(parts: dict[str, pd.DataFrame]) -> pd.DataFrame:
    features, _ = features_and_target(parts["valid"])
    return features


class TestAdditivityOnAToyModel:
    def test_shap_plus_base_equals_the_models_log_odds(
        self, explainer: ShapExplainer, model: Pipeline, valid_features: pd.DataFrame
    ) -> None:
        inputs = explainer.model_inputs(valid_features)
        values, base_value = explainer.shap_values(inputs)
        assert values.shape == (300, len(explainer.feature_names))
        assert list(values.columns) == explainer.feature_names
        assert values.index.equals(valid_features.index)
        # The pipeline's own PD, through its own predict_proba, on the raw features.
        expected = logit(predict_pd(model, valid_features))
        np.testing.assert_allclose(values.sum(axis=1) + base_value, expected, atol=1e-9)
        # And LightGBM's raw score, which early stopping limits to the best iteration.
        raw = model.named_steps["model"].predict(inputs, raw_score=True)
        np.testing.assert_allclose(values.sum(axis=1) + base_value, raw, atol=1e-9)

    def test_rejects_a_model_that_is_not_lightgbm(self, names: FeatureNames) -> None:
        not_trees = Pipeline([("preprocess", None), ("model", LogisticRegression())])
        with pytest.raises(TypeError, match="LGBMClassifier"):
            ShapExplainer(not_trees, names)


class TestExplainApplicant:
    def test_five_factors_whose_directions_match_their_shap_signs(
        self, explainer: ShapExplainer, valid_features: pd.DataFrame
    ) -> None:
        sk_id = int(valid_features.index[0])
        explanation = explainer.explain_applicant(sk_id, valid_features)
        assert explanation.sk_id == sk_id
        assert len(explanation.factors) == 5
        for factor in explanation.factors:
            expected = RAISES_RISK if factor.shap_value > 0 else LOWERS_RISK
            assert factor.shap_value != 0
            assert factor.direction == expected

    def test_factors_are_the_largest_shap_values_largest_first(
        self, explainer: ShapExplainer, valid_features: pd.DataFrame
    ) -> None:
        sk_id = int(valid_features.index[7])
        explanation = explainer.explain_applicant(sk_id, valid_features)
        inputs = explainer.model_inputs(valid_features.loc[[sk_id]])
        values, base_value = explainer.shap_values(inputs)
        largest = values.iloc[0].abs().sort_values(ascending=False).index[:5].tolist()
        assert [factor.feature for factor in explanation.factors] == largest
        sizes = [abs(factor.shap_value) for factor in explanation.factors]
        assert sizes == sorted(sizes, reverse=True)
        # The PD is the model's, and the log-odds add up over all features, not only the factors.
        assert explanation.base_value == pytest.approx(base_value)
        assert explanation.log_odds == pytest.approx(base_value + values.iloc[0].sum(), abs=1e-9)
        assert explanation.pd == pytest.approx(float(expit(explanation.log_odds)), abs=1e-12)

    def test_values_names_and_json(
        self, explainer: ShapExplainer, valid_features: pd.DataFrame
    ) -> None:
        sk_id = int(valid_features.index[3])
        explanation = explainer.explain_applicant(sk_id, valid_features, top_k=20)
        inputs = explainer.model_inputs(valid_features.loc[[sk_id]]).iloc[0]
        for factor in explanation.factors:
            assert factor.value == feature_value(inputs[factor.feature])
            if factor.feature == "EXT_SOURCE_3":
                assert factor.name == "Normalized score from external data source"
            else:
                assert factor.name == factor.feature  # no description: the code itself
        json.dumps([factor.__dict__ for factor in explanation.factors], allow_nan=False)

    def test_unknown_applicant_raises(
        self, explainer: ShapExplainer, valid_features: pd.DataFrame
    ) -> None:
        with pytest.raises(KeyError, match="999999"):
            explainer.explain_applicant(999_999, valid_features)


class TestDirectionAndFactors:
    def test_direction_follows_the_sign(self) -> None:
        assert direction_of(0.2) == "raises risk"
        assert direction_of(-1e-9) == "lowers risk"

    @pytest.mark.parametrize("value", [0.0, float("nan")])
    def test_zero_or_nan_has_no_direction(self, value: float) -> None:
        with pytest.raises(ValueError, match="no direction"):
            direction_of(value)

    def test_top_factors_on_hand_made_values(self) -> None:
        shap_row = pd.Series({"a": 0.5, "b": -0.7, "c": 0.0, "d": 0.5, "e": -0.1})
        input_row = pd.Series({"a": 3, "b": np.nan, "c": 1.0, "d": "Laborers", "e": 0.25}, dtype=object)
        names = FeatureNames({"b": "Bee"})
        factors = top_factors(shap_row, input_row, names, top_k=3)
        # |SHAP| order 0.7, 0.5, 0.5; the tie between a and d goes to the code "a".
        assert [f.feature for f in factors] == ["b", "a", "d"]
        assert [f.direction for f in factors] == [LOWERS_RISK, RAISES_RISK, RAISES_RISK]
        assert [f.value for f in factors] == [None, 3.0, "Laborers"]
        assert [f.name for f in factors] == ["Bee", "a", "d"]
        # c has a SHAP value of 0, so it never becomes a factor, even when more are asked for.
        assert [f.feature for f in top_factors(shap_row, input_row, names, top_k=10)] == [
            "b",
            "a",
            "d",
            "e",
        ]

    def test_top_k_must_be_positive(self) -> None:
        with pytest.raises(ValueError, match="top_k"):
            top_factors(pd.Series({"a": 1.0}), pd.Series({"a": 1.0}), FeatureNames({}), top_k=0)

    def test_factors_are_immutable(self) -> None:
        (factor,) = top_factors(pd.Series({"a": 1.0}), pd.Series({"a": 2.0}), FeatureNames({}))
        with pytest.raises(AttributeError):
            factor.shap_value = 0.0  # type: ignore[misc]


class TestAssertAdditive:
    def test_exact_sum_passes(self) -> None:
        values = pd.DataFrame({"a": [0.5, -1.0], "b": [0.25, 0.0]})
        assert assert_additive(values, -2.0, [-1.25, -3.0]) == 0.0

    def test_gap_above_tolerance_raises(self) -> None:
        values = pd.DataFrame({"a": [0.5, -1.0], "b": [0.25, 0.0]})
        assert additivity_error(values, -2.0, [-1.25, -3.001]) == pytest.approx(0.001)
        with pytest.raises(AdditivityError, match="differ"):
            assert_additive(values, -2.0, [-1.25, -3.001])

    def test_nan_raises(self) -> None:
        values = pd.DataFrame({"a": [np.nan]})
        with pytest.raises(AdditivityError):
            assert_additive(values, 0.0, [0.0])

    def test_wrong_length_raises(self) -> None:
        with pytest.raises(ValueError, match="log-odds"):
            additivity_error(pd.DataFrame({"a": [1.0, 2.0]}), 0.0, [1.0])

    def test_logit_and_expit_invert_each_other(self) -> None:
        p = np.array([1e-6, 0.08, 0.5, 0.9])
        np.testing.assert_allclose(expit(logit(p)), p, rtol=1e-12)
        assert float(logit([0.5])[0]) == 0.0


def write_descriptions(path: Path) -> Path:
    """A tiny HomeCredit_columns_description.csv in the Kaggle layout."""
    pd.DataFrame(
        {
            "Unnamed: 0": [1, 2, 3, 4],
            "Table": [
                "application_{train|test}.csv",
                "application_{train|test}.csv",
                "previous_application.csv",
                "bureau.csv",
            ],
            "Row": ["DAYS_EMPLOYED", " AMT_CREDIT ", "AMT_CREDIT", "CREDIT_DAY_OVERDUE"],
            "Description": [
                "How many days before the application the person started current employment",
                "Credit  amount of\nthe loan ",
                "Final credit amount on the previous application",
                "Days past due",
            ],
            "Special": ["time only relative to the application", None, None, None],
        }
    ).to_csv(path, index=False)
    return path


class TestFeatureNames:
    def test_reads_only_the_application_table_with_notes_and_engineered(self, tmp_path: Path) -> None:
        names = FeatureNames.from_csv(
            write_descriptions(tmp_path / "descriptions.csv"),
            engineered={"CREDIT_TO_INCOME": "Loan amount divided by income"},
            notes={"DAYS_EMPLOYED": "missing for pensioners", "NOT_THERE": "ignored"},
        )
        assert dict(names.descriptions) == {
            "DAYS_EMPLOYED": (
                "How many days before the application the person started current employment; "
                "missing for pensioners"
            ),
            "AMT_CREDIT": "Credit amount of the loan",  # stripped, spaces collapsed
            "CREDIT_TO_INCOME": "Loan amount divided by income",
        }

    def test_name_falls_back_to_the_code(self) -> None:
        names = FeatureNames({"A": "Alpha"})
        assert names.name("A") == "Alpha"
        assert names.name("BUREAU_X") == "BUREAU_X"
        assert names.undescribed(["A", "BUREAU_X", "C"]) == ["BUREAU_X", "C"]

    def test_descriptions_are_a_read_only_copy(self) -> None:
        source = {"A": "Alpha"}
        names = FeatureNames(source)
        source["A"] = "changed"
        assert names.name("A") == "Alpha"
        with pytest.raises(TypeError):
            names.descriptions["A"] = "x"  # type: ignore[index]

    def test_repeated_column_raises(self, tmp_path: Path) -> None:
        path = tmp_path / "descriptions.csv"
        pd.DataFrame(
            {
                "Table": ["application_{train|test}.csv"] * 2,
                "Row": ["A", "A"],
                "Description": ["one", "two"],
            }
        ).to_csv(path, index=False)
        with pytest.raises(ValueError, match="repeated"):
            FeatureNames.from_csv(path)


class TestGlobalSummaries:
    def test_global_importance_is_mean_abs_shap_largest_first(self) -> None:
        values = pd.DataFrame({"b": [1.0, -1.0], "a": [-1.0, 1.0], "c": [0.5, -2.5]})
        importance = global_importance(values)
        # c: 1.5; a and b: 1.0 each, the tie goes to "a".
        assert importance.index.tolist() == ["c", "a", "b"]
        assert importance.tolist() == [1.5, 1.0, 1.0]

    def test_numeric_direction_rising_falling_and_non_monotonic(self) -> None:
        x = pd.Series([1.0, 2.0, 3.0, 4.0, 5.0, np.nan])
        rising = describe_direction("X", x, pd.Series([-2.0, -1.0, 0.0, 1.0, 2.0, 9.0]))
        assert rising["text"] == "higher -> raises risk (rho = +1.00)"
        assert rising["rho"] == pytest.approx(1.0)  # the NaN row is left out
        falling = describe_direction("X", x, pd.Series([2.0, 1.0, 0.0, -1.0, -2.0, 0.0]))
        assert falling["text"] == "higher -> lowers risk (rho = -1.00)"
        # A U shape: SHAP high at both ends, rho = 0.
        u_shape = describe_direction("X", x, pd.Series([1.0, -0.5, -1.0, -0.5, 1.0, 0.0]))
        assert u_shape["rho"] == pytest.approx(0.0, abs=1e-12)
        assert u_shape["text"].startswith("non-monotonic (rho = ")
        assert u_shape["monotonic"] is False

    def test_rho_just_below_the_threshold_is_non_monotonic(self) -> None:
        x = pd.Series([1.0, 2.0, 3.0, 4.0])
        # SHAP ranks 1, 4, 3, 2: sum of squared rank gaps 8, rho = 1 - 6 * 8 / (4 * 15) = 0.2.
        shap_values = pd.Series([-1.0, 1.0, 0.5, 0.0])
        result = describe_direction("X", x, shap_values)
        assert result["rho"] == pytest.approx(0.2)
        assert result["text"].startswith("non-monotonic")

    def test_days_columns_get_a_note(self) -> None:
        result = describe_direction(
            "DAYS_BIRTH", pd.Series([-20000.0, -15000.0, -9000.0]), pd.Series([-0.3, 0.0, 0.4])
        )
        assert result["text"] == (
            "higher -> raises risk (rho = +1.00) (negative days, higher = more recent)"
        )

    def test_categorical_direction_ignores_rare_categories(self) -> None:
        values = pd.Series(
            pd.Categorical(["A"] * 3 + ["B"] * 3 + ["C"], categories=["A", "B", "C", "MISSING"])
        )
        shap_values = pd.Series([0.2, 0.4, 0.3, -0.1, -0.3, -0.2, 5.0])
        result = describe_direction("X", values, shap_values, min_category_rows=3)
        assert result["highest"] == {"category": "A", "mean_shap": pytest.approx(0.3)}
        assert result["lowest"] == {"category": "B", "mean_shap": pytest.approx(-0.2)}
        assert result["text"] == "by category: highest risk 'A' (mean SHAP +0.30), lowest 'B' (-0.20)"
        too_few = describe_direction("X", values, shap_values, min_category_rows=4)
        assert "fewer than two categories" in too_few["text"]

    def test_credit_split_known_answer(self) -> None:
        values = pd.DataFrame({"a": [1.0, -1.0, 2.0, -2.0], "b": [1.0, 1.0, 1.0, 1.0], "z": 0.0})
        split = credit_split(values, ["a", "b", "not_in_model"])
        assert split["n_rows"] == 4
        assert split["features"] == {
            "a": {"mean_shap": 0.0, "mean_abs_shap": 1.5, "share_of_group": 0.6},
            "b": {"mean_shap": 1.0, "mean_abs_shap": 1.0, "share_of_group": 0.4},
        }
        # Row sums a + b: 2, 0, 3, -1, so mean |sum| = 1.5 against 1.5 + 1.0 apart.
        assert split["group"] == {"sum_of_mean_abs_shap": 2.5, "mean_abs_of_summed_shap": 1.5}

    def test_opposite_pushes_cancel_in_the_group_sum(self) -> None:
        values = pd.DataFrame({"credit": [0.4, -0.2, 0.3], "goods": [-0.4, 0.2, -0.3]})
        group = credit_split(values, ["credit", "goods"])["group"]
        assert group["sum_of_mean_abs_shap"] == pytest.approx(0.6)
        assert group["mean_abs_of_summed_shap"] == 0.0
        assert shap_rho(values, ["credit", "goods"]) == pytest.approx(-1.0)
        assert shap_rho(values, ["credit", "not_in_model"]) is None

    def test_split_usage_matches_the_booster(self, model: Pipeline) -> None:
        booster = model.named_steps["model"]
        usage = split_usage(booster, ["EXT_SOURCE_3", PLACEHOLDER_FLAG, "not_in_model"])
        assert set(usage) == {"EXT_SOURCE_3", PLACEHOLDER_FLAG}
        names = booster.booster_.feature_name()
        splits = booster.booster_.feature_importance(importance_type="split")
        assert usage["EXT_SOURCE_3"]["splits"] == int(splits[names.index("EXT_SOURCE_3")]) > 0


class TestWaterfallApplicants:
    def test_closest_pd_to_each_target_with_ties_to_the_smallest_id(self) -> None:
        pd_by_id = pd.Series([0.02, 0.09, 0.11, 0.30, 0.01], index=[5, 4, 3, 2, 1])
        targets = (
            WaterfallTarget("low", "low", pd_level=0.0),
            WaterfallTarget("mid", "mid", pd_level=0.10),  # 0.09 and 0.11 are equally close
            WaterfallTarget("top", "top", pd_quantile=1.0),
        )
        picked = pick_waterfall_applicants(pd_by_id, targets)
        assert picked["low"] == {"sk_id": 1, "pd": 0.01, "target_pd": 0.0}
        assert picked["mid"]["sk_id"] == 3  # ids 3 and 4 tie on distance up to rounding
        assert picked["top"] == {"sk_id": 2, "pd": 0.30, "target_pd": 0.30}

    def test_exact_tie_goes_to_the_smallest_id(self) -> None:
        pd_by_id = pd.Series([0.5, 0.5], index=[9, 2])
        picked = pick_waterfall_applicants(pd_by_id, (WaterfallTarget("x", "x", pd_level=0.5),))
        assert picked["x"]["sk_id"] == 2

    def test_target_needs_exactly_one_level(self) -> None:
        with pytest.raises(ValueError, match="exactly one"):
            WaterfallTarget("x", "x")
        with pytest.raises(ValueError, match="exactly one"):
            WaterfallTarget("x", "x", pd_quantile=0.5, pd_level=0.1)


class TestFigures:
    def test_beeswarm_writes_a_png_and_restores_the_global_rng(
        self, tmp_path: Path, explainer: ShapExplainer, valid_features: pd.DataFrame
    ) -> None:
        inputs = explainer.model_inputs(valid_features)
        values, _ = explainer.shap_values(inputs)
        np.random.seed(123)
        before = np.random.get_state()[1].copy()
        path = plot_beeswarm(values, inputs, tmp_path / "summary.png", max_display=5)
        assert path.read_bytes().startswith(PNG_SIGNATURE)
        np.testing.assert_array_equal(np.random.get_state()[1], before)

    @pytest.mark.parametrize("show_values", [True, False])
    def test_waterfall_writes_a_png(
        self,
        tmp_path: Path,
        explainer: ShapExplainer,
        valid_features: pd.DataFrame,
        show_values: bool,
    ) -> None:
        inputs = explainer.model_inputs(valid_features.iloc[:1])
        values, base_value = explainer.shap_values(inputs)
        path = plot_waterfall(
            values.iloc[0],
            inputs.iloc[0],
            base_value,
            tmp_path / "waterfall.png",
            title="Toy",
            show_values=show_values,
        )
        assert path.read_bytes().startswith(PNG_SIGNATURE)

    def test_non_png_path_raises(self, tmp_path: Path) -> None:
        values = pd.DataFrame({"a": [0.1]})
        with pytest.raises(ValueError, match=".png"):
            plot_beeswarm(values, values, tmp_path / "summary.svg")


class TestFactorsMd:
    ENTRIES = (
        {"feature": "EXT_SOURCE_3", "name": "Score | external", "mean_abs_shap": 0.4,
         "direction_text": "higher -> lowers risk (rho = -0.95)"},
        {"feature": "DAYS_BIRTH", "name": "Age in days", "mean_abs_shap": 0.1,
         "direction_text": "non-monotonic (rho = +0.10)"},
    )

    def test_table_with_an_empty_interpretation_column(self, tmp_path: Path) -> None:
        path = write_factors_md(self.ENTRIES, tmp_path / "factors.md", n_rows=46127)
        lines = path.read_text(encoding="utf-8").splitlines()
        assert "| Rank | Feature | Description | Mean abs SHAP | Direction | Economic interpretation |" in lines
        assert (
            "| 1 | `EXT_SOURCE_3` | Score \\| external | 0.4000 | higher -> lowers risk (rho = -0.95) |  |"
            in lines
        )
        assert "| 2 | `DAYS_BIRTH` | Age in days | 0.1000 | non-monotonic (rho = +0.10) |  |" in lines
        assert any("46,127 valid applicants" in line for line in lines)

    def test_a_rerun_keeps_text_written_in_the_interpretation_column(self, tmp_path: Path) -> None:
        path = write_factors_md(self.ENTRIES, tmp_path / "factors.md", n_rows=10)
        text = path.read_text(encoding="utf-8").replace(
            "(rho = +0.10) |  |", "(rho = +0.10) | Younger applicants default more |"
        )
        path.write_text(text, encoding="utf-8")
        write_factors_md(self.ENTRIES, path, n_rows=10)
        lines = path.read_text(encoding="utf-8").splitlines()
        assert "| 2 | `DAYS_BIRTH` | Age in days | 0.1000 | non-monotonic (rho = +0.10) | Younger applicants default more |" in lines
        assert any(line.startswith("| 1 | `EXT_SOURCE_3`") and line.endswith("|  |") for line in lines)


class TestReportedModelCheck:
    def test_matching_gini_passes_and_a_different_one_raises(
        self, model: Pipeline, parts: dict[str, pd.DataFrame]
    ) -> None:
        x_valid, y_valid = features_and_target(parts["valid"])
        from credit_risk.evaluate import gini

        reported = gini(y_valid, predict_pd(model, x_valid))
        check = check_reported_model(model, x_valid, y_valid, {"lightgbm": {"valid": {"gini": reported}}})
        assert check == {"model": reported, "metrics_json": reported}
        with pytest.raises(RuntimeError, match="rerun"):
            check_reported_model(model, x_valid, y_valid, {"lightgbm": {"valid": {"gini": reported + 0.01}}})


def test_feature_value_conversion() -> None:
    assert feature_value(np.nan) is None
    assert feature_value(None) is None
    assert feature_value(pd.NA) is None
    assert feature_value("MISSING") == "MISSING"
    assert feature_value(np.int8(1)) == 1.0 and isinstance(feature_value(np.int8(1)), float)
