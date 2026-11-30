"""Tests for credit_risk.explain on synthetic applicants and hand-made SHAP values.

The model tests use the small LightGBM of tests/conftest.py, fitted through the real
``fit_lightgbm`` (native categories, native NaN, early stopping), so the checks cover the same
path as the D-14 model. No Kaggle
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
    decile_profile,
    describe_direction,
    direction_of,
    expit,
    feature_value,
    global_importance,
    logit,
    pick_waterfall_applicants,
    plot_beeswarm,
    plot_waterfall,
    require_aligned,
    shap_rho,
    shift_tail,
    split_usage,
    tail_by_tercile,
    tail_check,
    top_factors,
    write_factors_md,
)
from credit_risk.features import PLACEHOLDER_FLAG
from credit_risk.train import features_and_target, predict_pd

matplotlib.use("Agg")

PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"


@pytest.fixture(scope="module")
def parts(toy_parts: dict[str, pd.DataFrame]) -> dict[str, pd.DataFrame]:
    return toy_parts


@pytest.fixture(scope="module")
def model(toy_model: Pipeline) -> Pipeline:
    return toy_model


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
            overrides={},
        )
        assert dict(names.descriptions) == {
            "DAYS_EMPLOYED": (
                "How many days before the application the person started current employment; "
                "missing for pensioners"
            ),
            "AMT_CREDIT": "Credit amount of the loan",  # stripped, spaces collapsed
            "CREDIT_TO_INCOME": "Loan amount divided by income",
        }

    def test_overrides_replace_the_kaggle_text_before_notes(self, tmp_path: Path) -> None:
        names = FeatureNames.from_csv(
            write_descriptions(tmp_path / "descriptions.csv"),
            engineered={},
            notes={"AMT_CREDIT": "note"},
            overrides={"AMT_CREDIT": "Loan size", "EXT_SOURCE_9": "Score nine"},
        )
        assert names.name("AMT_CREDIT") == "Loan size; note"
        assert names.name("EXT_SOURCE_9") == "Score nine"  # set even without a Kaggle row

    def test_default_overrides_name_the_external_scores(self, tmp_path: Path) -> None:
        names = FeatureNames.from_csv(write_descriptions(tmp_path / "descriptions.csv"))
        for n in (1, 2, 3):
            assert names.name(f"EXT_SOURCE_{n}") == (
                f"External score {n} (normalized; source not disclosed by Home Credit)"
            )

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


class TestAlignment:
    """Feature rows and SHAP rows must be the same applicants in the same order wherever they
    are paired; the plots hand shap bare arrays, so a mismatch would not raise by itself."""

    FRAME = pd.DataFrame({"a": [1.0, 2.0, 3.0], "b": [4.0, 5.0, 6.0]}, index=[11, 12, 13])

    def test_identical_layout_passes(self) -> None:
        require_aligned(self.FRAME * 0.1, self.FRAME)
        require_aligned((self.FRAME * 0.1).loc[12], self.FRAME.loc[12])
        require_aligned((self.FRAME * 0.1)["a"], self.FRAME["a"])

    @pytest.mark.parametrize(
        "shap_values",
        [
            FRAME.iloc[[1, 0, 2]],  # same ids, other order
            FRAME.set_axis([11, 12, 14]),  # another applicant
            FRAME[["b", "a"]],  # columns swapped
            FRAME.iloc[:2],  # a row missing
        ],
    )
    def test_frames_out_of_line_raise(self, shap_values: pd.DataFrame) -> None:
        with pytest.raises(ValueError, match="different"):
            require_aligned(shap_values, self.FRAME)

    def test_rows_of_different_applicants_raise(self) -> None:
        with pytest.raises(ValueError, match="SHAP values are for 12"):
            require_aligned(self.FRAME.loc[12], self.FRAME.loc[13])

    def test_columns_of_different_features_raise(self) -> None:
        with pytest.raises(ValueError, match="SHAP values are for a, feature values for b"):
            require_aligned(self.FRAME["a"], self.FRAME["b"])

    def test_frame_against_series_raises(self) -> None:
        with pytest.raises(ValueError, match="DataFrame"):
            require_aligned(self.FRAME, self.FRAME["a"])

    def test_beeswarm_gets_each_applicants_own_values(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        inputs = pd.DataFrame(
            {"x": [1.0, 2.0, 3.0, 4.0], "y": [10.0, 20.0, 30.0, 40.0]}, index=[104, 101, 103, 102]
        )
        values = inputs * 0.01  # each SHAP value is 1% of its own feature value
        captured = {}

        def fake_beeswarm(explanation, **kwargs):  # type: ignore[no-untyped-def]
            captured["explanation"] = explanation
            import matplotlib.pyplot as plt

            plt.gca()

        monkeypatch.setattr("shap.plots.beeswarm", fake_beeswarm)
        plot_beeswarm(values, inputs, tmp_path / "summary.png")
        explanation = captured["explanation"]
        np.testing.assert_allclose(explanation.values, explanation.data * 0.01)
        assert list(explanation.feature_names) == ["x", "y"]
        with pytest.raises(ValueError, match="different"):
            plot_beeswarm(values, inputs.sort_index(), tmp_path / "summary.png")

    def test_waterfall_gets_the_applicants_own_values(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        inputs = pd.DataFrame({"x": [1.0, 2.0], "y": [np.nan, 5.0]}, index=[7, 8])
        values = pd.DataFrame({"x": [0.3, -0.2], "y": [-0.1, 0.4]}, index=[7, 8])
        captured = {}

        def fake_waterfall(explanation, **kwargs):  # type: ignore[no-untyped-def]
            captured["explanation"] = explanation
            import matplotlib.pyplot as plt

            plt.gca()

        monkeypatch.setattr("shap.plots.waterfall", fake_waterfall)
        plot_waterfall(
            values.loc[8], inputs.loc[8], -2.0, tmp_path / "w.png", title="t", show_values=True
        )
        explanation = captured["explanation"]
        assert list(explanation.feature_names) == ["x", "y"]
        assert explanation.values.tolist() == [-0.2, 0.4]
        assert explanation.data.tolist() == [2.0, 5.0]
        with pytest.raises(ValueError, match="SHAP values are for 8"):
            plot_waterfall(
                values.loc[8], inputs.loc[7], -2.0, tmp_path / "w.png", title="t", show_values=True
            )

    def test_direction_rejects_shap_values_of_other_applicants(self) -> None:
        x = pd.Series([1.0, 2.0, 3.0], index=[1, 2, 3], name="X")
        shap_values = pd.Series([0.1, 0.2, 0.3], index=[3, 2, 1], name="X")
        with pytest.raises(ValueError, match="different"):
            describe_direction("X", x, shap_values)

    def test_explainer_rows_follow_the_input_order(
        self, explainer: ShapExplainer, valid_features: pd.DataFrame
    ) -> None:
        shuffled = valid_features.sample(frac=1.0, random_state=0)
        inputs = explainer.model_inputs(shuffled)
        values, _ = explainer.shap_values(inputs)
        assert inputs.index.equals(shuffled.index)
        require_aligned(values, inputs)
        # The same applicant gets the same SHAP values whatever the order of the frame.
        ordered, _ = explainer.shap_values(explainer.model_inputs(valid_features))
        pd.testing.assert_frame_equal(values.loc[ordered.index], ordered)


class TestTailDirection:
    X = pd.Series(np.arange(1.0, 21.0), name="X")

    def test_rising_trend_whose_top_decile_turns_down(self) -> None:
        shap_values = pd.Series(np.r_[np.linspace(-1, 1, 18), -0.5, -0.6], name="X")
        result = describe_direction("X", self.X, shap_values)
        assert result["rho"] > 0.3
        assert result["top_decile_mean_shap"] == pytest.approx(-0.55)
        assert result["tail_reversal"] is True
        assert result["monotonic"] is False
        assert result["text"] == f"non-monotonic at the tail (rho = {result['rho']:+.2f})"

    def test_falling_trend_whose_top_decile_turns_up_with_days_note(self) -> None:
        shap_values = pd.Series(np.r_[np.linspace(1, -1, 18), 0.5, 0.4], name="DAYS_BIRTH")
        result = describe_direction("DAYS_BIRTH", self.X.rename("DAYS_BIRTH"), shap_values)
        assert result["rho"] < -0.3
        assert result["text"] == (
            f"non-monotonic at the tail (rho = {result['rho']:+.2f}) "
            "(negative days, higher = more recent)"
        )

    def test_tail_with_the_same_sign_stays_monotonic(self) -> None:
        shap_values = pd.Series(np.linspace(-1, 1, 20), name="X")
        result = describe_direction("X", self.X, shap_values)
        assert result["tail_reversal"] is False
        assert result["text"] == "higher -> raises risk (rho = +1.00)"

    def test_weak_rho_is_plain_non_monotonic_even_with_a_reversed_tail(self) -> None:
        shap_values = pd.Series(np.r_[np.tile([0.2, -0.2], 9), 0.05, 0.06], name="X")
        result = describe_direction("X", self.X, shap_values)
        assert -0.3 < result["rho"] < 0  # the top decile's mean SHAP (+0.055) has the other sign
        assert result["tail_reversal"] is False
        assert result["text"].startswith("non-monotonic (rho = ")


class TestTailChecks:
    def test_decile_profile_known_answer(self) -> None:
        x = pd.Series([1.0, 2.0, 3.0, 4.0, np.nan, 6.0], index=list("abcdef"), name="X")
        shap_values = pd.Series([-1.0, -0.5, 0.5, 1.0, 9.0, 2.0], index=list("abcdef"), name="X")
        labels = pd.Series([0, 1, 0, 0, 1, 1], index=list("abcdef"), name="TARGET")
        profile = decile_profile(x, shap_values, labels, n_bins=2)
        assert profile == [
            {"bin": 1, "n_rows": 3, "value_min": 1.0, "value_max": 3.0, "mean_shap": pytest.approx(-1 / 3),
             "share_negative_shap": pytest.approx(2 / 3), "default_rate": pytest.approx(1 / 3)},
            {"bin": 2, "n_rows": 2, "value_min": 4.0, "value_max": 6.0, "mean_shap": 1.5,
             "share_negative_shap": 0.0, "default_rate": 0.5},
        ]
        assert "default_rate" not in decile_profile(x, shap_values, n_bins=2)[0]
        with pytest.raises(ValueError, match="labels"):
            decile_profile(x, shap_values, labels.iloc[::-1], n_bins=2)

    def test_tail_by_tercile_known_answer(self) -> None:
        index = range(10)
        x = pd.Series([1, 2, 3, 4, 5, 6, 7, 8, 9, 10], index=index, dtype=float, name="X")
        shap_values = pd.Series([0.0] * 7 + [-0.3, -0.1, 0.5], index=index, name="X")
        # Terciles of "by" over all ten rows: 1-3 low, 4-6 middle, 7-9 high; row 9 missing.
        by = pd.Series([1, 2, 3, 4, 5, 6, 7, 8, 9, np.nan], index=index, name="BY")
        groups = tail_by_tercile(x, shap_values, by, tail_quantile=0.7)
        # Tail: x >= 7.3, i.e. rows 7, 8, 9 (by = 8, 9, missing).
        assert groups == {
            "T3 high": {"n_rows": 2, "mean_shap": pytest.approx(-0.2)},
            "missing": {"n_rows": 1, "mean_shap": 0.5},
        }

    def test_shift_tail_measures_the_model_not_shap(self) -> None:
        class FakeExplainer:
            """log-odds = -x: higher values are less risky by construction."""

            def log_odds(self, inputs: pd.DataFrame) -> np.ndarray:
                return -inputs["x"].to_numpy(dtype=float)

        inputs = pd.DataFrame({"x": np.arange(1.0, 21.0), "other": 0.0})
        result = shift_tail(FakeExplainer(), inputs, "x")  # type: ignore[arg-type]
        # Tail: x >= 18.1 (19, 20); decile below: 16.2 <= x < 18.1 (17, 18), median 17.5.
        assert result["n_rows"] == 2
        assert result["mean_log_odds_change"] == pytest.approx(((19 - 17.5) + (20 - 17.5)) / 2)
        assert result["share_of_rows_pd_rises"] == 1.0
        assert result["mean_pd_after"] > result["mean_pd_before"]

    def test_tail_check_on_the_toy_model(
        self, explainer: ShapExplainer, parts: dict[str, pd.DataFrame]
    ) -> None:
        features, labels = features_and_target(parts["valid"])
        inputs = explainer.model_inputs(features)
        values, _ = explainer.shap_values(inputs)
        check = tail_check(explainer, inputs, values, labels, "DAYS_BIRTH", by="EXT_SOURCE_3")
        assert sum(b["n_rows"] for b in check["deciles"]) == len(inputs)
        assert sum(g["n_rows"] for g in check["tail_by_EXT_SOURCE_3_tercile"].values()) == (
            check["tail_moved_to_decile_9_median"]["n_rows"]
        )
        json.dumps(check, allow_nan=False)
