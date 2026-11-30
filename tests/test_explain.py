"""Tests for credit_risk.explain on the toy model and hand-made SHAP values."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from credit_risk.evaluate import gini
from credit_risk.explain import (
    AFFORDABILITY,
    LOWERS_RISK,
    RAISES_RISK,
    AdditivityError,
    FeatureGroup,
    FeatureNames,
    ShapExplainer,
    additivity_error,
    assert_additive,
    check_reported_model,
    direction_of,
    expit,
    feature_value,
    group_shap,
    logit,
    require_aligned,
    top_factors,
)
from credit_risk.train import features_and_target, predict_pd


class TestShapExplainer:
    def test_shap_plus_base_is_the_log_odds(
        self, toy_explainer: ShapExplainer, toy_model: Pipeline, toy_applicants: pd.DataFrame
    ) -> None:
        inputs = toy_explainer.model_inputs(toy_applicants)
        values, base_value = toy_explainer.shap_values(inputs)
        assert values.shape == (300, len(toy_explainer.feature_names))
        assert list(values.columns) == toy_explainer.feature_names
        assert values.index.equals(toy_applicants.index)
        expected = logit(predict_pd(toy_model, toy_applicants))
        np.testing.assert_allclose(values.sum(axis=1) + base_value, expected, atol=1e-9)
        # LightGBM's raw score stops at the best iteration, as the PD does.
        raw = toy_model.named_steps["model"].predict(inputs, raw_score=True)
        np.testing.assert_allclose(values.sum(axis=1) + base_value, raw, atol=1e-9)

    def test_rejects_other_models(self) -> None:
        not_trees = Pipeline([("preprocess", None), ("model", LogisticRegression())])
        with pytest.raises(TypeError, match="LGBMClassifier"):
            ShapExplainer(not_trees, FeatureNames({}))

    def test_rows_follow_the_input_order(
        self, toy_explainer: ShapExplainer, toy_applicants: pd.DataFrame
    ) -> None:
        shuffled = toy_applicants.sample(frac=1.0, random_state=0)
        inputs = toy_explainer.model_inputs(shuffled)
        values, _ = toy_explainer.shap_values(inputs)
        assert inputs.index.equals(shuffled.index)
        require_aligned(values, inputs)
        ordered, _ = toy_explainer.shap_values(toy_explainer.model_inputs(toy_applicants))
        pd.testing.assert_frame_equal(values.loc[ordered.index], ordered)


class TestExplainApplicant:
    def test_directions_match_shap_signs(
        self, toy_explainer: ShapExplainer, toy_applicants: pd.DataFrame
    ) -> None:
        sk_id = int(toy_applicants.index[0])
        explanation = toy_explainer.explain_applicant(sk_id, toy_applicants)
        assert explanation.sk_id == sk_id
        assert len(explanation.factors) == 5
        for factor in explanation.factors:
            expected = RAISES_RISK if factor.shap_value > 0 else LOWERS_RISK
            assert factor.shap_value != 0
            assert factor.direction == expected

    def test_largest_shap_first(
        self, toy_explainer: ShapExplainer, toy_applicants: pd.DataFrame
    ) -> None:
        sk_id = int(toy_applicants.index[7])
        explanation = toy_explainer.explain_applicant(sk_id, toy_applicants)
        inputs = toy_explainer.model_inputs(toy_applicants.loc[[sk_id]])
        values, base_value = toy_explainer.shap_values(inputs)
        largest = values.iloc[0].abs().sort_values(ascending=False).index[:5].tolist()
        assert [factor.feature for factor in explanation.factors] == largest
        sizes = [abs(factor.shap_value) for factor in explanation.factors]
        assert sizes == sorted(sizes, reverse=True)
        # The log-odds add up over all features, not only the five factors.
        assert explanation.base_value == pytest.approx(base_value)
        assert explanation.log_odds == pytest.approx(base_value + values.iloc[0].sum(), abs=1e-9)
        assert explanation.pd == pytest.approx(float(expit(explanation.log_odds)), abs=1e-12)

    def test_values_names_and_json(
        self, toy_explainer: ShapExplainer, toy_applicants: pd.DataFrame
    ) -> None:
        sk_id = int(toy_applicants.index[3])
        explanation = toy_explainer.explain_applicant(sk_id, toy_applicants, top_k=20)
        inputs = toy_explainer.model_inputs(toy_applicants.loc[[sk_id]]).iloc[0]
        for factor in explanation.factors:
            assert factor.value == feature_value(inputs[factor.feature])
            if factor.feature == "EXT_SOURCE_3":
                assert factor.name == "Normalized score from external data source"
            else:
                assert factor.name == factor.feature
        json.dumps([factor.__dict__ for factor in explanation.factors], allow_nan=False)

    def test_unknown_applicant_raises(
        self, toy_explainer: ShapExplainer, toy_applicants: pd.DataFrame
    ) -> None:
        with pytest.raises(KeyError, match="999999"):
            toy_explainer.explain_applicant(999_999, toy_applicants)


class TestFactors:
    def test_direction_follows_the_sign(self) -> None:
        assert direction_of(0.2) == "raises risk"
        assert direction_of(-1e-9) == "lowers risk"

    @pytest.mark.parametrize("value", [0.0, float("nan")])
    def test_zero_or_nan_has_no_direction(self, value: float) -> None:
        with pytest.raises(ValueError, match="no direction"):
            direction_of(value)

    def test_top_factors_known_answer(self) -> None:
        shap_row = pd.Series({"a": 0.5, "b": -0.7, "c": 0.0, "d": 0.5, "e": -0.1})
        input_row = pd.Series(
            {"a": 3, "b": np.nan, "c": 1.0, "d": "Laborers", "e": 0.25}, dtype=object
        )
        names = FeatureNames({"b": "Bee"})
        factors = top_factors(shap_row, input_row, names, top_k=3)
        # |SHAP| 0.7, 0.5, 0.5: the tie between a and d goes to the code "a".
        assert [f.feature for f in factors] == ["b", "a", "d"]
        assert [f.direction for f in factors] == [LOWERS_RISK, RAISES_RISK, RAISES_RISK]
        assert [f.value for f in factors] == [None, 3.0, "Laborers"]
        assert [f.name for f in factors] == ["Bee", "a", "d"]
        # c has a SHAP value of 0, so it is never a factor.
        top_ten = top_factors(shap_row, input_row, names, top_k=10)
        assert [f.feature for f in top_ten] == ["b", "a", "d", "e"]

    def test_top_k_must_be_positive(self) -> None:
        with pytest.raises(ValueError, match="top_k"):
            top_factors(pd.Series({"a": 1.0}), pd.Series({"a": 1.0}), FeatureNames({}), top_k=0)

    def test_factors_are_immutable(self) -> None:
        (factor,) = top_factors(pd.Series({"a": 1.0}), pd.Series({"a": 2.0}), FeatureNames({}))
        with pytest.raises(AttributeError):
            factor.shap_value = 0.0  # type: ignore[misc]

    def test_feature_value(self) -> None:
        assert feature_value(np.nan) is None
        assert feature_value(None) is None
        assert feature_value(pd.NA) is None
        assert feature_value("MISSING") == "MISSING"
        assert feature_value(np.int8(1)) == 1.0
        assert isinstance(feature_value(np.int8(1)), float)


class TestGroups:
    def test_group_is_the_sum_of_its_members(
        self, toy_explainer: ShapExplainer, toy_applicants: pd.DataFrame
    ) -> None:
        inputs = toy_explainer.model_inputs(toy_applicants)
        values, base_value = toy_explainer.shap_values(inputs)
        present = [m for m in AFFORDABILITY.members if m in values.columns]
        assert "AMT_GOODS_PRICE" not in present  # absent from the toy data: skipped
        log_odds = logit(toy_explainer.predict_pd(inputs))
        for position, sk_id in enumerate(values.index):
            grouped = group_shap(values.loc[sk_id], (AFFORDABILITY,))
            member_sum = values.loc[sk_id, present].sum()
            assert grouped[AFFORDABILITY.code] == pytest.approx(member_sum, abs=1e-12)
            assert not set(present) & set(grouped.index)
            assert base_value + grouped.sum() == pytest.approx(log_odds[position], abs=1e-9)

    def test_group_factor_known_answer(self) -> None:
        shap_row = pd.Series({"a": 0.30, "b": -0.05, "c": 0.0, "x": -0.20, "y": 0.10}, name=7)
        input_row = pd.Series(
            {"a": 1.0, "b": 2.0, "c": 3.0, "x": np.nan, "y": "Laborers"}, name=7, dtype=object
        )
        group = FeatureGroup("G", "Group of a, b and c", ("a", "b", "c"))
        names = FeatureNames({"a": "Alpha"})
        factors = top_factors(shap_row, input_row, names, top_k=2, groups=(group,))
        # G = 0.30 - 0.05 + 0 = 0.25 beats x (-0.20); y (0.10) is cut by top_k.
        assert [f.feature for f in factors] == ["G", "x"]
        g = factors[0]
        assert g.name == "Group of a, b and c" and g.value is None and g.direction == "raises risk"
        assert g.shap_value == pytest.approx(0.25)
        # Members by |SHAP| with their own values; c (SHAP 0) is left out.
        assert [(m.feature, m.shap_value, m.direction, m.value) for m in g.members] == [
            ("a", 0.30, "raises risk", 1.0),
            ("b", -0.05, "lowers risk", 2.0),
        ]
        assert g.members[0].name == "Alpha"
        assert factors[1].members == ()

    def test_cancelled_group_is_not_a_factor(self) -> None:
        shap_row = pd.Series({"a": 0.2, "b": -0.2, "x": 0.1})
        input_row = pd.Series({"a": 1.0, "b": 1.0, "x": 1.0})
        group = FeatureGroup("G", "G", ("a", "b"))
        factors = top_factors(shap_row, input_row, FeatureNames({}), top_k=5, groups=(group,))
        assert [f.feature for f in factors] == ["x"]

    def test_invalid_groups_raise(self) -> None:
        shap_row = pd.Series({"a": 0.1, "b": 0.2, "G": 0.3})
        with pytest.raises(ValueError, match="also a feature"):
            group_shap(shap_row, (FeatureGroup("G", "G", ("a",)),))
        overlapping = (FeatureGroup("H", "H", ("a",)), FeatureGroup("K", "K", ("a", "b")))
        with pytest.raises(ValueError, match="more than one group"):
            group_shap(shap_row, overlapping)
        with pytest.raises(ValueError, match="no members"):
            FeatureGroup("H", "H", ())
        with pytest.raises(ValueError, match="twice"):
            FeatureGroup("H", "H", ("a", "a"))


class TestAdditivity:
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
    def test_application_rows_notes_and_engineered(self, tmp_path: Path) -> None:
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

    def test_overrides_come_before_notes(self, tmp_path: Path) -> None:
        names = FeatureNames.from_csv(
            write_descriptions(tmp_path / "descriptions.csv"),
            engineered={},
            notes={"AMT_CREDIT": "note"},
            overrides={"AMT_CREDIT": "Loan size", "EXT_SOURCE_9": "Score nine"},
        )
        assert names.name("AMT_CREDIT") == "Loan size; note"
        assert names.name("EXT_SOURCE_9") == "Score nine"  # set even without a Kaggle row

    def test_default_overrides_name_the_scores(self, tmp_path: Path) -> None:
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


def test_check_reported_model(toy_model: Pipeline, toy_parts: dict[str, pd.DataFrame]) -> None:
    x_valid, y_valid = features_and_target(toy_parts["valid"])
    reported = gini(y_valid, predict_pd(toy_model, x_valid))
    metrics = {"lightgbm": {"valid": {"gini": reported}}}
    check = check_reported_model(toy_model, x_valid, y_valid, metrics)
    assert check == {"model": reported, "metrics_json": reported}
    stale = {"lightgbm": {"valid": {"gini": reported + 0.01}}}
    with pytest.raises(RuntimeError, match="rerun"):
        check_reported_model(toy_model, x_valid, y_valid, stale)


class TestRequireAligned:
    FRAME = pd.DataFrame({"a": [1.0, 2.0, 3.0], "b": [4.0, 5.0, 6.0]}, index=[11, 12, 13])

    def test_identical_layout_passes(self) -> None:
        require_aligned(self.FRAME * 0.1, self.FRAME)
        require_aligned((self.FRAME * 0.1).loc[12], self.FRAME.loc[12])
        require_aligned((self.FRAME * 0.1)["a"], self.FRAME["a"])

    @pytest.mark.parametrize(
        "shap_values",
        [
            pytest.param(FRAME.iloc[[1, 0, 2]], id="other-order"),
            pytest.param(FRAME.set_axis([11, 12, 14]), id="other-applicant"),
            pytest.param(FRAME[["b", "a"]], id="columns-swapped"),
            pytest.param(FRAME.iloc[:2], id="row-missing"),
        ],
    )
    def test_frames_out_of_line_raise(self, shap_values: pd.DataFrame) -> None:
        with pytest.raises(ValueError, match="different"):
            require_aligned(shap_values, self.FRAME)

    def test_rows_of_other_applicants_raise(self) -> None:
        with pytest.raises(ValueError, match="SHAP values are for 12"):
            require_aligned(self.FRAME.loc[12], self.FRAME.loc[13])

    def test_columns_of_other_features_raise(self) -> None:
        with pytest.raises(ValueError, match="SHAP values are for a, feature values for b"):
            require_aligned(self.FRAME["a"], self.FRAME["b"])

    def test_frame_against_series_raises(self) -> None:
        with pytest.raises(ValueError, match="DataFrame"):
            require_aligned(self.FRAME, self.FRAME["a"])
