"""Tests for credit_risk.diagnostics on hand-made SHAP values and the toy model."""

import json

import numpy as np
import pandas as pd
import pytest
from sklearn.pipeline import Pipeline

from credit_risk.diagnostics import (
    credit_split,
    decile_profile,
    describe_direction,
    global_importance,
    shap_rho,
    shift_tail,
    split_usage,
    tail_by_tercile,
    tail_check,
)
from credit_risk.explain import ShapExplainer
from credit_risk.features import PLACEHOLDER_FLAG
from credit_risk.train import features_and_target


def test_global_importance_known_answer() -> None:
    values = pd.DataFrame({"b": [1.0, -1.0], "a": [-1.0, 1.0], "c": [0.5, -2.5]})
    importance = global_importance(values)
    # c: 1.5; a and b: 1.0 each, the tie goes to "a".
    assert importance.index.tolist() == ["c", "a", "b"]
    assert importance.tolist() == [1.5, 1.0, 1.0]


class TestDescribeDirection:
    def test_rising_falling_and_u_shape(self) -> None:
        x = pd.Series([1.0, 2.0, 3.0, 4.0, 5.0, np.nan])
        rising = describe_direction("X", x, pd.Series([-2.0, -1.0, 0.0, 1.0, 2.0, 9.0]))
        assert rising["text"] == "higher -> raises risk (rho = +1.00)"
        assert rising["rho"] == pytest.approx(1.0)  # the NaN row is left out
        falling = describe_direction("X", x, pd.Series([2.0, 1.0, 0.0, -1.0, -2.0, 0.0]))
        assert falling["text"] == "higher -> lowers risk (rho = -1.00)"
        u_shape = describe_direction("X", x, pd.Series([1.0, -0.5, -1.0, -0.5, 1.0, 0.0]))
        assert u_shape["rho"] == pytest.approx(0.0, abs=1e-12)
        assert u_shape["text"].startswith("non-monotonic (rho = ")
        assert u_shape["monotonic"] is False

    def test_rho_below_the_threshold(self) -> None:
        x = pd.Series([1.0, 2.0, 3.0, 4.0])
        # SHAP ranks 1, 4, 3, 2: squared rank gaps sum to 8, rho = 1 - 6 * 8 / (4 * 15) = 0.2.
        result = describe_direction("X", x, pd.Series([-1.0, 1.0, 0.5, 0.0]))
        assert result["rho"] == pytest.approx(0.2)
        assert result["text"].startswith("non-monotonic")

    def test_days_columns_get_a_note(self) -> None:
        result = describe_direction(
            "DAYS_BIRTH", pd.Series([-20000.0, -15000.0, -9000.0]), pd.Series([-0.3, 0.0, 0.4])
        )
        assert result["text"] == (
            "higher -> raises risk (rho = +1.00) (negative days, higher = more recent)"
        )

    def test_rare_categories_are_ignored(self) -> None:
        values = pd.Series(
            pd.Categorical(["A"] * 3 + ["B"] * 3 + ["C"], categories=["A", "B", "C", "MISSING"])
        )
        shap_values = pd.Series([0.2, 0.4, 0.3, -0.1, -0.3, -0.2, 5.0])
        result = describe_direction("X", values, shap_values, min_category_rows=3)
        assert result["highest"] == {"category": "A", "mean_shap": pytest.approx(0.3)}
        assert result["lowest"] == {"category": "B", "mean_shap": pytest.approx(-0.2)}
        assert result["text"] == (
            "by category: highest risk 'A' (mean SHAP +0.30), lowest 'B' (-0.20)"
        )
        too_few = describe_direction("X", values, shap_values, min_category_rows=4)
        assert "fewer than two categories" in too_few["text"]

    def test_shap_values_of_other_applicants_raise(self) -> None:
        x = pd.Series([1.0, 2.0, 3.0], index=[1, 2, 3], name="X")
        shap_values = pd.Series([0.1, 0.2, 0.3], index=[3, 2, 1], name="X")
        with pytest.raises(ValueError, match="different"):
            describe_direction("X", x, shap_values)


class TestTailDirection:
    X = pd.Series(np.arange(1.0, 21.0), name="X")

    def test_rising_trend_turning_down(self) -> None:
        shap_values = pd.Series(np.r_[np.linspace(-1, 1, 18), -0.5, -0.6], name="X")
        result = describe_direction("X", self.X, shap_values)
        assert result["rho"] > 0.3
        assert result["top_decile_mean_shap"] == pytest.approx(-0.55)
        assert result["tail_reversal"] is True
        assert result["monotonic"] is False
        assert result["text"] == f"non-monotonic at the tail (rho = {result['rho']:+.2f})"

    def test_falling_trend_turning_up(self) -> None:
        shap_values = pd.Series(np.r_[np.linspace(1, -1, 18), 0.5, 0.4], name="DAYS_BIRTH")
        result = describe_direction("DAYS_BIRTH", self.X.rename("DAYS_BIRTH"), shap_values)
        assert result["rho"] < -0.3
        assert result["text"] == (
            f"non-monotonic at the tail (rho = {result['rho']:+.2f}) "
            "(negative days, higher = more recent)"
        )

    def test_tail_with_the_same_sign(self) -> None:
        shap_values = pd.Series(np.linspace(-1, 1, 20), name="X")
        result = describe_direction("X", self.X, shap_values)
        assert result["tail_reversal"] is False
        assert result["text"] == "higher -> raises risk (rho = +1.00)"

    def test_weak_rho_with_a_reversed_tail(self) -> None:
        shap_values = pd.Series(np.r_[np.tile([0.2, -0.2], 9), 0.05, 0.06], name="X")
        result = describe_direction("X", self.X, shap_values)
        assert -0.3 < result["rho"] < 0  # the top decile's mean SHAP (+0.055) has the other sign
        assert result["tail_reversal"] is False
        assert result["text"].startswith("non-monotonic (rho = ")


class TestCreditSplit:
    def test_known_answer(self) -> None:
        values = pd.DataFrame({"a": [1.0, -1.0, 2.0, -2.0], "b": [1.0, 1.0, 1.0, 1.0], "z": 0.0})
        split = credit_split(values, ["a", "b", "not_in_model"])
        assert split["n_rows"] == 4
        assert split["features"] == {
            "a": {"mean_shap": 0.0, "mean_abs_shap": 1.5, "share_of_group": 0.6},
            "b": {"mean_shap": 1.0, "mean_abs_shap": 1.0, "share_of_group": 0.4},
        }
        # Row sums a + b: 2, 0, 3, -1, so mean |sum| = 1.5 against 1.5 + 1.0 apart.
        assert split["group"] == {"sum_of_mean_abs_shap": 2.5, "mean_abs_of_summed_shap": 1.5}

    def test_opposite_pushes_cancel(self) -> None:
        values = pd.DataFrame({"credit": [0.4, -0.2, 0.3], "goods": [-0.4, 0.2, -0.3]})
        group = credit_split(values, ["credit", "goods"])["group"]
        assert group["sum_of_mean_abs_shap"] == pytest.approx(0.6)
        assert group["mean_abs_of_summed_shap"] == 0.0
        assert shap_rho(values, ["credit", "goods"]) == pytest.approx(-1.0)
        assert shap_rho(values, ["credit", "not_in_model"]) is None

    def test_split_usage_matches_the_booster(self, toy_model: Pipeline) -> None:
        booster = toy_model.named_steps["model"]
        usage = split_usage(booster, ["EXT_SOURCE_3", PLACEHOLDER_FLAG, "not_in_model"])
        assert set(usage) == {"EXT_SOURCE_3", PLACEHOLDER_FLAG}
        names = booster.booster_.feature_name()
        splits = booster.booster_.feature_importance(importance_type="split")
        assert usage["EXT_SOURCE_3"]["splits"] == int(splits[names.index("EXT_SOURCE_3")]) > 0


class TestTailChecks:
    def test_decile_profile_known_answer(self) -> None:
        x = pd.Series([1.0, 2.0, 3.0, 4.0, np.nan, 6.0], index=list("abcdef"), name="X")
        shap_values = pd.Series([-1.0, -0.5, 0.5, 1.0, 9.0, 2.0], index=list("abcdef"), name="X")
        labels = pd.Series([0, 1, 0, 0, 1, 1], index=list("abcdef"), name="TARGET")
        profile = decile_profile(x, shap_values, labels, n_bins=2)
        assert profile == [
            {
                "bin": 1,
                "n_rows": 3,
                "value_min": 1.0,
                "value_max": 3.0,
                "mean_shap": pytest.approx(-1 / 3),
                "share_negative_shap": pytest.approx(2 / 3),
                "default_rate": pytest.approx(1 / 3),
            },
            {
                "bin": 2,
                "n_rows": 2,
                "value_min": 4.0,
                "value_max": 6.0,
                "mean_shap": 1.5,
                "share_negative_shap": 0.0,
                "default_rate": 0.5,
            },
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

    def test_shift_tail_measures_the_model(self) -> None:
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
        self, toy_explainer: ShapExplainer, toy_parts: dict[str, pd.DataFrame]
    ) -> None:
        features, labels = features_and_target(toy_parts["valid"])
        inputs = toy_explainer.model_inputs(features)
        values, _ = toy_explainer.shap_values(inputs)
        check = tail_check(toy_explainer, inputs, values, labels, "DAYS_BIRTH", by="EXT_SOURCE_3")
        assert sum(b["n_rows"] for b in check["deciles"]) == len(inputs)
        assert (
            sum(g["n_rows"] for g in check["tail_by_EXT_SOURCE_3_tercile"].values())
            == (check["tail_moved_to_decile_9_median"]["n_rows"])
        )
        json.dumps(check, allow_nan=False)
