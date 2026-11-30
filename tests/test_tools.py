"""Tests for credit_risk.tools on the synthetic model of tests/conftest.py (no Kaggle data)."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.pipeline import Pipeline

from credit_risk.explain import (
    AFFORDABILITY,
    FeatureGroup,
    FeatureNames,
    ShapExplainer,
    group_shap,
    logit,
    top_factors,
)
from credit_risk.tools import (
    APPROVE,
    CUTOFF_GRID,
    REJECT,
    TOOL_DESCRIPTIONS,
    CreditTools,
    CutoffNotSetError,
    UnknownApplicantError,
    check_cutoff,
    decide,
    write_cutoff_table,
)
from credit_risk.train import features_and_target, predict_pd


@pytest.fixture(scope="module")
def applicants(toy_parts: dict[str, pd.DataFrame]) -> pd.DataFrame:
    features, _ = features_and_target(toy_parts["valid"])
    return features


@pytest.fixture(scope="module")
def explainer(toy_model: Pipeline) -> ShapExplainer:
    return ShapExplainer(toy_model, FeatureNames({"AMT_CREDIT": "Credit amount of the loan"}))


def make_tools(explainer: ShapExplainer, applicants: pd.DataFrame, cutoff: float | None) -> CreditTools:
    return CreditTools(explainer, applicants, cutoff=cutoff)


class TestCutoff:
    def test_decision_rule_is_approve_below_the_cutoff(self) -> None:
        assert decide(0.0999, 0.10) == APPROVE
        assert decide(0.10, 0.10) == REJECT  # PD equal to the cutoff is rejected, as in cutoff_table
        assert decide(0.5, 0.10) == REJECT

    def test_unset_cutoff_raises_a_clear_error(self) -> None:
        with pytest.raises(CutoffNotSetError, match="cutoff_table.md"):
            check_cutoff(None)

    @pytest.mark.parametrize("cutoff", [0.0, 1.0, -0.1, 1.5, True])
    def test_cutoff_outside_zero_one_raises(self, cutoff: float) -> None:
        with pytest.raises(ValueError, match="strictly between"):
            check_cutoff(cutoff)

    def test_cutoff_grid_covers_two_to_thirty_percent(self) -> None:
        assert CUTOFF_GRID[0] == 0.02 and CUTOFF_GRID[-1] == 0.30 and len(CUTOFF_GRID) == 29


class TestScoreApplicant:
    def test_returns_the_models_pd_and_the_decision(
        self, explainer: ShapExplainer, applicants: pd.DataFrame, toy_model: Pipeline
    ) -> None:
        sk_id = int(applicants.index[0])
        expected_pd = float(predict_pd(toy_model, applicants.loc[[sk_id]])[0])
        at_pd = make_tools(explainer, applicants, cutoff=expected_pd).score_applicant(sk_id)
        assert at_pd == {"pd": pytest.approx(expected_pd, abs=1e-15), "decision": REJECT,
                         "cutoff": expected_pd}
        above = make_tools(explainer, applicants, cutoff=expected_pd + 1e-9)
        assert above.score_applicant(sk_id)["decision"] == APPROVE

    def test_refuses_while_the_cutoff_is_unset(
        self, explainer: ShapExplainer, applicants: pd.DataFrame
    ) -> None:
        tools = make_tools(explainer, applicants, cutoff=None)
        with pytest.raises(CutoffNotSetError, match="not set"):
            tools.score_applicant(int(applicants.index[0]))
        # explain_decision does not need the cutoff.
        assert tools.explain_decision(int(applicants.index[0]))["factors"]

    def test_unknown_and_non_integer_ids_raise(
        self, explainer: ShapExplainer, applicants: pd.DataFrame
    ) -> None:
        tools = make_tools(explainer, applicants, cutoff=0.1)
        with pytest.raises(UnknownApplicantError, match="999999"):
            tools.score_applicant(999_999)
        with pytest.raises(UnknownApplicantError):
            tools.explain_decision(999_999)
        with pytest.raises(TypeError, match="integer"):
            tools.score_applicant("20000")  # type: ignore[arg-type]

    def test_pool_must_not_carry_the_label_and_needs_unique_ids(
        self, explainer: ShapExplainer, applicants: pd.DataFrame
    ) -> None:
        with pytest.raises(ValueError, match="TARGET"):
            make_tools(explainer, applicants.assign(TARGET=0), cutoff=0.1)
        with pytest.raises(ValueError, match="unique"):
            make_tools(explainer, pd.concat([applicants.iloc[:2], applicants.iloc[:1]]), cutoff=0.1)

    def test_predict_pd_covers_the_pool(
        self, explainer: ShapExplainer, applicants: pd.DataFrame, toy_model: Pipeline
    ) -> None:
        tools = make_tools(explainer, applicants, cutoff=0.1)
        pds = tools.predict_pd()
        assert pds.index.equals(applicants.index)
        np.testing.assert_allclose(pds.to_numpy(), predict_pd(toy_model, applicants))
        assert tools.applicant_ids == tuple(int(i) for i in applicants.index)


class TestExplainDecision:
    def test_json_ready_top_five_with_the_affordability_group(
        self, explainer: ShapExplainer, applicants: pd.DataFrame
    ) -> None:
        tools = make_tools(explainer, applicants, cutoff=0.1)
        grouped_any = False
        for sk_id in applicants.index[:40]:
            result = tools.explain_decision(int(sk_id))
            json.dumps(result, allow_nan=False)
            assert set(result) == {"sk_id", "pd", "base_value", "log_odds", "factors"}
            assert len(result["factors"]) == 5
            codes = [f["feature"] for f in result["factors"]]
            # No member of the group is ever a factor on its own.
            assert not set(codes) & set(AFFORDABILITY.members)
            for factor in result["factors"]:
                if factor["feature"] == AFFORDABILITY.code:
                    grouped_any = True
                    assert factor["name"] == AFFORDABILITY.name
                    assert factor["value"] is None
                    members = factor["members"]
                    assert {m["feature"] for m in members} <= set(AFFORDABILITY.members)
                    assert factor["shap_value"] == pytest.approx(
                        sum(m["shap_value"] for m in members), abs=1e-12
                    )
                else:
                    assert "members" not in factor
        assert grouped_any, "the toy model should rank AFFORDABILITY in someone's top 5"

    def test_never_returns_the_label(
        self, explainer: ShapExplainer, applicants: pd.DataFrame
    ) -> None:
        result = make_tools(explainer, applicants, cutoff=0.1).explain_decision(int(applicants.index[1]))
        assert "TARGET" not in json.dumps(result)

    def test_descriptions_are_shared_with_the_llm_and_mcp(self) -> None:
        assert set(TOOL_DESCRIPTIONS) == {"score_applicant", "explain_decision"}
        assert "only factors" in TOOL_DESCRIPTIONS["explain_decision"]


class TestGroupedShap:
    """The group's SHAP value is the sum of its members, and grouping keeps additivity."""

    def test_group_equals_the_sum_of_its_members_on_every_applicant(
        self, explainer: ShapExplainer, applicants: pd.DataFrame
    ) -> None:
        inputs = explainer.model_inputs(applicants)
        values, base_value = explainer.shap_values(inputs)
        present = [m for m in AFFORDABILITY.members if m in values.columns]
        assert "AMT_GOODS_PRICE" not in present  # not in the toy data: skipped, not an error
        log_odds = logit(explainer.predict_pd(inputs))
        for position, sk_id in enumerate(values.index):
            grouped = group_shap(values.loc[sk_id], (AFFORDABILITY,))
            assert grouped[AFFORDABILITY.code] == pytest.approx(values.loc[sk_id, present].sum(), abs=1e-12)
            assert not set(present) & set(grouped.index)
            # Additivity after grouping: base value + grouped SHAP = the model's log-odds.
            assert base_value + grouped.sum() == pytest.approx(log_odds[position], abs=1e-9)

    def test_hand_made_group_factor(self) -> None:
        shap_row = pd.Series({"a": 0.30, "b": -0.05, "c": 0.0, "x": -0.20, "y": 0.10}, name=7)
        input_row = pd.Series({"a": 1.0, "b": 2.0, "c": 3.0, "x": np.nan, "y": "Laborers"}, name=7, dtype=object)
        group = FeatureGroup("G", "Group of a, b and c", ("a", "b", "c"))
        factors = top_factors(shap_row, input_row, FeatureNames({"a": "Alpha"}), top_k=2, groups=(group,))
        # G = 0.30 - 0.05 + 0 = 0.25 beats x (-0.20); y (0.10) is cut by top_k.
        assert [f.feature for f in factors] == ["G", "x"]
        g = factors[0]
        assert g.name == "Group of a, b and c" and g.value is None and g.direction == "raises risk"
        assert g.shap_value == pytest.approx(0.25)
        # Members by |SHAP|, with their own values and directions; c (SHAP 0) is left out.
        assert [(m.feature, m.shap_value, m.direction, m.value) for m in g.members] == [
            ("a", 0.30, "raises risk", 1.0),
            ("b", -0.05, "lowers risk", 2.0),
        ]
        assert g.members[0].name == "Alpha"
        assert factors[1].members == ()

    def test_group_that_cancels_to_zero_is_not_a_factor(self) -> None:
        shap_row = pd.Series({"a": 0.2, "b": -0.2, "x": 0.1})
        input_row = pd.Series({"a": 1.0, "b": 1.0, "x": 1.0})
        group = FeatureGroup("G", "G", ("a", "b"))
        factors = top_factors(shap_row, input_row, FeatureNames({}), top_k=5, groups=(group,))
        assert [f.feature for f in factors] == ["x"]

    def test_invalid_groups_raise(self) -> None:
        shap_row = pd.Series({"a": 0.1, "b": 0.2, "G": 0.3})
        with pytest.raises(ValueError, match="also a feature"):
            group_shap(shap_row, (FeatureGroup("G", "G", ("a",)),))
        with pytest.raises(ValueError, match="more than one group"):
            group_shap(shap_row, (FeatureGroup("H", "H", ("a",)), FeatureGroup("K", "K", ("a", "b"))))
        with pytest.raises(ValueError, match="no members"):
            FeatureGroup("H", "H", ())
        with pytest.raises(ValueError, match="twice"):
            FeatureGroup("H", "H", ("a", "a"))


class TestFromProject:
    def test_refuses_the_test_part_before_loading_anything(self, tmp_path: Path) -> None:
        with pytest.raises(ValueError, match="test part"):
            CreditTools.from_project(cutoff=0.1, parts=("valid", "test"), models_dir=tmp_path)


def test_write_cutoff_table(tmp_path: Path) -> None:
    y = np.array([0, 0, 1, 0, 1, 0, 0, 0, 0, 1])
    scores = np.array([0.01, 0.03, 0.05, 0.08, 0.12, 0.15, 0.2, 0.25, 0.28, 0.5])
    path = write_cutoff_table(y, scores, tmp_path / "cutoff_table.md")
    text = path.read_text(encoding="utf-8")
    assert "on the 10 valid applicants" in text
    assert "observed default rate 30.00%" in text
    # At 0.10: approved 0.01, 0.03, 0.05, 0.08 (4 of 10), one default among them, 2 of 3 caught.
    assert "| 0.10 | 40.0% | 25.0% | 66.7% |" in text
    assert text.count("\n| 0.") == len(CUTOFF_GRID)
