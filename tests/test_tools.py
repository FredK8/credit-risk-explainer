"""Tests for credit_risk.tools on the toy model."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.pipeline import Pipeline

from credit_risk.explain import AFFORDABILITY, ShapExplainer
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
from credit_risk.train import predict_pd


class TestCutoff:
    def test_approve_below_the_cutoff(self) -> None:
        assert decide(0.0999, 0.10) == APPROVE
        assert decide(0.10, 0.10) == REJECT  # as in cutoff_table
        assert decide(0.5, 0.10) == REJECT

    def test_unset_cutoff_raises(self) -> None:
        with pytest.raises(CutoffNotSetError, match=r"cutoff_table\.md"):
            check_cutoff(None)

    @pytest.mark.parametrize("cutoff", [0.0, 1.0, -0.1, 1.5, True])
    def test_cutoff_outside_zero_one_raises(self, cutoff: float) -> None:
        with pytest.raises(ValueError, match="strictly between"):
            check_cutoff(cutoff)

    def test_grid_is_two_to_thirty_percent(self) -> None:
        assert CUTOFF_GRID[0] == 0.02
        assert CUTOFF_GRID[-1] == 0.30
        assert len(CUTOFF_GRID) == 29


class TestScoreApplicant:
    def test_models_pd_and_decision(
        self, toy_explainer: ShapExplainer, toy_applicants: pd.DataFrame, toy_model: Pipeline
    ) -> None:
        sk_id = int(toy_applicants.index[0])
        expected_pd = float(predict_pd(toy_model, toy_applicants.loc[[sk_id]])[0])
        at_pd = CreditTools(toy_explainer, toy_applicants, cutoff=expected_pd)
        assert at_pd.score_applicant(sk_id) == {
            "pd": pytest.approx(expected_pd, abs=1e-15),
            "decision": REJECT,
            "cutoff": expected_pd,
        }
        above = CreditTools(toy_explainer, toy_applicants, cutoff=expected_pd + 1e-9)
        assert above.score_applicant(sk_id)["decision"] == APPROVE

    def test_unset_cutoff_still_explains(
        self, toy_explainer: ShapExplainer, toy_applicants: pd.DataFrame
    ) -> None:
        tools = CreditTools(toy_explainer, toy_applicants, cutoff=None)
        with pytest.raises(CutoffNotSetError, match="not set"):
            tools.score_applicant(int(toy_applicants.index[0]))
        assert tools.explain_decision(int(toy_applicants.index[0]))["factors"]

    def test_unknown_and_non_integer_ids_raise(
        self, toy_explainer: ShapExplainer, toy_applicants: pd.DataFrame
    ) -> None:
        tools = CreditTools(toy_explainer, toy_applicants, cutoff=0.1)
        with pytest.raises(UnknownApplicantError, match="999999"):
            tools.score_applicant(999_999)
        with pytest.raises(UnknownApplicantError):
            tools.explain_decision(999_999)
        with pytest.raises(TypeError, match="integer"):
            tools.score_applicant("20000")  # type: ignore[arg-type]

    def test_pool_without_label_and_unique_ids(
        self, toy_explainer: ShapExplainer, toy_applicants: pd.DataFrame
    ) -> None:
        with pytest.raises(ValueError, match="TARGET"):
            CreditTools(toy_explainer, toy_applicants.assign(TARGET=0), cutoff=0.1)
        repeated = pd.concat([toy_applicants.iloc[:2], toy_applicants.iloc[:1]])
        with pytest.raises(ValueError, match="unique"):
            CreditTools(toy_explainer, repeated, cutoff=0.1)

    def test_predict_pd_covers_the_pool(
        self, toy_explainer: ShapExplainer, toy_applicants: pd.DataFrame, toy_model: Pipeline
    ) -> None:
        tools = CreditTools(toy_explainer, toy_applicants, cutoff=0.1)
        pds = tools.predict_pd()
        assert pds.index.equals(toy_applicants.index)
        np.testing.assert_allclose(pds.to_numpy(), predict_pd(toy_model, toy_applicants))
        assert tools.applicant_ids == tuple(int(i) for i in toy_applicants.index)


class TestExplainDecision:
    def test_top_five_with_the_affordability_group(
        self, toy_explainer: ShapExplainer, toy_applicants: pd.DataFrame
    ) -> None:
        tools = CreditTools(toy_explainer, toy_applicants, cutoff=0.1)
        grouped_any = False
        for sk_id in toy_applicants.index[:40]:
            result = tools.explain_decision(int(sk_id))
            json.dumps(result, allow_nan=False)
            assert set(result) == {"sk_id", "pd", "base_value", "log_odds", "factors"}
            assert len(result["factors"]) == 5
            codes = [f["feature"] for f in result["factors"]]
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
        self, toy_explainer: ShapExplainer, toy_applicants: pd.DataFrame
    ) -> None:
        tools = CreditTools(toy_explainer, toy_applicants, cutoff=0.1)
        result = tools.explain_decision(int(toy_applicants.index[1]))
        assert "TARGET" not in json.dumps(result)

    def test_descriptions_are_shared(self) -> None:
        assert set(TOOL_DESCRIPTIONS) == {"score_applicant", "explain_decision"}
        assert "only factors" in TOOL_DESCRIPTIONS["explain_decision"]


def test_from_project_refuses_the_test_part(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="test part stays held out"):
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
