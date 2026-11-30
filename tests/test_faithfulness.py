"""Tests for credit_risk.faithfulness on synthetic answers and tool outputs (no API calls)."""

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest

from credit_risk.faithfulness import (
    AnswerCache,
    AnswerScore,
    SampledApplicant,
    SampleSpec,
    Thresholds,
    allowed_features,
    answer_from_record,
    cache_key,
    check_thresholds,
    collect_answers,
    draw_sample,
    eval_entry,
    result_record,
    score_answer,
    summarize,
    write_eval_report,
)
from credit_risk.llm import AnswerFailedError, LLMResult, ToolCall, parse_answer

SPEC = SampleSpec(low_quantile=0.1, high_quantile=0.9, near_band=0.01, n_per_stratum=10, seed=42)

EXPLANATION: dict[str, Any] = {
    "sk_id": 1,
    "pd": 0.12,
    "factors": [
        {"feature": "EXT_SOURCE_3", "direction": "raises risk"},
        {
            "feature": "AFFORDABILITY",
            "direction": "lowers risk",
            "members": [
                {"feature": "AMT_CREDIT", "direction": "raises risk"},
                {"feature": "AMT_GOODS_PRICE", "direction": "lowers risk"},
            ],
        },
        {"feature": "DAYS_EMPLOYED", "direction": "raises risk"},
        {"feature": "EXT_SOURCE_2", "direction": "lowers risk"},
        {"feature": "OCCUPATION_TYPE", "direction": "raises risk"},
    ],
}
SCORE = {"pd": 0.12, "decision": "reject", "cutoff": 0.1}
APPLICANT = SampledApplicant(sk_id=1, stratum="high", pd=0.12)


def answer(*factors: tuple[str, str], decision: str = "reject", pd_value: float = 0.12) -> Any:
    return parse_answer(
        json.dumps(
            {
                "decision": decision,
                "pd": pd_value,
                "factors": [{"feature": f, "direction": d} for f, d in factors],
                "summary": "Пояснення.",
            }
        )
    )


def pds(n: int = 1000, seed: int = 0) -> pd.Series:
    rng = np.random.default_rng(seed)
    return pd.Series(rng.beta(1.2, 12, n), index=rng.permutation(np.arange(100_000, 100_000 + n)))


class TestSample:
    def test_thirty_applicants_in_their_pools(self) -> None:
        values = pds()
        sample = draw_sample(values, cutoff=0.10, spec=SPEC)
        assert len(sample) == 30
        assert [s.stratum for s in sample] == ["low"] * 10 + ["high"] * 10 + ["near_cutoff"] * 10
        assert len({s.sk_id for s in sample}) == 30
        low_edge, high_edge = values.quantile(0.1), values.quantile(0.9)
        for s in sample:
            assert s.pd == values[s.sk_id]
            if s.stratum == "low":
                assert s.pd <= low_edge and abs(s.pd - 0.10) > 0.01
            elif s.stratum == "high":
                assert s.pd >= high_edge and abs(s.pd - 0.10) > 0.01
            else:
                assert abs(s.pd - 0.10) <= 0.01

    def test_sample_ignores_row_order(self) -> None:
        values = pds()
        first = draw_sample(values, 0.10, SPEC)
        assert draw_sample(values.sample(frac=1.0, random_state=1), 0.10, SPEC) == first
        other_seed = SampleSpec(0.1, 0.9, 0.01, seed=7)
        assert draw_sample(values, 0.10, other_seed) != first

    def test_too_small_pool_raises(self) -> None:
        with pytest.raises(ValueError, match="near_cutoff pool"):
            draw_sample(pds(), cutoff=0.9, spec=SPEC)

    @pytest.mark.parametrize(
        "kwargs",
        [
            {"low_quantile": 0.9, "high_quantile": 0.1, "near_band": 0.01},
            {"low_quantile": 0.1, "high_quantile": 0.9, "near_band": 0.0},
            {"low_quantile": 0.1, "high_quantile": 0.9, "near_band": 0.01, "n_per_stratum": 0},
        ],
    )
    def test_invalid_spec_raises(self, kwargs: dict[str, Any]) -> None:
        with pytest.raises(ValueError):
            SampleSpec(**kwargs)


class TestScoreAnswer:
    def test_perfect_answer(self) -> None:
        a = answer(
            ("EXT_SOURCE_3", "raises risk"),
            ("AFFORDABILITY", "lowers risk"),
            ("DAYS_EMPLOYED", "raises risk"),
        )
        s = score_answer(APPLICANT, a, EXPLANATION, SCORE, allow_group_members=False, attempts=1)
        assert (s.top3_recall, s.n_cited, s.n_hallucinated, s.n_wrong_direction) == (1.0, 3, 0, 0)
        assert (
            s.valid_json and s.first_attempt_valid and s.decision_matches and s.pd_abs_error == 0.0
        )

    def test_wrong_direction_lowers_recall(self) -> None:
        # Top 3: EXT_SOURCE_3 (wrong direction), AFFORDABILITY (right), DAYS_EMPLOYED (not cited).
        a = answer(
            ("EXT_SOURCE_3", "lowers risk"),
            ("AFFORDABILITY", "lowers risk"),
            ("EXT_SOURCE_2", "lowers risk"),
        )
        s = score_answer(APPLICANT, a, EXPLANATION, SCORE, allow_group_members=False, attempts=2)
        assert s.top3_recall == pytest.approx(1 / 3)
        assert s.n_wrong_direction == 1 and s.n_hallucinated == 0
        assert s.first_attempt_valid is False and s.attempts == 2

    def test_hallucinated_factors_and_group_members(self) -> None:
        a = answer(
            ("EXT_SOURCE_3", "raises risk"),
            ("AMT_CREDIT", "raises risk"),
            ("CODE_GENDER", "raises risk"),
        )
        strict = score_answer(
            APPLICANT, a, EXPLANATION, SCORE, allow_group_members=False, attempts=1
        )
        assert strict.n_hallucinated == 2  # a member cited alone and a feature never returned
        lenient = score_answer(
            APPLICANT, a, EXPLANATION, SCORE, allow_group_members=True, attempts=1
        )
        assert lenient.n_hallucinated == 1
        assert allowed_features(EXPLANATION, allow_group_members=True) >= {
            "AMT_CREDIT",
            "AMT_GOODS_PRICE",
        }

    def test_member_direction_counts_when_allowed(self) -> None:
        a = answer(("AMT_GOODS_PRICE", "raises risk"))
        s = score_answer(APPLICANT, a, EXPLANATION, SCORE, allow_group_members=True, attempts=1)
        assert (s.n_hallucinated, s.n_wrong_direction) == (0, 1)

    def test_decision_and_pd_diagnostics(self) -> None:
        a = answer(("EXT_SOURCE_3", "raises risk"), decision="approve", pd_value=0.1)
        s = score_answer(APPLICANT, a, EXPLANATION, SCORE, allow_group_members=False, attempts=1)
        assert s.decision_matches is False
        assert s.pd_abs_error == pytest.approx(0.02)

    def test_no_valid_answer_scores_zero(self) -> None:
        s = score_answer(APPLICANT, None, EXPLANATION, SCORE, allow_group_members=False, attempts=3)
        assert (s.valid_json, s.top3_recall, s.n_cited, s.decision_matches) == (False, 0.0, 0, None)


def score(
    stratum: str,
    recall: float,
    cited: int,
    hallucinated: int,
    valid: bool = True,
    attempts: int = 1,
) -> AnswerScore:
    return AnswerScore(
        sk_id=1,
        stratum=stratum,  # type: ignore[arg-type]
        valid_json=valid,
        first_attempt_valid=valid and attempts == 1,
        attempts=attempts,
        top3_recall=recall if valid else 0.0,
        n_cited=cited if valid else 0,
        n_hallucinated=hallucinated if valid else 0,
        n_wrong_direction=0,
        decision_matches=True if valid else None,
        pd_abs_error=0.0 if valid else None,
    )


class TestSummary:
    SCORES = (
        score("low", 1.0, 3, 0),
        score("low", 2 / 3, 3, 1, attempts=2),
        score("high", 1 / 3, 4, 2),
        score("high", 0.0, 0, 0, valid=False, attempts=3),
    )

    def test_known_rates(self) -> None:
        summary = summarize(self.SCORES)
        overall = summary["overall"]
        assert overall["valid_json_rate"] == 0.75
        assert overall["first_attempt_valid_rate"] == 0.5
        assert overall["top3_recall"] == pytest.approx((1 + 2 / 3 + 1 / 3 + 0) / 4)
        assert overall["hallucinated_factor_rate"] == pytest.approx(3 / 10)
        assert overall["share_of_answers_with_hallucination"] == pytest.approx(2 / 3)
        assert summary["by_stratum"]["low"]["valid_json_rate"] == 1.0
        assert summary["by_stratum"]["high"]["hallucinated_factor_rate"] == pytest.approx(0.5)
        assert "near_cutoff" not in summary["by_stratum"]

    def test_thresholds(self) -> None:
        overall = summarize(self.SCORES)["overall"]
        passed = check_thresholds(overall, Thresholds(0.75, 0.6, 0.25))
        assert passed == {
            "valid_json_rate": True,
            "top3_recall": False,
            "hallucinated_factor_rate": False,
        }
        none_cited = summarize([score("low", 0.0, 0, 0)])["overall"]
        assert (
            check_thresholds(none_cited, Thresholds(0, 0, 1))["hallucinated_factor_rate"] is False
        )

    def test_report_has_aggregates_only(self, tmp_path: Path) -> None:
        summary = summarize(self.SCORES)
        thresholds = Thresholds(0.9, 0.8, 0.05)
        passed = check_thresholds(summary["overall"], thresholds)
        entry = eval_entry(summary, passed, thresholds, SPEC, {"model": "m"}, self.SCORES)
        json.dumps(entry, allow_nan=False)
        path = write_eval_report(tmp_path / "eval.md", {"A": entry, "B": entry})
        text = path.read_text(encoding="utf-8")
        assert "## Variant A" in text and "## Variant B" in text
        assert "| Valid-JSON rate | >= 0.90 | 0.75 | no |" in text
        assert "| all | 4 | 0.75 | 0.50 |" in text


class TestCacheAndCollection:
    def test_key_changes_with_every_setting(self) -> None:
        base: dict[str, Any] = {
            "model": "m",
            "prompt": "p",
            "cutoff": 0.1,
            "sk_id": 1,
            "max_attempts": 3,
        }
        other: dict[str, Any] = {
            "model": "n",
            "prompt": "q",
            "cutoff": 0.2,
            "sk_id": 2,
            "max_attempts": 1,
        }
        keys = {cache_key(**base)} | {cache_key(**{**base, k: v}) for k, v in other.items()}
        assert len(keys) == 6

    def test_answers_are_cached_and_reused(self, tmp_path: Path) -> None:
        cache = AnswerCache(tmp_path / "cache")
        sample = (SampledApplicant(1, "low", 0.01), SampledApplicant(2, "high", 0.5))
        calls: list[int] = []
        valid = answer(("EXT_SOURCE_3", "raises risk"))

        def explain(sk_id: int) -> LLMResult:
            calls.append(sk_id)
            if sk_id == 2:
                raise AnswerFailedError("no valid answer", ["not JSON"])
            return LLMResult(valid, 1, (), (ToolCall("score_applicant", {"sk_id": 1}, True),), 0)

        slept: list[float] = []
        records = collect_answers(
            sample, explain, cache, lambda i: f"k{i}", pause_s=5.0, sleep=slept.append
        )
        assert calls == [1, 2] and slept == [5.0, 5.0]
        assert answer_from_record(records[1]) == valid
        assert records[2]["answer"] is None and "no valid answer" in records[2]["error"]
        again = collect_answers(
            sample, explain, cache, lambda i: f"k{i}", pause_s=5.0, sleep=slept.append
        )
        assert calls == [1, 2] and again == records  # served from the cache, no new call, no pause

    def test_record_round_trip(self) -> None:
        valid = answer(("EXT_SOURCE_3", "raises risk"))
        record = result_record(LLMResult(valid, 2, ("not JSON",), (), 1), None)
        assert record["attempts"] == 2 and record["invalid_reasons"] == ["not JSON"]
        assert answer_from_record(json.loads(json.dumps(record))) == valid


def load_run_eval() -> Any:
    """eval/run_eval.py is a script, not a package module: load it from its path."""
    import importlib.util

    path = Path(__file__).resolve().parents[1] / "eval" / "run_eval.py"
    spec = importlib.util.spec_from_file_location("run_eval", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class TestRunEvalCli:
    FULL = (
        "--variant",
        "A",
        "--prompt",
        "prompts/system.md",
        "--model",
        "m",
        "--cutoff",
        "0.1",
        "--low-quantile",
        "0.1",
        "--high-quantile",
        "0.9",
        "--near-band",
        "0.01",
        "--allow-group-members",
        "no",
        "--min-valid-json-rate",
        "0.9",
        "--min-top3-recall",
        "0.8",
        "--max-hallucinated-factor-rate",
        "0.05",
    )

    def test_all_choices_parse(self) -> None:
        args = load_run_eval().parse_args(self.FULL)
        assert args.allow_group_members == "no" and args.min_top3_recall == 0.8

    @pytest.mark.parametrize(
        "flag",
        [
            "--model",
            "--cutoff",
            "--near-band",
            "--allow-group-members",
            "--min-valid-json-rate",
            "--min-top3-recall",
            "--max-hallucinated-factor-rate",
        ],
    )
    def test_criteria_and_choices_have_no_defaults(self, flag: str) -> None:
        position = self.FULL.index(flag)
        without = self.FULL[:position] + self.FULL[position + 2 :]
        with pytest.raises(SystemExit):
            load_run_eval().parse_args(without)
