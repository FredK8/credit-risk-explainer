"""Tests for credit_risk.llm with a scripted fake client: no network, no API key.

The fake returns real google.genai response objects, so the code under test parses the same
types the SDK returns. The tools run on the synthetic model of tests/conftest.py.
"""

import json
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pandas as pd
import pytest
from google.genai import errors, types
from sklearn.pipeline import Pipeline

from credit_risk.explain import FeatureNames, ShapExplainer
from credit_risk.llm import (
    REPAIR_MESSAGE,
    SEED,
    AnswerFailedError,
    GeminiExplainer,
    InvalidAnswerError,
    LLMConfig,
    RetryPolicy,
    brief,
    function_declarations,
    generate_config,
    generate_with_retry,
    load_system_prompt,
    main,
    make_client,
    parse_answer,
    requested_retry_delay,
    run_tool,
)
from credit_risk.tools import TOOL_DESCRIPTIONS, CreditTools, CutoffNotSetError
from credit_risk.train import features_and_target

VALID = {
    "decision": "reject",
    "pd": 0.21,
    "factors": [
        {"feature": "EXT_SOURCE_3", "direction": "raises risk"},
        {"feature": "AFFORDABILITY", "direction": "lowers risk"},
    ],
    "summary": "Ймовірність дефолту 21%, вище порогу.",
}


# ---------- fake Gemini ----------


def call_response(*calls: tuple[str, Any]) -> types.GenerateContentResponse:
    parts = [
        types.Part(function_call=types.FunctionCall(id=f"call-{i}", name=name, args={"sk_id": sk_id}))
        for i, (name, sk_id) in enumerate(calls)
    ]
    return types.GenerateContentResponse(
        candidates=[types.Candidate(content=types.Content(role="model", parts=parts))]
    )


def text_response(text: str) -> types.GenerateContentResponse:
    return types.GenerateContentResponse(
        candidates=[types.Candidate(content=types.Content(role="model", parts=[types.Part(text=text)]))]
    )


def rate_limited(delay: str | None = "37s") -> errors.ClientError:
    details = [{"@type": "type.googleapis.com/google.rpc.RetryInfo", "retryDelay": delay}] if delay else []
    return errors.ClientError(
        429, {"error": {"code": 429, "message": "quota", "status": "RESOURCE_EXHAUSTED", "details": details}}
    )


class FakeModels:
    def __init__(self, script: list[Any]) -> None:
        self._script: Iterator[Any] = iter(script)
        self.requests: list[dict[str, Any]] = []

    def generate_content(self, *, model: str, contents: list[types.Content], config: Any) -> Any:
        # A copy of the list: the explainer keeps appending to the same one.
        self.requests.append({"model": model, "contents": list(contents), "config": config})
        item = next(self._script)
        if isinstance(item, Exception):
            raise item
        return item


class FakeClient:
    def __init__(self, script: list[Any]) -> None:
        self.models = FakeModels(script)


# ---------- fixtures ----------


@pytest.fixture(scope="module")
def applicants(toy_parts: dict[str, pd.DataFrame]) -> pd.DataFrame:
    features, _ = features_and_target(toy_parts["valid"])
    return features


@pytest.fixture(scope="module")
def tools(toy_model: Pipeline, applicants: pd.DataFrame) -> CreditTools:
    return CreditTools(ShapExplainer(toy_model, FeatureNames({})), applicants, cutoff=0.1)


@pytest.fixture(scope="module")
def sk_id(applicants: pd.DataFrame) -> int:
    return int(applicants.index[0])


def explainer_for(client: FakeClient, tools: CreditTools, **config: Any) -> tuple[GeminiExplainer, list[float]]:
    slept: list[float] = []
    explainer = GeminiExplainer(
        client, tools, "system prompt", LLMConfig(model="gemini-test", **config), sleep=slept.append
    )
    return explainer, slept


# ---------- parse_answer ----------


class TestParseAnswer:
    def test_valid_answer_round_trips(self) -> None:
        answer = parse_answer(json.dumps(VALID, ensure_ascii=False))
        assert answer.to_dict() == VALID
        assert answer.factors[1].feature == "AFFORDABILITY"

    def test_one_json_fence_is_unwrapped(self) -> None:
        assert parse_answer("```json\n" + json.dumps(VALID) + "\n```").decision == "reject"

    def test_empty_factor_list_is_valid(self) -> None:
        assert parse_answer(json.dumps({**VALID, "factors": []})).factors == ()

    @pytest.mark.parametrize(
        ("text", "reason"),
        [
            (None, "no text"),
            ("   ", "no text"),
            ("The answer is " + json.dumps(VALID), "not JSON"),
            (json.dumps([VALID]), "not an object"),
            (json.dumps({k: v for k, v in VALID.items() if k != "summary"}), r"missing \['summary'\]"),
            (json.dumps({**VALID, "confidence": 0.9}), r"unexpected \['confidence'\]"),
            (json.dumps({**VALID, "decision": "approved"}), "decision must be one of"),
            (json.dumps({**VALID, "pd": True}), "pd must be a number"),
            (json.dumps({**VALID, "pd": "0.2"}), "pd must be a number"),
            (json.dumps({**VALID, "pd": 1.2}), r"pd must lie in \[0, 1\]"),
            ('{"decision": "reject", "pd": NaN, "factors": [], "summary": "x"}', r"pd must lie"),
            (json.dumps({**VALID, "factors": {"feature": "A"}}), "factors must be a list"),
            (json.dumps({**VALID, "factors": ["EXT_SOURCE_3"]}), r"factors\[0\] is not an object"),
            (json.dumps({**VALID, "factors": [{"feature": "A"}]}), r"missing \['direction'\]"),
            (json.dumps({**VALID, "factors": [{"feature": "", "direction": "raises risk"}]}), "non-empty"),
            (json.dumps({**VALID, "factors": [{"feature": "A", "direction": "up"}]}), "direction must be"),
            (json.dumps({**VALID, "factors": [VALID["factors"][0]] * 2}), "cited twice"),
            (json.dumps({**VALID, "summary": " "}), "summary must be"),
        ],
    )
    def test_invalid_answers_raise_with_the_reason(self, text: str | None, reason: str) -> None:
        with pytest.raises(InvalidAnswerError, match=reason):
            parse_answer(text)


# ---------- prompt, declarations, config ----------


class TestPromptAndConfig:
    def test_stub_prompt_is_refused(self, tmp_path: Path) -> None:
        stub = tmp_path / "system.md"
        stub.write_text("TODO (Andrew)\n", encoding="utf-8")
        with pytest.raises(ValueError, match="stub"):
            load_system_prompt(stub)
        with pytest.raises(FileNotFoundError):
            load_system_prompt(tmp_path / "missing.md")
        written = tmp_path / "written.md"
        written.write_text("Explain the decision.\n", encoding="utf-8")
        assert load_system_prompt(written) == "Explain the decision."

    def test_declarations_match_the_tools(self) -> None:
        declarations = function_declarations()
        assert [d.name for d in declarations] == list(TOOL_DESCRIPTIONS)
        for declaration in declarations:
            assert declaration.description == TOOL_DESCRIPTIONS[declaration.name]
            assert declaration.parameters_json_schema["required"] == ["sk_id"]

    def test_temperature_zero_fixed_seed_and_manual_calls(self) -> None:
        config = generate_config("prompt")
        assert config.temperature == 0.0
        assert config.seed == SEED
        assert config.system_instruction == "prompt"
        assert config.automatic_function_calling.disable is True

    def test_config_needs_a_model_and_positive_budgets(self) -> None:
        with pytest.raises(ValueError, match="model"):
            LLMConfig(model="")
        with pytest.raises(ValueError, match="at least 1"):
            LLMConfig(model="m", max_attempts=0)


# ---------- tools dispatch ----------


class TestRunTool:
    def test_outputs_are_the_tools_results(self, tools: CreditTools, sk_id: int) -> None:
        call = types.FunctionCall(name="score_applicant", args={"sk_id": sk_id})
        assert run_tool(tools, call) == ({"output": tools.score_applicant(sk_id)}, True)
        call = types.FunctionCall(name="explain_decision", args={"sk_id": float(sk_id)})
        assert run_tool(tools, call) == ({"output": tools.explain_decision(sk_id)}, True)

    @pytest.mark.parametrize(
        ("name", "args", "message"),
        [
            ("delete_applicant", {"sk_id": 1}, "unknown tool"),
            ("score_applicant", {}, "exactly one integer argument"),
            ("score_applicant", {"sk_id": "1"}, "exactly one integer argument"),
            ("score_applicant", {"sk_id": 1.5}, "exactly one integer argument"),
            ("score_applicant", {"sk_id": 1, "x": 2}, "exactly one integer argument"),
            ("score_applicant", {"sk_id": 999_999}, "999999 is not among"),
        ],
    )
    def test_errors_go_back_to_the_model(
        self, tools: CreditTools, name: str, args: dict[str, Any], message: str
    ) -> None:
        result, ok = run_tool(tools, types.FunctionCall(name=name, args=args))
        assert ok is False
        assert message in result["error"]

    def test_missing_cutoff_is_raised_not_sent_to_the_model(
        self, toy_model: Pipeline, applicants: pd.DataFrame, sk_id: int
    ) -> None:
        no_cutoff = CreditTools(ShapExplainer(toy_model, FeatureNames({})), applicants, cutoff=None)
        with pytest.raises(CutoffNotSetError):
            run_tool(no_cutoff, types.FunctionCall(name="score_applicant", args={"sk_id": sk_id}))


# ---------- the conversation ----------


class TestGeminiExplainer:
    def test_tool_calls_then_a_valid_answer(self, tools: CreditTools, sk_id: int) -> None:
        client = FakeClient(
            [
                call_response(("score_applicant", sk_id), ("explain_decision", sk_id)),
                text_response(json.dumps(VALID)),
            ]
        )
        explainer, slept = explainer_for(client, tools)
        result = explainer.explain(sk_id)
        assert result.answer.to_dict() == VALID
        assert (result.attempts, result.invalid_reasons, result.api_retries) == (1, (), 0)
        assert [(c.name, c.ok) for c in result.tool_calls] == [
            ("score_applicant", True),
            ("explain_decision", True),
        ]
        assert slept == []
        second = client.models.requests[1]
        assert second["model"] == "gemini-test"
        user, model_turn, tool_turn = second["contents"]
        assert str(sk_id) in user.parts[0].text
        assert model_turn.parts[0].function_call.name == "score_applicant"  # sent back unchanged
        assert tool_turn.role == "user"  # the Developer API rejects role="tool"
        responses = [part.function_response for part in tool_turn.parts]
        assert [r.id for r in responses] == ["call-0", "call-1"]
        assert responses[0].response == {"output": tools.score_applicant(sk_id)}
        assert responses[1].response == {"output": tools.explain_decision(sk_id)}

    def test_invalid_answer_gets_the_reason_and_another_try(self, tools: CreditTools, sk_id: int) -> None:
        client = FakeClient([text_response("not json"), text_response(json.dumps(VALID))])
        explainer, _ = explainer_for(client, tools)
        result = explainer.explain(sk_id)
        assert result.attempts == 2
        assert len(result.invalid_reasons) == 1 and "not JSON" in result.invalid_reasons[0]
        repair = client.models.requests[1]["contents"][-1]
        assert repair.role == "user"
        assert repair.parts[0].text.startswith(REPAIR_MESSAGE.split("{reason}")[0])

    def test_no_valid_answer_within_the_budget_raises(self, tools: CreditTools, sk_id: int) -> None:
        client = FakeClient([text_response("{}"), text_response("still not")])
        explainer, _ = explainer_for(client, tools, max_attempts=2)
        with pytest.raises(AnswerFailedError, match="2 attempts") as caught:
            explainer.explain(sk_id)
        assert len(caught.value.reasons) == 2

    def test_a_tool_loop_stops(self, tools: CreditTools, sk_id: int) -> None:
        client = FakeClient([call_response(("score_applicant", sk_id))] * 4)
        explainer, _ = explainer_for(client, tools, max_tool_calls=3)
        with pytest.raises(AnswerFailedError, match="more than 3 tool calls"):
            explainer.explain(sk_id)

    def test_rate_limit_waits_and_repeats(self, tools: CreditTools, sk_id: int) -> None:
        client = FakeClient([rate_limited("37s"), rate_limited(None), text_response(json.dumps(VALID))])
        explainer, slept = explainer_for(client, tools)
        result = explainer.explain(sk_id)
        assert result.api_retries == 2
        # The API asked for 37 s the first time; then the doubled back-off (10 s * 2).
        assert slept == [37.0, 20.0]


class TestRetry:
    def test_delay_doubles_up_to_the_cap_and_honours_the_request(self) -> None:
        policy = RetryPolicy(initial_delay_s=10, max_delay_s=60)
        assert [policy.delay(k) for k in range(4)] == [10, 20, 40, 60]
        assert policy.delay(0, requested_s=37.0) == 37.0

    def test_requested_delay_is_read_from_the_error(self) -> None:
        assert requested_retry_delay(rate_limited("12.5s")) == 12.5
        assert requested_retry_delay(rate_limited(None)) is None

    def test_other_errors_raise_at_once_and_retries_end(self) -> None:
        bad_request = errors.ClientError(400, {"error": {"code": 400, "message": "bad", "status": "INVALID_ARGUMENT"}})
        slept: list[float] = []
        with pytest.raises(errors.ClientError, match="400"):
            generate_with_retry(FakeClient([bad_request]), model="m", contents=[], config=None,  # type: ignore[arg-type]
                                retry=RetryPolicy(), sleep=slept.append)
        assert slept == []
        with pytest.raises(errors.ClientError, match="429"):
            generate_with_retry(FakeClient([rate_limited()] * 3), model="m", contents=[], config=None,  # type: ignore[arg-type]
                                retry=RetryPolicy(max_retries=2), sleep=slept.append)
        assert len(slept) == 2


# ---------- CLI and client ----------


class TestCli:
    def test_refuses_without_a_model(self, capsys: pytest.CaptureFixture[str]) -> None:
        with pytest.raises(SystemExit):
            main(["100002", "--cutoff", "0.1"])
        assert "no Gemini model" in capsys.readouterr().err

    def test_refuses_without_a_cutoff(self, capsys: pytest.CaptureFixture[str]) -> None:
        with pytest.raises(SystemExit):
            main(["100002", "--model", "gemini-test"])
        assert "cutoff is not set" in capsys.readouterr().err

    def test_refuses_a_stub_prompt_before_loading_data(self, tmp_path: Path) -> None:
        stub = tmp_path / "system.md"
        stub.write_text("TODO (Andrew)", encoding="utf-8")
        with pytest.raises(ValueError, match="stub"):
            main(["100002", "--model", "gemini-test", "--cutoff", "0.1", "--prompt", str(stub)])

    def test_make_client_without_a_key_raises(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.delenv("GEMINI_API_KEY", raising=False)
        with pytest.raises(RuntimeError, match="GEMINI_API_KEY is not set"):
            make_client(tmp_path / "no.env")

    def test_brief_has_no_pd_or_summary(self) -> None:
        assert brief(parse_answer(json.dumps(VALID))) == {
            "keys": ["decision", "pd", "factors", "summary"],
            "factors": VALID["factors"],
        }
