"""Gemini explains one credit decision to an analyst through the two tools (Stage 5).

Flow for one applicant (google-genai 3.6, manual function calling):

1. The system prompt (``prompts/system.md``, written by Andrew) and one user message with
   the applicant's SK_ID_CURR.
2. Gemini calls ``score_applicant`` and ``explain_decision``; tools.py answers. Every call
   gets a function response, ``{"output": ...}`` or ``{"error": ...}``, sent back with the
   model's own turn unchanged (Gemini 3 models need their thought signatures back).
3. Gemini's final text must be one JSON object
   ``{decision, pd, factors: [{feature, direction}], summary}``. ``parse_answer`` validates it
   in code; an invalid answer is an error that goes back to the model with the reason, for at
   most ``max_attempts`` answers in total.

Determinism: temperature 0 (CLAUDE.md) and a fixed seed. Validation checks the format only;
whether the cited factors are the ones explain_decision returned is the eval's job (Stage 7),
so it is measured, not hidden by retries.

Free-tier rate limits: a call that fails with HTTP 429 (or 500/503/504) is repeated after a
pause that doubles each time, or after the delay the API asks for if that is longer.

Run settings (D-21): ``GEMINI_MODEL`` = gemini-3.6-flash, at most 3 answers (the first plus
two repairs) and 6 tool calls per applicant; the PD cutoff is ``tools.DECISION_CUTOFF``
(0.10, D-20). ``prompts/system.md`` is a stub until Andrew writes it, and the CLI refuses to
use a stub.

The API key comes from ``GEMINI_API_KEY`` in ``.env`` (python-dotenv). It is never printed.

Usage: ``uv run python -m credit_risk.llm <sk_id> [--model M] [--cutoff C] [--prompt PATH]``
prints the validated JSON; ``--brief`` prints only its keys and the cited factors.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import sys
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol

from google.genai import errors, types

from credit_risk.data import PROJECT_ROOT
from credit_risk.explain import LOWERS_RISK, RAISES_RISK, Direction
from credit_risk.tools import (
    APPROVE,
    DECISION_CUTOFF,
    REJECT,
    TOOL_DESCRIPTIONS,
    CreditTools,
    CutoffNotSetError,
    Decision,
    UnknownApplicantError,
    check_cutoff,
)

# D-21: available on the free tier and completed function calling in the smoke test.
GEMINI_MODEL = "gemini-3.6-flash"
SYSTEM_PROMPT_PATH = PROJECT_ROOT / "prompts" / "system.md"
ENV_PATH = PROJECT_ROOT / ".env"
API_KEY_VARIABLE = "GEMINI_API_KEY"
TEMPERATURE = 0.0  # CLAUDE.md
SEED = 42
MAX_ATTEMPTS = 3  # D-21: answers per applicant, the first one plus at most two repairs
MAX_TOOL_CALLS = 6  # D-21: function calls per applicant; two are needed, more means a loop
REQUEST_TIMEOUT_MS = 120_000
STUB_MARKER = "TODO (Andrew)"

ANSWER_KEYS: tuple[str, ...] = ("decision", "pd", "factors", "summary")
FACTOR_KEYS: tuple[str, ...] = ("feature", "direction")
DECISIONS: tuple[Decision, ...] = (APPROVE, REJECT)
DIRECTIONS: tuple[Direction, ...] = (RAISES_RISK, LOWERS_RISK)

USER_MESSAGE = "Explain the credit decision for the applicant with SK_ID_CURR = {sk_id}."
REPAIR_MESSAGE = (
    "Your last reply is not a valid answer: {reason}. Reply again with only the JSON object "
    "with the keys decision, pd, factors and summary, based on the tool results above."
)
# A reply wrapped in one Markdown code fence is unwrapped before parsing; anything else
# around the JSON object makes it invalid.
_FENCE = re.compile(r"^```(?:json)?\s*\n(?P<body>.*)\n```$", re.DOTALL)


class InvalidAnswerError(ValueError):
    """The model's final text is not a valid answer object."""


class AnswerFailedError(RuntimeError):
    """No valid answer within the attempt or tool-call budget."""

    def __init__(self, message: str, reasons: Sequence[str] = ()) -> None:
        super().__init__(message)
        self.reasons = tuple(reasons)


@dataclass(frozen=True)
class CitedFactor:
    """One factor the model cites: a feature code and the direction it claims."""

    feature: str
    direction: Direction


@dataclass(frozen=True)
class Answer:
    """A validated answer: {decision, pd, factors: [{feature, direction}], summary}."""

    decision: Decision
    pd: float
    factors: tuple[CitedFactor, ...]
    summary: str

    def to_dict(self) -> dict[str, Any]:
        """The answer as the JSON object the model returned (keys in the schema order)."""
        return {
            "decision": self.decision,
            "pd": self.pd,
            "factors": [{"feature": f.feature, "direction": f.direction} for f in self.factors],
            "summary": self.summary,
        }


@dataclass(frozen=True)
class LLMConfig:
    """Model and budgets for one explanation. Temperature and seed are fixed (module constants)."""

    model: str
    max_attempts: int = MAX_ATTEMPTS
    max_tool_calls: int = MAX_TOOL_CALLS

    def __post_init__(self) -> None:
        if not self.model:
            raise ValueError(f"the Gemini model name is empty (D-21 uses {GEMINI_MODEL})")
        if self.max_attempts < 1 or self.max_tool_calls < 1:
            raise ValueError("max_attempts and max_tool_calls must be at least 1")


@dataclass(frozen=True)
class RetryPolicy:
    """Pauses for rate limits and transient server errors: ``initial_delay_s`` doubling up to
    ``max_delay_s``, for at most ``max_retries`` repeats of one call."""

    max_retries: int = 5
    initial_delay_s: float = 10.0
    max_delay_s: float = 120.0
    status_codes: tuple[int, ...] = (429, 500, 503, 504)

    def delay(self, retry: int, requested_s: float | None = None) -> float:
        """Seconds to wait before repeat number ``retry`` (0-based)."""
        backoff = min(self.initial_delay_s * 2**retry, self.max_delay_s)
        return max(backoff, requested_s or 0.0)


@dataclass(frozen=True)
class ToolCall:
    """One function call the model made, and whether the tool answered without an error."""

    name: str
    args: Mapping[str, Any] = field(hash=False)
    ok: bool


@dataclass(frozen=True)
class LLMResult:
    """The validated answer and how it was reached (for the eval)."""

    answer: Answer
    attempts: int
    invalid_reasons: tuple[str, ...]
    tool_calls: tuple[ToolCall, ...]
    api_retries: int


class GenerateClient(Protocol):
    """What GeminiExplainer needs from google.genai.Client: ``client.models.generate_content``."""

    @property
    def models(self) -> Any: ...


def parse_answer(text: str | None) -> Answer:
    """Validate the model's final text; raise InvalidAnswerError with the first problem found.

    Valid: one JSON object (optionally inside one ```json fence) with exactly the keys
    decision ("approve" or "reject"), pd (a number in [0, 1]), factors (a list of objects with
    exactly feature, a non-empty string, and direction, "raises risk" or "lowers risk"; no
    feature twice) and summary (a non-empty string).
    """
    if text is None or not text.strip():
        raise InvalidAnswerError("the reply has no text")
    body = text.strip()
    fenced = _FENCE.match(body)
    if fenced:
        body = fenced.group("body").strip()
    try:
        data = json.loads(body)
    except json.JSONDecodeError as err:
        raise InvalidAnswerError(f"not JSON ({err.msg} at position {err.pos})") from err
    if not isinstance(data, dict):
        raise InvalidAnswerError("the JSON is not an object")
    _require_keys(data, ANSWER_KEYS, "the answer")
    decision = data["decision"]
    if decision not in DECISIONS:
        raise InvalidAnswerError(f"decision must be one of {list(DECISIONS)}, got {decision!r}")
    pd_value = data["pd"]
    if isinstance(pd_value, bool) or not isinstance(pd_value, (int, float)):
        raise InvalidAnswerError(f"pd must be a number, got {pd_value!r}")
    if not (math.isfinite(pd_value) and 0 <= pd_value <= 1):
        raise InvalidAnswerError(f"pd must lie in [0, 1], got {pd_value!r}")
    summary = data["summary"]
    if not isinstance(summary, str) or not summary.strip():
        raise InvalidAnswerError("summary must be a non-empty string")
    return Answer(
        decision=decision,
        pd=float(pd_value),
        factors=_parse_factors(data["factors"]),
        summary=summary,
    )


def _parse_factors(raw: object) -> tuple[CitedFactor, ...]:
    if not isinstance(raw, list):
        raise InvalidAnswerError("factors must be a list")
    factors = []
    for position, item in enumerate(raw):
        if not isinstance(item, dict):
            raise InvalidAnswerError(f"factors[{position}] is not an object")
        _require_keys(item, FACTOR_KEYS, f"factors[{position}]")
        feature, direction = item["feature"], item["direction"]
        if not isinstance(feature, str) or not feature.strip():
            raise InvalidAnswerError(f"factors[{position}].feature must be a non-empty string")
        if direction not in DIRECTIONS:
            raise InvalidAnswerError(
                f"factors[{position}].direction must be one of {list(DIRECTIONS)}, got {direction!r}"
            )
        factors.append(CitedFactor(feature=feature, direction=direction))
    features = [f.feature for f in factors]
    if len(set(features)) != len(features):
        raise InvalidAnswerError("a feature is cited twice")
    return tuple(factors)


def _require_keys(data: Mapping[str, Any], keys: Sequence[str], what: str) -> None:
    missing = [key for key in keys if key not in data]
    extra = sorted(set(data) - set(keys))
    if missing or extra:
        raise InvalidAnswerError(f"{what} must have exactly the keys {list(keys)}; "
                                 f"missing {missing}, unexpected {extra}")


def load_system_prompt(path: Path = SYSTEM_PROMPT_PATH) -> str:
    """The system prompt; refuses the stub that marks a prompt Andrew has not written yet."""
    if not path.is_file():
        raise FileNotFoundError(f"{path} not found")
    text = path.read_text(encoding="utf-8").strip()
    if not text or STUB_MARKER in text:
        raise ValueError(
            f"{path.name} is still a stub ({STUB_MARKER!r}): write the system prompt first, "
            "or pass another file with --prompt"
        )
    return text


def function_declarations() -> list[types.FunctionDeclaration]:
    """The two tools as Gemini function declarations: one integer argument, sk_id."""
    parameters = {
        "type": "object",
        "properties": {
            "sk_id": {"type": "integer", "description": "The applicant's SK_ID_CURR."}
        },
        "required": ["sk_id"],
    }
    return [
        types.FunctionDeclaration(name=name, description=description, parameters_json_schema=parameters)
        for name, description in TOOL_DESCRIPTIONS.items()
    ]


def generate_config(system_prompt: str) -> types.GenerateContentConfig:
    """Request settings: system prompt, temperature 0, fixed seed, the two tools, and no
    automatic function calling (the calls are answered in GeminiExplainer)."""
    return types.GenerateContentConfig(
        system_instruction=system_prompt,
        temperature=TEMPERATURE,
        seed=SEED,
        tools=[types.Tool(function_declarations=function_declarations())],
        automatic_function_calling=types.AutomaticFunctionCallingConfig(disable=True),
    )


def run_tool(tools: CreditTools, call: types.FunctionCall) -> tuple[dict[str, Any], bool]:
    """Answer one function call: ({"output": ...}, True) or ({"error": ...}, False).

    Errors the model can explain to the analyst (unknown applicant, bad argument, unknown
    tool) go back to it. A missing PD cutoff is a configuration error and is raised.
    """
    handlers: Mapping[str, Callable[[int], dict[str, Any]]] = {
        "score_applicant": tools.score_applicant,
        "explain_decision": tools.explain_decision,
    }
    handler = handlers.get(call.name or "")
    if handler is None:
        return {"error": f"unknown tool {call.name!r}; use {sorted(handlers)}"}, False
    args = dict(call.args or {})
    sk_id = args.get("sk_id")
    if isinstance(sk_id, float) and sk_id.is_integer():
        sk_id = int(sk_id)  # JSON numbers can arrive as floats
    if set(args) != {"sk_id"} or isinstance(sk_id, bool) or not isinstance(sk_id, int):
        return {"error": f"{call.name} takes exactly one integer argument sk_id, got {args}"}, False
    try:
        return {"output": handler(sk_id)}, True
    except CutoffNotSetError:
        raise
    except UnknownApplicantError as err:
        return {"error": str(err.args[0])}, False
    except (TypeError, ValueError) as err:
        return {"error": str(err)}, False


def requested_retry_delay(error: errors.APIError) -> float | None:
    """The delay a 429 response asks for (google.rpc.RetryInfo "retryDelay": "37s"), if any."""
    details = error.details if isinstance(error.details, dict) else {}
    body = details.get("error", details)
    for item in body.get("details", []) if isinstance(body, dict) else []:
        delay = item.get("retryDelay") if isinstance(item, dict) else None
        if isinstance(delay, str) and delay.endswith("s"):
            try:
                return float(delay[:-1])
            except ValueError:
                return None
    return None


def generate_with_retry(
    client: GenerateClient,
    *,
    model: str,
    contents: list[types.Content],
    config: types.GenerateContentConfig,
    retry: RetryPolicy,
    sleep: Callable[[float], None] = time.sleep,
) -> tuple[types.GenerateContentResponse, int]:
    """One generate_content call, repeated after a pause on rate limits and transient errors;
    returns the response and the number of repeats. Other API errors are raised at once."""
    for attempt in range(retry.max_retries + 1):
        try:
            response = client.models.generate_content(model=model, contents=contents, config=config)
            return response, attempt
        except errors.APIError as err:
            if err.code not in retry.status_codes or attempt == retry.max_retries:
                raise
            sleep(retry.delay(attempt, requested_retry_delay(err)))
    raise AssertionError("unreachable")  # the loop returns or raises


class GeminiExplainer:
    """Asks Gemini to explain one applicant's decision with the tools; validates the answer.

    State: the client, the tools, the system prompt and the budgets. ``sleep`` is passed in
    so tests run without waiting.
    """

    def __init__(
        self,
        client: GenerateClient,
        tools: CreditTools,
        system_prompt: str,
        config: LLMConfig,
        *,
        retry: RetryPolicy = RetryPolicy(),
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        self._client = client
        self._tools = tools
        self._config = config
        self._generate_config = generate_config(system_prompt)
        self._retry = retry
        self._sleep = sleep

    def explain(self, sk_id: int) -> LLMResult:
        """The validated answer for one applicant; AnswerFailedError if none within budget."""
        contents = [
            types.Content(role="user", parts=[types.Part.from_text(text=USER_MESSAGE.format(sk_id=sk_id))])
        ]
        reasons: list[str] = []
        calls: list[ToolCall] = []
        api_retries = 0
        for attempt in range(1, self._config.max_attempts + 1):
            text, retries = self._converse(contents, calls)
            api_retries += retries
            try:
                answer = parse_answer(text)
            except InvalidAnswerError as err:
                reasons.append(str(err))
                contents.append(
                    types.Content(
                        role="user",
                        parts=[types.Part.from_text(text=REPAIR_MESSAGE.format(reason=err))],
                    )
                )
                continue
            return LLMResult(answer, attempt, tuple(reasons), tuple(calls), api_retries)
        raise AnswerFailedError(
            f"no valid answer for SK_ID_CURR {sk_id} in {self._config.max_attempts} attempts: "
            f"{reasons[-1]}",
            reasons,
        )

    def _converse(self, contents: list[types.Content], calls: list[ToolCall]) -> tuple[str | None, int]:
        """Run model turns, answering function calls, until the model replies without one.
        ``contents`` and ``calls`` grow in place; returns the final text and the API repeats."""
        retries = 0
        while True:
            response, repeats = generate_with_retry(
                self._client,
                model=self._config.model,
                contents=contents,
                config=self._generate_config,
                retry=self._retry,
                sleep=self._sleep,
            )
            retries += repeats
            candidate = response.candidates[0] if response.candidates else None
            if candidate is None or candidate.content is None:
                reason = candidate.finish_reason if candidate is not None else response.prompt_feedback
                return f"<no content: {reason}>", retries
            contents.append(candidate.content)  # unchanged: keeps thought signatures
            function_calls = response.function_calls or []
            if not function_calls:
                return response.text, retries
            if len(calls) + len(function_calls) > self._config.max_tool_calls:
                raise AnswerFailedError(
                    f"the model asked for more than {self._config.max_tool_calls} tool calls"
                )
            parts = []
            for call in function_calls:
                result, ok = run_tool(self._tools, call)
                calls.append(ToolCall(name=call.name or "", args=dict(call.args or {}), ok=ok))
                parts.append(
                    types.Part(
                        function_response=types.FunctionResponse(
                            id=call.id, name=call.name, response=result
                        )
                    )
                )
            # The Gemini Developer API accepts only the roles "user" and "model" (a live call
            # with role="tool", as in the SDK README, fails with 400 INVALID_ARGUMENT).
            contents.append(types.Content(role="user", parts=parts))


def make_client(env_path: Path = ENV_PATH) -> Any:
    """A google.genai Client with the key from GEMINI_API_KEY (loaded from .env if present).
    The key is passed on, never printed."""
    from dotenv import load_dotenv
    from google import genai

    load_dotenv(env_path, override=False)
    key = os.environ.get(API_KEY_VARIABLE)
    if not key:
        raise RuntimeError(f"{API_KEY_VARIABLE} is not set: put it in .env (never commit .env)")
    # attempts=1 turns off the SDK's own retries, so RetryPolicy is the only one and every
    # repeat is counted in LLMResult.api_retries; a request may take at most two minutes.
    options = types.HttpOptions(
        retry_options=types.HttpRetryOptions(attempts=1), timeout=REQUEST_TIMEOUT_MS
    )
    return genai.Client(api_key=key, http_options=options)


def sleep_with_note(seconds: float) -> None:
    """time.sleep that first says on stderr why the CLI is waiting."""
    print(f"rate limit or busy server: waiting {seconds:.0f} s", file=sys.stderr, flush=True)
    time.sleep(seconds)


def brief(answer: Answer) -> dict[str, Any]:
    """What may be printed in shared logs: the keys and the cited factors, no PD or summary."""
    return {
        "keys": list(answer.to_dict()),
        "factors": [{"feature": f.feature, "direction": f.direction} for f in answer.factors],
    }


def main(argv: Sequence[str] | None = None) -> int:
    """CLI: explain one valid applicant's decision with Gemini and print the validated JSON."""
    parser = argparse.ArgumentParser(prog="python -m credit_risk.llm", description=__doc__.split("\n")[0])
    parser.add_argument("sk_id", type=int, help="SK_ID_CURR of a valid applicant")
    parser.add_argument("--model", default=GEMINI_MODEL, help=f"Gemini model (default {GEMINI_MODEL}, D-21)")
    parser.add_argument("--cutoff", type=float, default=DECISION_CUTOFF,
                        help=f"PD cutoff (default {DECISION_CUTOFF}, D-20)")
    parser.add_argument("--prompt", type=Path, default=SYSTEM_PROMPT_PATH, help="system prompt file")
    parser.add_argument("--max-attempts", type=int, default=MAX_ATTEMPTS)
    parser.add_argument("--brief", action="store_true", help="print only the keys and cited factors")
    args = parser.parse_args(argv)
    # Checked before the prompt and the data are loaded, so a typo fails at once.
    if not args.model:
        parser.error(f"the Gemini model name is empty (D-21 uses {GEMINI_MODEL})")
    try:
        check_cutoff(args.cutoff)
    except ValueError as err:
        parser.error(str(err))
    system_prompt = load_system_prompt(args.prompt)
    config = LLMConfig(model=args.model, max_attempts=args.max_attempts)
    tools = CreditTools.from_project(cutoff=args.cutoff)
    explainer = GeminiExplainer(make_client(), tools, system_prompt, config, sleep=sleep_with_note)
    result = explainer.explain(args.sk_id)
    output = brief(result.answer) if args.brief else result.answer.to_dict()
    print(json.dumps(output, ensure_ascii=False, indent=2))
    print(
        f"attempts {result.attempts}, tool calls {[c.name for c in result.tool_calls]}, "
        f"API retries {result.api_retries}",
        file=sys.stderr,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
