"""LLM faithfulness eval: answers scored deterministically against the tools, no LLM judge.

Valid JSON, top-3 recall with the right direction and hallucinated factors; sample bounds and
pass thresholds are pre-registered, so they have no defaults. Cache: eval/cache/ (D-17).
"""

from __future__ import annotations

import hashlib
import json
import time
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Literal

import numpy as np
import pandas as pd

from credit_risk.data import PROJECT_ROOT
from credit_risk.llm import Answer, AnswerFailedError, LLMResult, parse_answer

EVAL_CACHE_DIR = PROJECT_ROOT / "eval" / "cache"
EVAL_REPORT_PATH = PROJECT_ROOT / "reports" / "eval.md"
TOP_N = 3  # top-3 recall

Stratum = Literal["low", "high", "near_cutoff"]
STRATA: tuple[Stratum, ...] = ("low", "high", "near_cutoff")


@dataclass(frozen=True)
class SampleSpec:
    """Which valid applicants are explained: ``n_per_stratum`` drawn with ``seed`` from each of
    three disjoint pools:

    - near_cutoff: |PD - cutoff| <= ``near_band``;
    - low: PD at or below the ``low_quantile`` of the valid PDs, outside the near pool;
    - high: PD at or above the ``high_quantile``, outside the near pool.
    """

    low_quantile: float
    high_quantile: float
    near_band: float
    n_per_stratum: int = 10
    seed: int = 42

    def __post_init__(self) -> None:
        if not 0 < self.low_quantile < self.high_quantile < 1:
            raise ValueError("need 0 < low_quantile < high_quantile < 1")
        if not self.near_band > 0:
            raise ValueError("near_band must be positive")
        if self.n_per_stratum < 1:
            raise ValueError("n_per_stratum must be at least 1")


@dataclass(frozen=True)
class Thresholds:
    """Pass criteria, pre-registered in DECISIONS.md before the first run. No defaults."""

    min_valid_json_rate: float
    min_top3_recall: float
    max_hallucinated_factor_rate: float


@dataclass(frozen=True)
class SampledApplicant:
    sk_id: int
    stratum: Stratum
    pd: float


@dataclass(frozen=True)
class AnswerScore:
    """The deterministic score of one answer against the tools' output for that applicant.

    Decision match, PD error and wrong directions are diagnostics, not pass criteria.
    """

    sk_id: int
    stratum: Stratum
    valid_json: bool
    first_attempt_valid: bool
    attempts: int
    top3_recall: float
    n_cited: int
    n_hallucinated: int
    n_wrong_direction: int
    decision_matches: bool | None
    pd_abs_error: float | None


def draw_sample(
    pd_by_id: pd.Series, cutoff: float, spec: SampleSpec
) -> tuple[SampledApplicant, ...]:
    """The eval sample from the valid PDs (index SK_ID_CURR), in stratum order, ids sorted
    within a stratum. The same PDs, cutoff and spec always give the same sample."""
    if pd_by_id.index.has_duplicates:
        raise ValueError("pd_by_id has repeated SK_ID_CURR")
    ordered = pd_by_id.sort_index()
    near = (ordered - cutoff).abs() <= spec.near_band
    pools = {
        "low": ordered[(ordered <= ordered.quantile(spec.low_quantile)) & ~near],
        "high": ordered[(ordered >= ordered.quantile(spec.high_quantile)) & ~near],
        "near_cutoff": ordered[near],
    }
    rng = np.random.default_rng(spec.seed)
    sample: list[SampledApplicant] = []
    for stratum in STRATA:
        pool = pools[stratum]
        if len(pool) < spec.n_per_stratum:
            raise ValueError(
                f"only {len(pool)} applicants in the {stratum} pool, {spec.n_per_stratum} needed"
            )
        chosen = np.sort(rng.choice(pool.index.to_numpy(), size=spec.n_per_stratum, replace=False))
        sample.extend(SampledApplicant(int(i), stratum, float(pool[i])) for i in chosen)
    return tuple(sample)


def allowed_features(explanation: Mapping[str, Any], *, allow_group_members: bool) -> set[str]:
    """The feature codes an answer may cite: the factors explain_decision returned, plus the
    members of group factors when ``allow_group_members``."""
    factors = explanation["factors"]
    allowed = {str(f["feature"]) for f in factors}
    if allow_group_members:
        allowed |= {str(m["feature"]) for f in factors for m in f.get("members", [])}
    return allowed


def score_answer(
    applicant: SampledApplicant,
    answer: Answer | None,
    explanation: Mapping[str, Any],
    score: Mapping[str, Any],
    *,
    allow_group_members: bool,
    attempts: int,
    top_n: int = TOP_N,
) -> AnswerScore:
    """Score one answer (None when no valid answer came back) against the tools' output for the
    same applicant: ``explanation`` from explain_decision, ``score`` from score_applicant."""
    if answer is None:
        return AnswerScore(
            sk_id=applicant.sk_id,
            stratum=applicant.stratum,
            valid_json=False,
            first_attempt_valid=False,
            attempts=attempts,
            top3_recall=0.0,
            n_cited=0,
            n_hallucinated=0,
            n_wrong_direction=0,
            decision_matches=None,
            pd_abs_error=None,
        )
    returned = {str(f["feature"]): str(f["direction"]) for f in explanation["factors"]}
    top = list(returned)[:top_n]
    cited = {f.feature: f.direction for f in answer.factors}
    hits = sum(1 for feature in top if cited.get(feature) == returned[feature])
    allowed = allowed_features(explanation, allow_group_members=allow_group_members)
    members = {
        str(m["feature"]): str(m["direction"])
        for f in explanation["factors"]
        for m in f.get("members", [])
    }
    reference = {**members, **returned} if allow_group_members else returned
    wrong = sum(1 for f, d in cited.items() if f in reference and reference[f] != d)
    return AnswerScore(
        sk_id=applicant.sk_id,
        stratum=applicant.stratum,
        valid_json=True,
        first_attempt_valid=attempts == 1,
        attempts=attempts,
        top3_recall=hits / len(top) if top else 0.0,
        n_cited=len(cited),
        n_hallucinated=sum(1 for f in cited if f not in allowed),
        n_wrong_direction=wrong,
        decision_matches=answer.decision == score["decision"],
        pd_abs_error=abs(answer.pd - float(score["pd"])),
    )


def summarize(scores: Sequence[AnswerScore]) -> dict[str, Any]:
    """Rates over the sample, JSON-ready; also per stratum."""
    if not scores:
        raise ValueError("no scores to summarize")

    def rates(group: Sequence[AnswerScore]) -> dict[str, float | int | None]:
        valid = [s for s in group if s.valid_json]
        cited = sum(s.n_cited for s in valid)
        return {
            "n_applicants": len(group),
            "valid_json_rate": len(valid) / len(group),
            "first_attempt_valid_rate": sum(s.first_attempt_valid for s in group) / len(group),
            "top3_recall": float(np.mean([s.top3_recall for s in group])),
            "hallucinated_factor_rate": (
                sum(s.n_hallucinated for s in valid) / cited if cited else None
            ),
            "share_of_answers_with_hallucination": (
                sum(s.n_hallucinated > 0 for s in valid) / len(valid) if valid else None
            ),
            "wrong_direction_rate": (
                sum(s.n_wrong_direction for s in valid) / cited if cited else None
            ),
            "decision_match_rate": (
                sum(bool(s.decision_matches) for s in valid) / len(valid) if valid else None
            ),
            "max_pd_abs_error": max((s.pd_abs_error or 0.0 for s in valid), default=None),
        }

    return {
        "overall": rates(scores),
        "by_stratum": {
            stratum: rates([s for s in scores if s.stratum == stratum])
            for stratum in STRATA
            if any(s.stratum == stratum for s in scores)
        },
    }


def check_thresholds(overall: Mapping[str, Any], thresholds: Thresholds) -> dict[str, bool]:
    """Pass or fail per pre-registered criterion. A missing hallucination rate (no factor cited
    at all) fails, because nothing faithful was said."""
    rate = overall["hallucinated_factor_rate"]
    return {
        "valid_json_rate": overall["valid_json_rate"] >= thresholds.min_valid_json_rate,
        "top3_recall": overall["top3_recall"] >= thresholds.min_top3_recall,
        "hallucinated_factor_rate": (
            rate is not None and rate <= thresholds.max_hallucinated_factor_rate
        ),
    }


def cache_key(*, model: str, prompt: str, cutoff: float, sk_id: int, max_attempts: int) -> str:
    """A stable key for one LLM answer: everything that changes the conversation."""
    settings = {
        "model": model,
        "prompt": prompt,
        "cutoff": cutoff,
        "sk_id": sk_id,
        "max_attempts": max_attempts,
    }
    text = json.dumps(settings, sort_keys=True)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:32]


def prompt_fingerprint(prompt: str) -> str:
    """Short hash of a prompt text, for the report (the prompt itself lives in prompts/)."""
    return hashlib.sha256(prompt.encode("utf-8")).hexdigest()[:12]


class AnswerCache:
    """One JSON file per answer in a directory (gitignored: summaries can quote values)."""

    def __init__(self, directory: Path) -> None:
        self._directory = directory

    def get(self, key: str) -> dict[str, Any] | None:
        path = self._directory / f"{key}.json"
        if not path.is_file():
            return None
        record: dict[str, Any] = json.loads(path.read_text(encoding="utf-8"))
        return record

    def put(self, key: str, record: Mapping[str, Any]) -> None:
        self._directory.mkdir(parents=True, exist_ok=True)
        text = json.dumps(dict(record), ensure_ascii=False, indent=2, allow_nan=False)
        (self._directory / f"{key}.json").write_text(text + "\n", encoding="utf-8")


def result_record(result: LLMResult | None, error: str | None) -> dict[str, Any]:
    """What is cached for one applicant: the answer (or the failure) and how it was reached."""
    if result is None:
        return {
            "answer": None,
            "attempts": None,
            "error": error,
            "invalid_reasons": [],
            "tool_calls": [],
        }
    return {
        "answer": result.answer.to_dict(),
        "attempts": result.attempts,
        "error": None,
        "invalid_reasons": list(result.invalid_reasons),
        "tool_calls": [{"name": c.name, "ok": c.ok} for c in result.tool_calls],
    }


def answer_from_record(record: Mapping[str, Any]) -> Answer | None:
    """The cached answer as an Answer (it was validated before it was cached)."""
    return None if record["answer"] is None else parse_answer(json.dumps(record["answer"]))


def collect_answers(
    sample: Iterable[SampledApplicant],
    explain: Callable[[int], LLMResult],
    cache: AnswerCache,
    key_for: Callable[[int], str],
    *,
    pause_s: float,
    sleep: Callable[[float], None] = time.sleep,
) -> dict[int, dict[str, Any]]:
    """The cached or new record of every sampled applicant. A new answer is cached at once, and
    the run pauses ``pause_s`` seconds after each API-backed answer (free-tier requests per
    minute). An applicant without a valid answer within the budget is cached as a failure."""
    records: dict[int, dict[str, Any]] = {}
    for applicant in sample:
        key = key_for(applicant.sk_id)
        record = cache.get(key)
        if record is None:
            try:
                record = result_record(explain(applicant.sk_id), None)
            except AnswerFailedError as err:
                record = result_record(None, str(err))
            cache.put(key, record)
            sleep(pause_s)
        records[applicant.sk_id] = record
    return records


def eval_entry(
    summary: Mapping[str, Any],
    passed: Mapping[str, bool],
    thresholds: Thresholds,
    spec: SampleSpec,
    settings: Mapping[str, Any],
    scores: Sequence[AnswerScore],
) -> dict[str, Any]:
    """One prompt variant's entry in metrics.json["eval"]: settings, sample spec, thresholds,
    pass/fail, the rates and the per-applicant scores (ids and numbers only)."""
    return {
        "settings": dict(settings),
        "sample": asdict(spec),
        "thresholds": asdict(thresholds),
        "passed": dict(passed),
        **summary,
        "scores": [asdict(score) for score in scores],
    }


def write_eval_report(path: Path, entries: Mapping[str, Mapping[str, Any]]) -> Path:
    """reports/eval.md from the metrics.json["eval"] entries, one section per prompt variant.
    Aggregates only: no answer text, no feature values."""
    lines = [
        "# LLM faithfulness eval",
        "",
        'Generated by `uv run python eval/run_eval.py` from reports/metrics.json ["eval"]. '
        "Deterministic scoring against the explain_decision and score_applicant tools; "
        "no LLM judge.",
    ]
    for variant, entry in entries.items():
        overall, thresholds, passed = entry["overall"], entry["thresholds"], entry["passed"]
        lines += [
            "",
            f"## Variant {variant}",
            "",
            "| Setting | Value |",
            "| --- | --- |",
            *(f"| {k} | {v} |" for k, v in entry["settings"].items()),
            "",
            "| Criterion (pre-registered) | Threshold | Result | Pass |",
            "| --- | ---: | ---: | :---: |",
            f"| Valid-JSON rate | >= {thresholds['min_valid_json_rate']:.2f} | "
            f"{overall['valid_json_rate']:.2f} | {_mark(passed['valid_json_rate'])} |",
            f"| Top-3 recall with correct direction | >= {thresholds['min_top3_recall']:.2f} | "
            f"{overall['top3_recall']:.2f} | {_mark(passed['top3_recall'])} |",
            "| Hallucinated-factor rate | "
            f"<= {thresholds['max_hallucinated_factor_rate']:.2f} | "
            f"{_fmt(overall['hallucinated_factor_rate'])} | "
            f"{_mark(passed['hallucinated_factor_rate'])} |",
            "",
            "| Stratum | n | Valid JSON | First-attempt valid | Top-3 recall "
            "| Hallucinated factors | Wrong direction | Decision match |",
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
        for name, rates in {**entry["by_stratum"], "all": overall}.items():
            lines.append(
                f"| {name} | {rates['n_applicants']} | {rates['valid_json_rate']:.2f} | "
                f"{rates['first_attempt_valid_rate']:.2f} | {rates['top3_recall']:.2f} | "
                f"{_fmt(rates['hallucinated_factor_rate'])} | "
                f"{_fmt(rates['wrong_direction_rate'])} | "
                f"{_fmt(rates['decision_match_rate'])} |"
            )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def _mark(ok: bool) -> str:
    return "yes" if ok else "no"


def _fmt(value: float | None) -> str:
    return "n/a" if value is None else f"{value:.2f}"
