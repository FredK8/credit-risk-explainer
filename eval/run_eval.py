"""Stage 7: run the LLM faithfulness eval on a fixed sample of 30 valid applicants.

This script calls the Gemini API (free tier). Answers are cached in eval/cache/ (gitignored),
so an interrupted run resumes where it stopped and a rerun with the same model, prompt and
cutoff makes no new calls. Rate limits: llm.RetryPolicy waits and repeats a call on HTTP 429
and busy-server errors, and the run pauses ``--pause-s`` seconds after each new answer. If the
quota is exhausted for the day the run stops with the API error; the answers so far stay cached.

Every choice that changes the result is an argument without a default: the model, the cutoff,
the sample's bounds, whether a member of the AFFORDABILITY group counts as a returned factor,
and the pre-registered thresholds (DECISIONS.md, written before the first run). The scoring is
in credit_risk.faithfulness.

Usage (values below are placeholders, not decisions):

    uv run python eval/run_eval.py --variant A --prompt prompts/system.md \\
        --model <model> --cutoff <cutoff> \\
        --low-quantile <q> --high-quantile <q> --near-band <band> \\
        --allow-group-members <yes|no> \\
        --min-valid-json-rate <x> --min-top3-recall <x> --max-hallucinated-factor-rate <x>

Writes reports/metrics.json ["eval"][variant] (ids and numbers only) and reports/eval.md.
Prints aggregates only; no answer text and no feature values.
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Sequence
from pathlib import Path

from credit_risk.evaluate import METRICS_PATH, update_metrics_json
from credit_risk.faithfulness import (
    EVAL_CACHE_DIR,
    EVAL_REPORT_PATH,
    AnswerCache,
    SampleSpec,
    Thresholds,
    answer_from_record,
    cache_key,
    check_thresholds,
    collect_answers,
    draw_sample,
    eval_entry,
    prompt_fingerprint,
    score_answer,
    summarize,
    write_eval_report,
)
from credit_risk.llm import (
    MAX_ATTEMPTS,
    GeminiExplainer,
    LLMConfig,
    load_system_prompt,
    make_client,
    sleep_with_note,
)
from credit_risk.tools import CreditTools, check_cutoff


def parse_args(argv: Sequence[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(prog="python eval/run_eval.py", description=__doc__.split("\n")[0])
    parser.add_argument("--variant", required=True, help="prompt variant label, e.g. A or B")
    parser.add_argument("--prompt", type=Path, required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--cutoff", type=float, required=True)
    parser.add_argument("--low-quantile", type=float, required=True)
    parser.add_argument("--high-quantile", type=float, required=True)
    parser.add_argument("--near-band", type=float, required=True)
    parser.add_argument("--allow-group-members", choices=("yes", "no"), required=True)
    parser.add_argument("--min-valid-json-rate", type=float, required=True)
    parser.add_argument("--min-top3-recall", type=float, required=True)
    parser.add_argument("--max-hallucinated-factor-rate", type=float, required=True)
    parser.add_argument("--max-attempts", type=int, default=MAX_ATTEMPTS)
    parser.add_argument("--pause-s", type=float, default=6.0, help="pause after each new answer (free tier)")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> None:
    args = parse_args(argv)
    cutoff = check_cutoff(args.cutoff)
    prompt = load_system_prompt(args.prompt)
    spec = SampleSpec(low_quantile=args.low_quantile, high_quantile=args.high_quantile, near_band=args.near_band)
    thresholds = Thresholds(args.min_valid_json_rate, args.min_top3_recall, args.max_hallucinated_factor_rate)
    allow_members = args.allow_group_members == "yes"
    config = LLMConfig(model=args.model, max_attempts=args.max_attempts)

    tools = CreditTools.from_project(cutoff=cutoff)
    sample = draw_sample(tools.predict_pd(), cutoff, spec)
    explainer = GeminiExplainer(make_client(), tools, prompt, config, sleep=sleep_with_note)
    records = collect_answers(
        sample,
        explainer.explain,
        AnswerCache(EVAL_CACHE_DIR),
        lambda sk_id: cache_key(
            model=args.model, prompt=prompt, cutoff=cutoff, sk_id=sk_id, max_attempts=args.max_attempts
        ),
        pause_s=args.pause_s,
        sleep=sleep_with_note,
    )
    scores = [
        score_answer(
            applicant,
            answer_from_record(records[applicant.sk_id]),
            tools.explain_decision(applicant.sk_id),
            tools.score_applicant(applicant.sk_id),
            allow_group_members=allow_members,
            attempts=records[applicant.sk_id]["attempts"] or args.max_attempts,
        )
        for applicant in sample
    ]
    summary = summarize(scores)
    passed = check_thresholds(summary["overall"], thresholds)
    settings = {
        "model": args.model,
        "prompt": f"{args.prompt.as_posix()} (sha256 {prompt_fingerprint(prompt)})",
        "cutoff": cutoff,
        "temperature": 0.0,
        "max_attempts": args.max_attempts,
        "allow_group_members": allow_members,
        "n_applicants": len(sample),
    }
    entry = eval_entry(summary, passed, thresholds, spec, settings, scores)
    metrics = json.loads(METRICS_PATH.read_text(encoding="utf-8"))
    entries = {**metrics.get("eval", {}), args.variant: entry}
    update_metrics_json(METRICS_PATH, {"eval": entries})
    write_eval_report(EVAL_REPORT_PATH, entries)
    overall = summary["overall"]
    print(
        f"variant {args.variant}: valid JSON {overall['valid_json_rate']:.2f}, top-3 recall "
        f"{overall['top3_recall']:.2f}, hallucinated-factor rate {overall['hallucinated_factor_rate']}; "
        f"passed {passed}"
    )


if __name__ == "__main__":
    main()
