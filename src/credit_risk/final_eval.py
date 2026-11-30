"""Stage 8: the final evaluation on the test part, run once (D-22).

Nothing here changes the model, the features or the cutoff. Before the test part is read, two
checks on valid must pass:

- the saved D-14 model (models/lightgbm.joblib, D-16; uncalibrated, D-15) reproduces
  metrics.json["lightgbm"]["valid"];
- the logistic-regression baseline, refitted on the D-05 train part exactly as in Stage 1,
  reproduces the whole metrics.json["logreg_baseline"] entry.

If either check fails the run stops with the differing fields and the test part stays unread.
Then both models score the test part once:

- ``metric_summary`` with a 95% bootstrap interval for ROC-AUC, Gini, KS, PR-AUC and Brier
  (``evaluate.bootstrap_interval``: 2,000 stratified resamples, seed 42);
- the row of ``cutoff_table`` at the D-20 cutoff (0.10) for the D-14 model, with the same
  row on valid for comparison;
- ``paired_bootstrap`` of lightgbm vs logreg_baseline (Gini, KS, PR-AUC, Brier, the same
  settings as the Stage 2 comparison on valid).

The result goes to metrics.json["test_final"]. The run refuses to start when that section
already exists, so the test part is evaluated once.

Usage: ``uv run python -m credit_risk.final_eval``.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from types import MappingProxyType
from typing import Any

import numpy.typing as npt

from credit_risk.data import APPLICATION_TRAIN, PROJECT_ROOT, DataPaths, ParquetStore
from credit_risk.evaluate import (
    METRICS_PATH,
    Metric,
    bootstrap_interval,
    brier,
    cutoff_table,
    gini,
    ks_statistic,
    metric_summary,
    paired_bootstrap,
    pr_auc,
    roc_auc,
    update_metrics_json,
)
from credit_risk.split import SplitStore, select_rows
from credit_risk.tools import DECISION_CUTOFF
from credit_risk.train import (
    BASELINE,
    BOOTSTRAP_RESAMPLES,
    COMPARISON_METRICS,
    LIGHTGBM,
    MODELS_DIR,
    SEED,
    ModelStore,
    features_and_target,
    fit_logreg,
    logreg_result,
    predict_pd,
    train_and_valid_rows,
)

FINAL_SECTION = "test_final"
# The five metrics D-22 reports with an interval; mean PD and the observed rate are point values.
INTERVAL_METRICS: Mapping[str, Metric] = MappingProxyType(
    {"roc_auc": roc_auc, "gini": gini, "ks": ks_statistic, "pr_auc": pr_auc, "brier": brier}
)
# The same tolerance as explain.check_reported_model; a deterministic refit matches exactly.
REPRODUCE_TOLERANCE = 1e-12


def check_not_evaluated(metrics: Mapping[str, Any]) -> None:
    """Refuse a second evaluation: D-22 allows the test part to be scored once."""
    if FINAL_SECTION in metrics:
        raise RuntimeError(
            f"metrics.json already has '{FINAL_SECTION}': the test part is evaluated once (D-22)"
        )


def mismatches(computed: Any, reported: Any, *, tol: float = REPRODUCE_TOLERANCE, path: str = "") -> list[str]:
    """Paths (``a.b.c``) where two JSON-like values differ.

    Numbers differ when they are more than ``tol`` apart; everything else is compared with
    ``==``. A key present on one side only counts as a difference.
    """
    if isinstance(computed, Mapping) and isinstance(reported, Mapping):
        found: list[str] = []
        for key in sorted(set(computed) | set(reported), key=str):
            where = f"{path}.{key}" if path else str(key)
            if key not in computed or key not in reported:
                found.append(where)
            else:
                found.extend(mismatches(computed[key], reported[key], tol=tol, path=where))
        return found
    if _is_number(computed) and _is_number(reported):
        return [] if abs(computed - reported) <= tol else [path]
    return [] if computed == reported else [path]


def check_reproduced(name: str, computed: Mapping[str, Any], reported: Mapping[str, Any]) -> None:
    """Raise if ``computed`` does not reproduce the ``reported`` metrics.json entry ``name``."""
    differing = mismatches(computed, reported)
    if differing:
        raise RuntimeError(
            f"{name} does not reproduce metrics.json (differs at {differing}); stopping before "
            "the test part is read"
        )


def cutoff_row(y_true: npt.ArrayLike, pd_score: npt.ArrayLike, cutoff: float) -> dict[str, float]:
    """The ``cutoff_table`` row at one cutoff, JSON-ready."""
    row = cutoff_table(y_true, pd_score, (cutoff,)).iloc[0]
    return {str(column): float(value) for column, value in row.items()}


def final_entry(
    y_test: npt.ArrayLike,
    test_pd: Mapping[str, npt.ArrayLike],
    valid_cutoff_row: Mapping[str, float],
    *,
    cutoff: float,
    n_resamples: int = BOOTSTRAP_RESAMPLES,
    seed: int = SEED,
) -> dict[str, Any]:
    """The metrics.json["test_final"] entry from the test labels and each model's test PDs.

    ``test_pd`` must hold the D-14 model and the baseline under their metrics.json names;
    ``valid_cutoff_row`` is the D-14 model's cutoff row on valid, kept next to the test row.
    """
    missing = [name for name in (LIGHTGBM.name, BASELINE.name) if name not in test_pd]
    if missing:
        raise ValueError(f"test_pd must include {missing}")
    return {
        "decision": "D-22",
        "rows": "split.test",
        "models": {
            name: {
                "test": metric_summary(y_test, scores),
                "intervals": bootstrap_interval(
                    y_test, scores, INTERVAL_METRICS, n_resamples=n_resamples, seed=seed
                ),
            }
            for name, scores in test_pd.items()
        },
        "cutoff": {
            "value": float(cutoff),
            "decision": "D-20",
            "model": LIGHTGBM.name,
            "valid": dict(valid_cutoff_row),
            "test": cutoff_row(y_test, test_pd[LIGHTGBM.name], cutoff),
        },
        "paired_bootstrap": {
            "a": LIGHTGBM.name,
            "b": BASELINE.name,
            "metrics": paired_bootstrap(
                y_test,
                test_pd[LIGHTGBM.name],
                test_pd[BASELINE.name],
                COMPARISON_METRICS,
                n_resamples=n_resamples,
                seed=seed,
                stratified=True,
            ),
        },
        "method": {
            "interval": "95% percentile bootstrap",
            "n_resamples": n_resamples,
            "seed": seed,
            "stratified": True,
            "difference": "metric(a) - metric(b)",
            "covers": "sampling of the test rows only, not the randomness of training",
        },
        "checks": {
            LIGHTGBM.name: "saved D-14 model (D-16): valid metrics equal metrics.json before test was read",
            BASELINE.name: "refitted on split.train as in Stage 1: entry equals metrics.json before test was read",
        },
    }


def main() -> None:
    """Check both models on valid, then score the test part once and write metrics.json["test_final"].
    Prints aggregates only."""
    metrics = json.loads(METRICS_PATH.read_text(encoding="utf-8"))
    check_not_evaluated(metrics)
    paths = DataPaths.default()
    application = ParquetStore(paths.processed_dir).load(APPLICATION_TRAIN)
    split = SplitStore(paths.processed_dir).load()
    train_rows, valid_rows = train_and_valid_rows(application, split)
    x_valid, y_valid = features_and_target(valid_rows)

    lightgbm = ModelStore(MODELS_DIR).load(LIGHTGBM.name)
    lightgbm_valid_pd = predict_pd(lightgbm, x_valid)
    check_reproduced(
        LIGHTGBM.name, metric_summary(y_valid, lightgbm_valid_pd), metrics[LIGHTGBM.name]["valid"]
    )
    logreg = fit_logreg(BASELINE, train_rows)
    check_reproduced(BASELINE.name, logreg_result(BASELINE, logreg, valid_rows), metrics[BASELINE.name])
    print(f"checks passed on valid: {LIGHTGBM.name} (saved model) and {BASELINE.name} (refit)")

    # Only now is the test part read.
    x_test, y_test = features_and_target(select_rows(application, split.test))
    test_pd = {LIGHTGBM.name: predict_pd(lightgbm, x_test), BASELINE.name: predict_pd(logreg, x_test)}
    entry = final_entry(
        y_test,
        test_pd,
        cutoff_row(y_valid, lightgbm_valid_pd, DECISION_CUTOFF),
        cutoff=DECISION_CUTOFF,
    )
    update_metrics_json(METRICS_PATH, {FINAL_SECTION: entry})
    _print_report(entry, metrics)


def _is_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _print_report(entry: Mapping[str, Any], metrics: Mapping[str, Any]) -> None:
    for name, result in entry["models"].items():
        print(f"{name}: valid | test [95% CI]")
        valid = metrics[name]["valid"]
        for metric, interval in result["intervals"].items():
            d = 5 if metric == "brier" else 4
            print(
                f"  {metric:<7} {valid[metric]:.{d}f} | {interval['value']:.{d}f} "
                f"[{interval['ci_low']:.{d}f}, {interval['ci_high']:.{d}f}]"
            )
        test = result["test"]
        print(
            f"  mean PD {valid['mean_pd']:.4f} | {test['mean_pd']:.4f}; observed "
            f"{valid['observed_default_rate']:.4f} | {test['observed_default_rate']:.4f}"
        )
    for part in ("valid", "test"):
        row = entry["cutoff"][part]
        print(
            f"cutoff {entry['cutoff']['value']:.2f} on {part}: approval {row['approval_rate']:.1%}, "
            f"bad rate among approved {row['bad_rate_among_approved']:.1%}, "
            f"defaulters caught {row['share_of_defaulters_caught']:.1%}"
        )
    pair = entry["paired_bootstrap"]
    print(f"paired bootstrap on test, {pair['a']} - {pair['b']} (95% CI, share a - b > 0):")
    for metric, c in pair["metrics"].items():
        print(
            f"  {metric:<7} {c['difference']:+.4f} [{c['ci_low']:+.4f}, {c['ci_high']:+.4f}]  "
            f"{c['share_a_greater']:.3f}"
        )
    print(f"metrics -> {METRICS_PATH.relative_to(PROJECT_ROOT)} ['{FINAL_SECTION}']")


if __name__ == "__main__":
    main()
