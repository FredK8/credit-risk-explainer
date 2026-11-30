"""Tests for credit_risk.final_eval on toy labels and scores (no Kaggle data, no saved model)."""

import json
from typing import Any

import numpy as np
import pytest

from credit_risk.evaluate import metric_summary
from credit_risk.final_eval import (
    FINAL_SECTION,
    INTERVAL_METRICS,
    check_not_evaluated,
    check_reproduced,
    cutoff_row,
    final_entry,
    mismatches,
)

# The hand-computed cutoff example of test_evaluate.py: at 0.10, the applicants at 0.02, 0.04
# and 0.07 are approved (0.10 itself is not), one of them a defaulter; 3 of 4 defaulters rejected.
CUTOFF_Y = [0, 0, 1, 0, 0, 1, 0, 1, 0, 1]
CUTOFF_PD = [0.02, 0.04, 0.07, 0.10, 0.12, 0.16, 0.18, 0.22, 0.27, 0.40]


def test_check_not_evaluated_refuses_a_second_run() -> None:
    check_not_evaluated({"lightgbm": {}})  # no test_final yet: allowed
    with pytest.raises(RuntimeError, match="evaluated once"):
        check_not_evaluated({"lightgbm": {}, FINAL_SECTION: {}})


@pytest.mark.parametrize(
    ("computed", "reported", "expected"),
    [
        pytest.param({"a": {"b": 0.5, "n": 3}}, {"a": {"b": 0.5, "n": 3}}, [], id="equal"),
        pytest.param({"g": 0.5 + 1e-13}, {"g": 0.5}, [], id="within-tolerance"),
        pytest.param({"g": 0.5 + 1e-9}, {"g": 0.5}, ["g"], id="beyond-tolerance"),
        pytest.param({"a": {"b": 1, "c": 2}}, {"a": {"b": 1}}, ["a.c"], id="extra-key"),
        pytest.param({"w": None, "s": "x"}, {"w": "balanced", "s": "x"}, ["w"], id="non-numbers"),
        pytest.param({"f": True}, {"f": 1}, [], id="bool-equals-int-by-eq"),
        pytest.param({"f": True}, {"f": 1.5}, ["f"], id="bool-is-not-a-number"),
    ],
)
def test_mismatches(computed: Any, reported: Any, expected: list[str]) -> None:
    assert mismatches(computed, reported) == expected


def test_check_reproduced_names_the_differing_fields() -> None:
    check_reproduced("model", {"valid": {"gini": 0.5}}, {"valid": {"gini": 0.5}})
    with pytest.raises(RuntimeError, match=r"model does not reproduce.*valid\.gini.*before the test"):
        check_reproduced("model", {"valid": {"gini": 0.51}}, {"valid": {"gini": 0.5}})


def test_cutoff_row_on_the_hand_computed_example() -> None:
    row = cutoff_row(CUTOFF_Y, CUTOFF_PD, 0.10)
    assert row == pytest.approx(
        {
            "cutoff": 0.10,
            "approval_rate": 0.3,
            "bad_rate_among_approved": 1 / 3,
            "share_of_defaulters_caught": 0.75,
        }
    )
    assert all(type(value) is float for value in row.values())


def test_interval_metrics_are_the_first_five_of_metric_summary() -> None:
    assert list(INTERVAL_METRICS) == list(metric_summary([0, 1], [0.2, 0.8]))[:5]


@pytest.fixture
def toy_test() -> tuple[np.ndarray, dict[str, np.ndarray]]:
    """300 made-up applicants: a sharper model and a blurrier baseline of the same risk."""
    rng = np.random.default_rng(42)
    risk = rng.uniform(0.01, 0.3, size=300)
    y = rng.binomial(1, risk)
    noise = rng.normal(0, 0.08, size=300)
    return y, {
        "lightgbm": risk,
        "logreg_baseline": np.clip(risk + noise, 0.001, 0.999),
    }


def test_final_entry_structure_and_values(toy_test: tuple[np.ndarray, dict[str, np.ndarray]]) -> None:
    y, test_pd = toy_test
    valid_row = {"cutoff": 0.1, "approval_rate": 0.75, "bad_rate_among_approved": 0.046,
                 "share_of_defaulters_caught": 0.576}
    entry = final_entry(y, test_pd, valid_row, cutoff=0.10, n_resamples=30, seed=42)

    json.dumps(entry, allow_nan=False)  # JSON-ready, no NaN
    assert entry["decision"] == "D-22" and entry["rows"] == "split.test"
    assert entry["method"]["n_resamples"] == 30 and entry["method"]["stratified"] is True
    for name, scores in test_pd.items():
        model = entry["models"][name]
        assert model["test"] == metric_summary(y, scores)
        assert list(model["intervals"]) == list(INTERVAL_METRICS)
        for metric, interval in model["intervals"].items():
            assert interval["value"] == model["test"][metric]
            assert interval["ci_low"] <= interval["value"] <= interval["ci_high"]
    assert entry["cutoff"]["valid"] == valid_row
    assert entry["cutoff"]["test"] == cutoff_row(y, test_pd["lightgbm"], 0.10)
    pair = entry["paired_bootstrap"]
    assert (pair["a"], pair["b"]) == ("lightgbm", "logreg_baseline")
    assert list(pair["metrics"]) == ["gini", "ks", "pr_auc", "brier"]
    gini_difference = entry["models"]["lightgbm"]["test"]["gini"] - entry["models"]["logreg_baseline"]["test"]["gini"]
    assert pair["metrics"]["gini"]["difference"] == pytest.approx(gini_difference)


def test_final_entry_needs_both_models(toy_test: tuple[np.ndarray, dict[str, np.ndarray]]) -> None:
    y, test_pd = toy_test
    with pytest.raises(ValueError, match="logreg_baseline"):
        final_entry(y, {"lightgbm": test_pd["lightgbm"]}, {}, cutoff=0.10, n_resamples=5)
