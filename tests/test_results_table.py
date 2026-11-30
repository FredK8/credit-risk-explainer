"""Tests for credit_risk.results_table on a hand-made metrics.json (no Kaggle data)."""

import copy
from typing import Any

import pytest

from credit_risk.results_table import (
    END_MARKER,
    GLANCE_END_MARKER,
    GLANCE_START_MARKER,
    START_MARKER,
    at_a_glance,
    comparisons_table,
    eval_section,
    final_comparison_table,
    final_cutoff_table,
    final_metrics_table,
    final_section,
    model_metrics_table,
    replace_block,
    results_markdown,
    shap_table,
    valid_outside_test_interval,
)


def valid(gini: float) -> dict[str, float]:
    return {
        "roc_auc": (gini + 1) / 2,
        "gini": gini,
        "ks": 0.37,
        "pr_auc": 0.25,
        "brier": 0.067844,
        "mean_pd": 0.0803,
        "observed_default_rate": 0.0807,
    }


def interval(d: float) -> dict[str, float]:
    return {"difference": d, "ci_low": d - 0.01, "ci_high": d + 0.01, "share_a_greater": 0.9}


METRICS: dict[str, Any] = {
    "split": {"train": {}},
    "logreg_baseline": {"valid": valid(0.4961)},
    "lightgbm": {"valid": valid(0.5083)},
    "comparisons": {
        "method": {"type": "paired bootstrap"},
        "lightgbm_vs_logreg_baseline": {
            "a": "lightgbm",
            "b": "logreg_baseline",
            "metrics": {
                "gini": interval(0.0122),
                "ks": interval(0.0079),
                "pr_auc": interval(0.0116),
                "brier": interval(-0.0005),
            },
        },
    },
    "shap": {
        "global_top": [
            {"rank": r, "feature": f"F{r}", "mean_abs_shap": 1 / r} for r in range(1, 13)
        ]
    },
}


def test_model_rows_skip_missing_sections() -> None:
    lines = model_metrics_table(METRICS).splitlines()
    assert len(lines) == 4  # header, rule, logreg, lightgbm (the other sections are absent)
    assert (
        lines[2]
        == "| Logistic regression (baseline) | 0.7480 | 0.4961 | 0.3700 | 0.2500 | 0.06784 "
        "| 0.0803 | 0.0807 |"
    )
    assert lines[3].startswith("| **LightGBM (D-14, the model used)** | 0.7541 | 0.5083 |")


def test_comparisons_include_the_bureau_check() -> None:
    table = comparisons_table(METRICS)
    assert "| lightgbm - logreg_baseline | +0.0122 [+0.0022, +0.0222] |" in table
    assert "-0.00050 [-0.01050, +0.00950] |" in table
    with_bureau = {
        **METRICS,
        "lightgbm_with_bureau": {
            "valid": valid(0.5118),
            "paired_bootstrap_vs_lightgbm": {
                "a": "lightgbm_with_bureau",
                "b": "lightgbm",
                "metrics": METRICS["comparisons"]["lightgbm_vs_logreg_baseline"]["metrics"],
            },
        },
    }
    assert "| lightgbm_with_bureau - lightgbm |" in comparisons_table(with_bureau)
    assert "LightGBM + bureau features (Stage 3)" in model_metrics_table(with_bureau)


def test_shap_table_top_ten() -> None:
    lines = shap_table(METRICS).splitlines()
    assert len(lines) == 12
    assert lines[2] == "| 1 | `F1` | 1.0000 |"


def test_eval_section() -> None:
    assert "not been run" in eval_section(None)
    body = eval_section("# LLM faithfulness eval\n\nIntro.\n\n## Variant A\n\n| a | b |\n")
    assert "# LLM faithfulness eval" not in body
    assert "#### Variant A" in body and "| a | b |" in body


def test_results_markdown_has_every_section() -> None:
    text = results_markdown(METRICS, None)
    for heading in (
        "### Model metrics",
        "### Paired comparisons",
        "### Global SHAP factors",
        "### LLM faithfulness",
    ):
        assert heading in text


def summary(value: float) -> dict[str, float]:
    return {**valid(value), "n_rows": 46127}


def ci(value: float) -> dict[str, float]:
    return {"value": value, "ci_low": value - 0.01, "ci_high": value + 0.01}


FINAL: dict[str, Any] = {
    **METRICS,
    "test_final": {
        "models": {
            name: {
                "test": summary(g),
                "intervals": {
                    "roc_auc": ci((g + 1) / 2),
                    "gini": ci(g),
                    "ks": ci(0.37),
                    "pr_auc": ci(0.25),
                    "brier": ci(0.067844),
                },
            }
            for name, g in (("lightgbm", 0.5), ("logreg_baseline", 0.49))
        },
        "cutoff": {
            "value": 0.1,
            "decision": "D-20",
            "valid": {
                "approval_rate": 0.753,
                "bad_rate_among_approved": 0.046,
                "share_of_defaulters_caught": 0.576,
            },
            "test": {
                "approval_rate": 0.75,
                "bad_rate_among_approved": 0.0471,
                "share_of_defaulters_caught": 0.5704,
            },
        },
        "paired_bootstrap": {
            "a": "lightgbm",
            "b": "logreg_baseline",
            "metrics": METRICS["comparisons"]["lightgbm_vs_logreg_baseline"]["metrics"],
        },
        "method": {"interval": "95% percentile bootstrap", "n_resamples": 2000, "seed": 42},
    },
}


def test_final_metrics_table() -> None:
    lines = final_metrics_table(FINAL).splitlines()
    assert lines[0] == (
        "| Metric | LightGBM (D-14), valid | LightGBM (D-14), test [95% CI] | "
        "Logistic regression, valid | Logistic regression, test [95% CI] |"
    )
    assert len(lines) == 2 + 5 + 2  # header, rule, five metrics with intervals, two point rows
    assert (
        lines[3] == "| Gini | 0.5083 | 0.5000 [0.4900, 0.5100] | 0.4961 | 0.4900 [0.4800, 0.5000] |"
    )
    assert (
        lines[6]
        == "| Brier | 0.06784 | 0.06784 [0.05784, 0.07784] | 0.06784 | 0.06784 [0.05784, 0.07784] |"
    )
    assert lines[7] == "| Mean PD | 0.0803 | 0.0803 | 0.0803 | 0.0803 |"


def test_final_cutoff_table_valid_then_test() -> None:
    lines = final_cutoff_table(FINAL).splitlines()
    assert lines[2] == "| 0.10 | valid | 75.3% | 4.6% | 57.6% |"
    assert lines[3] == "| 0.10 | test | 75.0% | 4.7% | 57.0% |"


def test_final_comparison_table() -> None:
    table = final_comparison_table(FINAL)
    assert table.startswith("| a - b (test, 2,000 paired bootstrap resamples) | Gini |")
    assert "| lightgbm - logreg_baseline | +0.0122 [+0.0022, +0.0222] |" in table


def test_valid_values_outside_test_intervals() -> None:
    # Every valid value is inside its +/- 0.01 test interval until LightGBM's Gini is narrowed.
    assert valid_outside_test_interval(FINAL) == []
    assert "Every valid value lies inside its test interval." in final_section(FINAL)
    narrowed = copy.deepcopy(FINAL)
    narrowed["test_final"]["models"]["lightgbm"]["intervals"]["gini"] = ci(0.49)
    assert valid_outside_test_interval(narrowed) == [("LightGBM (D-14)", "Gini")]
    assert "Valid values outside their test interval: LightGBM (D-14) Gini." in final_section(
        narrowed
    )


def test_final_section_comes_first() -> None:
    assert final_section(METRICS) == ""
    assert "Final evaluation" not in results_markdown(METRICS, None)
    text = results_markdown(FINAL, None)
    assert "46,127 test applicants" in final_section(FINAL)
    assert text.index("### Final evaluation on the test part (D-22)") < text.index(
        "### Model metrics"
    )


def test_at_a_glance_known_answer() -> None:
    assert at_a_glance(FINAL).splitlines() == [
        "**At a glance**: the D-14 LightGBM on the 46,127 held-out test applicants (D-22).",
        "",
        "- Gini 0.5000 (95% CI 0.4900 to 0.5100).",
        "- Gini gain over logistic regression +0.0122 "
        "(paired bootstrap, 95% CI +0.0022 to +0.0222).",
        "- Mean PD 8.03% against an observed default rate of 8.07%.",
        "- PD cutoff 0.10 (D-20): 75.0% approved, 4.7% bad rate among them, "
        "57.0% of defaulters caught.",
    ]


def test_at_a_glance_before_the_test_run() -> None:
    assert "not been evaluated" in at_a_glance(METRICS)


def test_replace_block_with_other_markers() -> None:
    text = f"{GLANCE_START_MARKER}\nold\n{GLANCE_END_MARKER}\n{START_MARKER}\nkept\n{END_MARKER}\n"
    replaced = replace_block(text, "new", GLANCE_START_MARKER, GLANCE_END_MARKER)
    assert replaced.startswith(f"{GLANCE_START_MARKER}\n\nnew\n\n{GLANCE_END_MARKER}")
    assert f"{START_MARKER}\nkept\n{END_MARKER}" in replaced


def test_replace_block_keeps_the_rest() -> None:
    text = f"intro\n{START_MARKER}\nold table\n{END_MARKER}\noutro\n"
    replaced = replace_block(text, "new table\n")
    assert replaced == f"intro\n{START_MARKER}\n\nnew table\n\n{END_MARKER}\noutro\n"
    assert replace_block(replaced, "new table") == replaced  # idempotent


@pytest.mark.parametrize(
    "text",
    ["no markers", f"{END_MARKER}\n{START_MARKER}", f"{START_MARKER}{START_MARKER}{END_MARKER}"],
)
def test_replace_block_needs_one_pair_of_markers(text: str) -> None:
    with pytest.raises(ValueError, match="marker"):
        replace_block(text, "x")
