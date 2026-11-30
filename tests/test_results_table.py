"""Tests for credit_risk.results_table on a hand-made metrics.json (no Kaggle data)."""

from typing import Any

import pytest

from credit_risk.results_table import (
    END_MARKER,
    START_MARKER,
    comparisons_table,
    eval_section,
    model_metrics_table,
    replace_block,
    results_markdown,
    shap_table,
)


def valid(gini: float) -> dict[str, float]:
    return {"roc_auc": (gini + 1) / 2, "gini": gini, "ks": 0.37, "pr_auc": 0.25, "brier": 0.067844,
            "mean_pd": 0.0803, "observed_default_rate": 0.0807}


def interval(d: float) -> dict[str, float]:
    return {"difference": d, "ci_low": d - 0.01, "ci_high": d + 0.01, "share_a_greater": 0.9}


METRICS: dict[str, Any] = {
    "split": {"train": {}},
    "logreg_baseline": {"valid": valid(0.4961)},
    "lightgbm": {"valid": valid(0.5083)},
    "comparisons": {
        "method": {"type": "paired bootstrap"},
        "lightgbm_vs_logreg_baseline": {
            "a": "lightgbm", "b": "logreg_baseline",
            "metrics": {"gini": interval(0.0122), "ks": interval(0.0079), "pr_auc": interval(0.0116),
                        "brier": interval(-0.0005)},
        },
    },
    "shap": {"global_top": [{"rank": r, "feature": f"F{r}", "mean_abs_shap": 1 / r} for r in range(1, 13)]},
}


def test_model_rows_in_order_and_missing_sections_skipped() -> None:
    lines = model_metrics_table(METRICS).splitlines()
    assert len(lines) == 4  # header, rule, logreg, lightgbm (the other sections are absent)
    assert lines[2] == "| Logistic regression (baseline) | 0.7480 | 0.4961 | 0.3700 | 0.2500 | 0.06784 | 0.0803 | 0.0807 |"
    assert lines[3].startswith("| **LightGBM (D-14, the model used)** | 0.7541 | 0.5083 |")


def test_comparisons_include_the_bureau_check_when_present() -> None:
    table = comparisons_table(METRICS)
    assert "| lightgbm - logreg_baseline | +0.0122 [+0.0022, +0.0222] |" in table
    assert "-0.00050 [-0.01050, +0.00950] |" in table
    with_bureau = {**METRICS, "lightgbm_with_bureau": {
        "valid": valid(0.5118),
        "paired_bootstrap_vs_lightgbm": {"a": "lightgbm_with_bureau", "b": "lightgbm",
                                         "metrics": METRICS["comparisons"]["lightgbm_vs_logreg_baseline"]["metrics"]},
    }}
    assert "| lightgbm_with_bureau - lightgbm |" in comparisons_table(with_bureau)
    assert "LightGBM + bureau features (Stage 3)" in model_metrics_table(with_bureau)


def test_shap_table_top_ten() -> None:
    lines = shap_table(METRICS).splitlines()
    assert len(lines) == 12
    assert lines[2] == "| 1 | `F1` | 1.0000 |"


def test_eval_section_placeholder_and_demoted_headings() -> None:
    assert "not been run" in eval_section(None)
    body = eval_section("# LLM faithfulness eval\n\nIntro.\n\n## Variant A\n\n| a | b |\n")
    assert "# LLM faithfulness eval" not in body
    assert "#### Variant A" in body and "| a | b |" in body


def test_results_markdown_has_every_section() -> None:
    text = results_markdown(METRICS, None)
    for heading in ("### Model metrics", "### Paired comparisons", "### Global SHAP factors", "### LLM faithfulness"):
        assert heading in text


def test_replace_block_keeps_the_rest() -> None:
    text = f"intro\n{START_MARKER}\nold table\n{END_MARKER}\noutro\n"
    replaced = replace_block(text, "new table\n")
    assert replaced == f"intro\n{START_MARKER}\n\nnew table\n\n{END_MARKER}\noutro\n"
    assert replace_block(replaced, "new table") == replaced  # idempotent


@pytest.mark.parametrize(
    "text", ["no markers", f"{END_MARKER}\n{START_MARKER}", f"{START_MARKER}{START_MARKER}{END_MARKER}"]
)
def test_replace_block_needs_one_pair_of_markers(text: str) -> None:
    with pytest.raises(ValueError, match="marker"):
        replace_block(text, "x")
