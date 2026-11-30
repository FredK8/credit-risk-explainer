"""Tests for credit_risk.report: the waterfall picks, the figures and factors.md.

Figures run on the non-interactive Agg backend; only the PNG signature is checked.
"""

from pathlib import Path
from typing import Any

import matplotlib
import numpy as np
import pandas as pd
import pytest

from credit_risk.explain import ShapExplainer
from credit_risk.report import (
    WaterfallTarget,
    pick_waterfall_applicants,
    plot_beeswarm,
    plot_waterfall,
    write_factors_md,
)

matplotlib.use("Agg")

PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"


class TestWaterfallApplicants:
    def test_closest_pd_to_each_target(self) -> None:
        pd_by_id = pd.Series([0.02, 0.09, 0.11, 0.30, 0.01], index=[5, 4, 3, 2, 1])
        targets = (
            WaterfallTarget("low", "low", pd_level=0.0),
            WaterfallTarget("mid", "mid", pd_level=0.10),  # 0.09 and 0.11 are equally close
            WaterfallTarget("top", "top", pd_quantile=1.0),
        )
        picked = pick_waterfall_applicants(pd_by_id, targets)
        assert picked["low"] == {"sk_id": 1, "pd": 0.01, "target_pd": 0.0}
        assert picked["mid"]["sk_id"] == 3  # ids 3 and 4 tie on distance up to rounding
        assert picked["top"] == {"sk_id": 2, "pd": 0.30, "target_pd": 0.30}

    def test_exact_tie_goes_to_the_smallest_id(self) -> None:
        pd_by_id = pd.Series([0.5, 0.5], index=[9, 2])
        picked = pick_waterfall_applicants(pd_by_id, (WaterfallTarget("x", "x", pd_level=0.5),))
        assert picked["x"]["sk_id"] == 2

    def test_target_needs_exactly_one_level(self) -> None:
        with pytest.raises(ValueError, match="exactly one"):
            WaterfallTarget("x", "x")
        with pytest.raises(ValueError, match="exactly one"):
            WaterfallTarget("x", "x", pd_quantile=0.5, pd_level=0.1)


class TestFigures:
    def test_beeswarm_restores_the_global_rng(
        self, tmp_path: Path, toy_explainer: ShapExplainer, toy_applicants: pd.DataFrame
    ) -> None:
        inputs = toy_explainer.model_inputs(toy_applicants)
        values, _ = toy_explainer.shap_values(inputs)
        np.random.seed(123)
        before = np.random.get_state()[1].copy()
        path = plot_beeswarm(values, inputs, tmp_path / "summary.png", max_display=5)
        assert path.read_bytes().startswith(PNG_SIGNATURE)
        np.testing.assert_array_equal(np.random.get_state()[1], before)

    @pytest.mark.parametrize("show_values", [True, False])
    def test_waterfall_writes_a_png(
        self,
        tmp_path: Path,
        toy_explainer: ShapExplainer,
        toy_applicants: pd.DataFrame,
        show_values: bool,
    ) -> None:
        inputs = toy_explainer.model_inputs(toy_applicants.iloc[:1])
        values, base_value = toy_explainer.shap_values(inputs)
        path = plot_waterfall(
            values.iloc[0],
            inputs.iloc[0],
            base_value,
            tmp_path / "waterfall.png",
            title="Toy",
            show_values=show_values,
        )
        assert path.read_bytes().startswith(PNG_SIGNATURE)

    def test_non_png_path_raises(self, tmp_path: Path) -> None:
        values = pd.DataFrame({"a": [0.1]})
        with pytest.raises(ValueError, match=r"\.png"):
            plot_beeswarm(values, values, tmp_path / "summary.svg")

    def test_beeswarm_gets_each_applicants_values(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        inputs = pd.DataFrame(
            {"x": [1.0, 2.0, 3.0, 4.0], "y": [10.0, 20.0, 30.0, 40.0]}, index=[104, 101, 103, 102]
        )
        values = inputs * 0.01  # each SHAP value is 1% of its own feature value
        captured = capture_plot(monkeypatch, "shap.plots.beeswarm")
        plot_beeswarm(values, inputs, tmp_path / "summary.png")
        explanation = captured["explanation"]
        np.testing.assert_allclose(explanation.values, explanation.data * 0.01)
        assert list(explanation.feature_names) == ["x", "y"]
        with pytest.raises(ValueError, match="different"):
            plot_beeswarm(values, inputs.sort_index(), tmp_path / "summary.png")

    def test_waterfall_gets_the_applicants_values(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        inputs = pd.DataFrame({"x": [1.0, 2.0], "y": [np.nan, 5.0]}, index=[7, 8])
        values = pd.DataFrame({"x": [0.3, -0.2], "y": [-0.1, 0.4]}, index=[7, 8])
        captured = capture_plot(monkeypatch, "shap.plots.waterfall")
        path = tmp_path / "w.png"
        plot_waterfall(values.loc[8], inputs.loc[8], -2.0, path, title="t", show_values=True)
        explanation = captured["explanation"]
        assert list(explanation.feature_names) == ["x", "y"]
        assert explanation.values.tolist() == [-0.2, 0.4]
        assert explanation.data.tolist() == [2.0, 5.0]
        with pytest.raises(ValueError, match="SHAP values are for 8"):
            plot_waterfall(values.loc[8], inputs.loc[7], -2.0, path, title="t", show_values=True)


def capture_plot(monkeypatch: pytest.MonkeyPatch, target: str) -> dict[str, Any]:
    """Replace a shap plot with one that records the Explanation it gets and draws nothing."""
    captured: dict[str, Any] = {}

    def fake_plot(explanation: Any, **kwargs: Any) -> None:
        captured["explanation"] = explanation
        import matplotlib.pyplot as plt

        plt.gca()

    monkeypatch.setattr(target, fake_plot)
    return captured


class TestFactorsMd:
    ENTRIES = (
        {
            "feature": "EXT_SOURCE_3",
            "name": "Score | external",
            "mean_abs_shap": 0.4,
            "direction_text": "higher -> lowers risk (rho = -0.95)",
        },
        {
            "feature": "DAYS_BIRTH",
            "name": "Age in days",
            "mean_abs_shap": 0.1,
            "direction_text": "non-monotonic (rho = +0.10)",
        },
    )

    def test_empty_interpretation_column(self, tmp_path: Path) -> None:
        path = write_factors_md(self.ENTRIES, tmp_path / "factors.md", n_rows=46127)
        lines = path.read_text(encoding="utf-8").splitlines()
        assert (
            "| Rank | Feature | Description | Mean abs SHAP | Direction | Economic interpretation |"
        ) in lines
        assert (
            "| 1 | `EXT_SOURCE_3` | Score \\| external | 0.4000 "
            "| higher -> lowers risk (rho = -0.95) |  |"
        ) in lines
        assert (
            "| 2 | `DAYS_BIRTH` | Age in days | 0.1000 | non-monotonic (rho = +0.10) |  |" in lines
        )
        assert any("46,127 valid applicants" in line for line in lines)

    def test_rerun_keeps_the_interpretation(self, tmp_path: Path) -> None:
        path = write_factors_md(self.ENTRIES, tmp_path / "factors.md", n_rows=10)
        text = path.read_text(encoding="utf-8").replace(
            "(rho = +0.10) |  |", "(rho = +0.10) | Younger applicants default more |"
        )
        path.write_text(text, encoding="utf-8")
        write_factors_md(self.ENTRIES, path, n_rows=10)
        lines = path.read_text(encoding="utf-8").splitlines()
        assert (
            "| 2 | `DAYS_BIRTH` | Age in days | 0.1000 | non-monotonic (rho = +0.10) "
            "| Younger applicants default more |"
        ) in lines
        assert any(
            line.startswith("| 1 | `EXT_SOURCE_3`") and line.endswith("|  |") for line in lines
        )
