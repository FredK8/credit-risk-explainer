"""The two tools of the LLM layer: score_applicant and explain_decision (Stage 5).

The LLM may cite only the factors that ``explain_decision`` returns (CLAUDE.md). Both tools
look applicants up by SK_ID_CURR in a fixed pool of labelled rows and use the saved D-14 model
(D-16), so the PD and the factors are exactly those of the model whose metrics are reported.

- ``score_applicant(sk_id)`` -> ``{pd, decision, cutoff}``: approve when PD < cutoff, the
  convention of ``evaluate.cutoff_table``. The cutoff is Andrew's decision. Until it is made,
  ``DECISION_CUTOFF`` is None and score_applicant raises CutoffNotSetError; the options are in
  ``reports/cutoff_table.md`` (written by this module's ``main``).
- ``explain_decision(sk_id)`` -> the PD and the top-5 factors by |SHAP| (explain.py), with the
  AFFORDABILITY group counted as one factor that carries its six members inside (Andrew's
  choice, option (в)). It does not need the cutoff.

Pool: the D-05 valid part only, so a tool never explains an applicant the model was fitted
on, and the test part is never loaded. The label TARGET is dropped on loading, so no tool can
return it.

Usage: ``uv run python -m credit_risk.tools`` writes ``reports/cutoff_table.md`` (valid rows).
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from types import MappingProxyType
from typing import Any, Literal

import numpy as np
import numpy.typing as npt
import pandas as pd

from credit_risk.data import APPLICATION_TRAIN, ID_COLUMN, PROJECT_ROOT, DataPaths, ParquetStore
from credit_risk.evaluate import METRICS_PATH, cutoff_table, cutoff_table_markdown
from credit_risk.explain import (
    AFFORDABILITY,
    DESCRIPTIONS_FILE,
    TOP_FACTORS,
    ApplicantExplanation,
    Factor,
    FeatureGroup,
    FeatureNames,
    ShapExplainer,
    check_reported_model,
)
from credit_risk.split import Part, SplitStore, select_rows
from credit_risk.train import LIGHTGBM, MODELS_DIR, ModelStore, features_and_target, predict_pd

# Pending decision (docs/queue.md): the PD cutoff. None until Andrew picks one from
# reports/cutoff_table.md; score_applicant refuses to decide while it is None.
DECISION_CUTOFF: float | None = None
# Applicants the tools can look up. Never "test" before Stage 8 (CLAUDE.md).
TOOL_PARTS: tuple[Part, ...] = ("valid",)
FACTOR_GROUPS: tuple[FeatureGroup, ...] = (AFFORDABILITY,)
CUTOFF_TABLE_PATH = PROJECT_ROOT / "reports" / "cutoff_table.md"
# PD cutoffs for the table: every percentage point from 2% to 30% (mean PD on valid is about 8%).
CUTOFF_GRID: tuple[float, ...] = tuple(round(c / 100, 2) for c in range(2, 31))

Decision = Literal["approve", "reject"]
APPROVE: Decision = "approve"
REJECT: Decision = "reject"

# One text per tool, shared by the Gemini function declarations (llm.py) and the MCP server.
TOOL_DESCRIPTIONS: Mapping[str, str] = MappingProxyType(
    {
        "score_applicant": (
            "Score one loan applicant by SK_ID_CURR. Returns pd (the model's probability of "
            "default, 0-1), cutoff (the bank's PD cutoff) and decision: 'approve' when "
            "pd < cutoff, otherwise 'reject'."
        ),
        "explain_decision": (
            "Explain one applicant's PD by SK_ID_CURR. Returns pd and the top factors by "
            "absolute SHAP value (log-odds of default), largest first. Each factor has feature "
            "(code to cite), name (description), value (the applicant's value; null means "
            "missing), shap_value and direction ('raises risk' or 'lowers risk'). The "
            "AFFORDABILITY factor sums six loan-size and income features and lists them under "
            "members. These are the only factors that may be cited."
        ),
    }
)


class CutoffNotSetError(RuntimeError):
    """score_applicant was called before Andrew chose the PD cutoff."""


class UnknownApplicantError(KeyError):
    """The SK_ID_CURR is not in the tools' pool of applicants."""


def check_cutoff(cutoff: float | None) -> float:
    """The cutoff as a float strictly between 0 and 1; CutoffNotSetError while it is None."""
    if cutoff is None:
        raise CutoffNotSetError(
            "the PD cutoff is not set: choose one from reports/cutoff_table.md "
            "(pending decision in docs/queue.md) and set credit_risk.tools.DECISION_CUTOFF "
            "or pass it explicitly"
        )
    if isinstance(cutoff, bool) or not 0 < float(cutoff) < 1:
        raise ValueError(f"the PD cutoff must lie strictly between 0 and 1, got {cutoff!r}")
    return float(cutoff)


def decide(pd_value: float, cutoff: float) -> Decision:
    """Approve when PD < cutoff, reject otherwise (the convention of evaluate.cutoff_table)."""
    return APPROVE if pd_value < cutoff else REJECT


def factor_to_dict(factor: Factor) -> dict[str, Any]:
    """A factor as the tool returns it; a group factor also gets its members."""
    entry: dict[str, Any] = {
        "feature": factor.feature,
        "name": factor.name,
        "value": factor.value,
        "shap_value": factor.shap_value,
        "direction": factor.direction,
    }
    if factor.members:
        entry["members"] = [factor_to_dict(member) for member in factor.members]
    return entry


def explanation_to_dict(explanation: ApplicantExplanation) -> dict[str, Any]:
    """An ApplicantExplanation as the explain_decision tool returns it, JSON-ready."""
    return {
        "sk_id": explanation.sk_id,
        "pd": explanation.pd,
        "base_value": explanation.base_value,
        "log_odds": explanation.log_odds,
        "factors": [factor_to_dict(factor) for factor in explanation.factors],
    }


class CreditTools:
    """The tools over one pool of applicants: a fitted ShapExplainer, the applicants' raw
    application columns (index SK_ID_CURR, no TARGET) and the PD cutoff (None = not chosen)."""

    def __init__(
        self,
        explainer: ShapExplainer,
        applicants: pd.DataFrame,
        *,
        cutoff: float | None,
        groups: Sequence[FeatureGroup] = FACTOR_GROUPS,
        top_k: int = TOP_FACTORS,
    ) -> None:
        if applicants.index.name != ID_COLUMN or not applicants.index.is_unique:
            raise ValueError(f"applicants need a unique {ID_COLUMN} index")
        if "TARGET" in applicants.columns:
            raise ValueError("applicants must not carry the label TARGET")
        self._explainer = explainer
        self._applicants = applicants
        self._cutoff = None if cutoff is None else check_cutoff(cutoff)
        self._groups = tuple(groups)
        self._top_k = top_k

    @classmethod
    def from_project(
        cls,
        *,
        cutoff: float | None,
        parts: Sequence[Part] = TOOL_PARTS,
        paths: DataPaths | None = None,
        models_dir: Path = MODELS_DIR,
        metrics_path: Path = METRICS_PATH,
    ) -> CreditTools:
        """The saved D-14 model over the applicants of the given split parts.

        Checks, as explain.py does, that the model's valid Gini equals the one in metrics.json,
        so the tools never explain a stale pickle.
        """
        if "test" in parts:
            raise ValueError("the test part is not used before Stage 8")
        paths = paths or DataPaths.default()
        model = ModelStore(models_dir).load(LIGHTGBM.name)
        application = ParquetStore(paths.processed_dir).load(APPLICATION_TRAIN)
        split = SplitStore(paths.processed_dir).load()
        x_valid, y_valid = features_and_target(select_rows(application, split.valid))
        metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
        check_reported_model(model, x_valid, y_valid, metrics)
        ids = [sk_id for part in parts for sk_id in split.ids(part)]
        applicants, _ = features_and_target(select_rows(application, ids))
        names = FeatureNames.from_csv(paths.raw_dir / DESCRIPTIONS_FILE)
        return cls(ShapExplainer(model, names), applicants, cutoff=cutoff)

    @property
    def cutoff(self) -> float | None:
        """The PD cutoff, or None while it is not chosen."""
        return self._cutoff

    @property
    def applicant_ids(self) -> tuple[int, ...]:
        """The SK_ID_CURR of every applicant in the pool, in the pool's order."""
        return tuple(int(sk_id) for sk_id in self._applicants.index)

    def predict_pd(self) -> pd.Series:
        """PD of every applicant in the pool (index SK_ID_CURR)."""
        inputs = self._explainer.model_inputs(self._applicants)
        return pd.Series(self._explainer.predict_pd(inputs), index=inputs.index, name="pd")

    def score_applicant(self, sk_id: int) -> dict[str, Any]:
        """{pd, decision, cutoff} for one applicant; CutoffNotSetError while no cutoff is set."""
        cutoff = check_cutoff(self._cutoff)
        row = self._row(sk_id)
        inputs = self._explainer.model_inputs(row)
        pd_value = float(self._explainer.predict_pd(inputs)[0])
        return {"pd": pd_value, "decision": decide(pd_value, cutoff), "cutoff": cutoff}

    def explain_decision(self, sk_id: int) -> dict[str, Any]:
        """The PD and the top factors of one applicant, groups counted as one factor."""
        self._row(sk_id)  # a clear error for an unknown id
        explanation = self._explainer.explain_applicant(
            int(sk_id), self._applicants, self._top_k, self._groups
        )
        return explanation_to_dict(explanation)

    def _row(self, sk_id: int) -> pd.DataFrame:
        if isinstance(sk_id, bool) or not isinstance(sk_id, (int, np.integer)):
            raise TypeError(f"{ID_COLUMN} must be an integer, got {sk_id!r}")
        if sk_id not in self._applicants.index:
            raise UnknownApplicantError(
                f"{ID_COLUMN} {sk_id} is not among the {len(self._applicants):,} applicants "
                "the tools can look up"
            )
        return self._applicants.loc[[sk_id]]


def write_cutoff_table(y_true: npt.ArrayLike, pd_score: npt.ArrayLike, path: Path) -> Path:
    """Write reports/cutoff_table.md: the cutoff table on valid with a short header."""
    table = cutoff_table(y_true, pd_score, CUTOFF_GRID)
    labels, scores = np.asarray(y_true, dtype=float), np.asarray(pd_score, dtype=float)
    lines = [
        "# PD cutoff options",
        "",
        f"D-14 model (LightGBM with the D-04 ratios, uncalibrated per D-15) on the {len(labels):,} "
        f"valid applicants (D-05); observed default rate {labels.mean():.2%}, mean PD "
        f"{scores.mean():.2%}.",
        "An applicant is approved when PD < cutoff. Generated by "
        "`uv run python -m credit_risk.tools` with `evaluate.cutoff_table`; the cutoff itself "
        "is Andrew's decision (pending).",
        "",
        "- Approval rate: share of all applicants approved.",
        "- Bad rate among approved: share of the approved who defaulted.",
        "- Share of defaulters caught: share of all defaulters the cutoff rejects.",
        "",
        cutoff_table_markdown(table),
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines), encoding="utf-8")
    return path


def main() -> None:
    """Write reports/cutoff_table.md from the saved model's valid PDs (aggregates only)."""
    paths = DataPaths.default()
    model = ModelStore(MODELS_DIR).load(LIGHTGBM.name)
    application = ParquetStore(paths.processed_dir).load(APPLICATION_TRAIN)
    split = SplitStore(paths.processed_dir).load()
    x_valid, y_valid = features_and_target(select_rows(application, split.valid))
    metrics = json.loads(METRICS_PATH.read_text(encoding="utf-8"))
    check_reported_model(model, x_valid, y_valid, metrics)
    path = write_cutoff_table(y_valid, predict_pd(model, x_valid), CUTOFF_TABLE_PATH)
    print(f"cutoff table ({len(CUTOFF_GRID)} cutoffs, {len(y_valid):,} valid rows) -> "
          f"{path.relative_to(PROJECT_ROOT)}")


if __name__ == "__main__":
    main()
