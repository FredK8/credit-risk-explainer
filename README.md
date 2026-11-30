# credit-risk-explainer

A probability-of-default (PD) model on the public Home Credit Default Risk data (Kaggle),
an LLM layer that explains a credit decision to an analyst through MCP tools,
and an eval that measures how faithful those explanations are.

**Status:** Stage 1, logistic regression baseline. Validation metrics are in `reports/metrics.json`.

## Data

TODO (Andrew)

## Commands

```bash
uv sync                                  # create .venv with all dependencies, including the dev group
uv run python scripts/check_raw_data.py  # compare data/raw with the original Kaggle files
uv run python -m credit_risk.data        # write parquet copies of the raw tables to data/processed/
uv run python -m credit_risk.split       # D-05 split: data/processed/split_ids.parquet, counts to reports/metrics.json
uv run python -m credit_risk.train       # fit the models on train, write validation metrics to reports/metrics.json, save the D-14 model to models/
uv run python -m credit_risk.explain     # SHAP on valid: reports/figures/shap_*.png, docs/factors.md, reports/metrics.json ["shap"]
uv run pytest                            # run the tests; real-data checks skip when data/raw is absent
```

## Layout

```text
src/credit_risk/   package: data, split, features, train, evaluate, explain, tools
sql/               SQL queries
notebooks/         exploration and figures only
tests/             pytest tests
reports/figures/   figures as PNG (private/ holds per-applicant plots with feature values; not in git)
models/            fitted models saved by credit_risk.train (not in git, D-16)
docs/factors.md    global top-10 SHAP factors, with a column for their economic interpretation
docs/ai-log.md     log of AI-assisted work, one line per stage
DECISIONS.md       modelling and product decisions
```
