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
uv run python -m credit_risk.train       # fit the baseline models on train, write validation metrics to reports/metrics.json
uv run pytest                            # run the tests; real-data checks skip when data/raw is absent
```

## Layout

```text
src/credit_risk/   package: data, split, features, train, evaluate, explain, tools
sql/               SQL queries
notebooks/         exploration and figures only
tests/             pytest tests
reports/figures/   figures as PNG
docs/ai-log.md     log of AI-assisted work, one line per stage
DECISIONS.md       modelling and product decisions
```
