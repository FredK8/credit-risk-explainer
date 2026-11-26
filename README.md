# credit-risk-explainer

A probability-of-default (PD) model on the public Home Credit Default Risk data (Kaggle),
an LLM layer that explains a credit decision to an analyst through MCP tools,
and an eval that measures how faithful those explanations are.

**Status:** Stage 0, project skeleton. No model yet.

## Data

TODO (Andrew)

## Commands

```bash
uv sync                                  # create .venv with all dependencies, including the dev group
uv run python scripts/check_raw_data.py  # compare data/raw with the original Kaggle files
uv run python -m credit_risk.data        # write parquet copies of the raw tables to data/processed/
uv run pytest                            # run the tests; real-data checks skip when data/raw is absent
```

## Layout

```text
src/credit_risk/   package: data, features, train, evaluate, explain, tools
sql/               SQL queries
notebooks/         exploration and figures only
tests/             pytest tests
reports/figures/   figures as PNG
docs/ai-log.md     log of AI-assisted work, one line per stage
DECISIONS.md       modelling and product decisions
```
