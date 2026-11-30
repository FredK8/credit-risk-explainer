# credit-risk-explainer — working rules for Claude Code

## What this project is
A probability-of-default (PD) model on the public Home Credit Default Risk data (Kaggle),
plus an LLM layer that explains a credit decision to an analyst through tools (MCP),
plus an eval that measures how faithful those explanations are.

Roles: Andrew (owner, economics background) makes the modelling and product decisions.
You implement them, propose options, and explain your code. Never make a decision for him silently.

## How we work
- One stage per session. Start in plan mode: restate the goal, list the files you will touch, then wait for "go".
- Decision points: when a choice changes results (split, imputation, feature exclusion, metric,
  cutoff, prompt design, eval criteria), STOP. Give 2–3 options with trade-offs and your
  recommendation, then wait for Andrew's choice.
- After he decides, append an entry to DECISIONS.md using the template below, with his choice and
  his reason. Never write an entry he has not confirmed.
- At the end of each stage: run `uv run pytest`, report the numbers from `reports/metrics.json`,
  summarise what you changed, and add one line to `docs/ai-log.md`: date · stage · what you did.
- Explain any non-obvious code in 1–2 sentences in the chat, so Andrew can defend it in an interview.
- Andrew reviews the diff and makes the commits himself. Do not commit or push.

## Data rules
- Raw data lives in `data/raw/` and is never committed. `.gitignore` must cover `data/`, `.env`, `.venv/`.
- Never print raw rows or whole files into the chat. Use shape, dtypes, describe, value_counts, small aggregates.
- Only the public Kaggle data may be sent to an external API (Gemini). No personal or real bank data in this repo.
- Secrets only via `.env` (`GEMINI_API_KEY`). Never hardcode, print or log them.

## ML rules
- Fixed seed: 42. Split as recorded in DECISIONS.md.
- Reported metrics: fit on train, tune on validation, evaluate on test exactly once at the end.
  The demo model may be refit on all labelled data only after the metrics are frozen.
- Every preprocessing step lives inside a scikit-learn Pipeline / ColumnTransformer (no fitting on full data, no leakage).
- Metrics: ROC-AUC, Gini = 2·AUC − 1, KS, PR-AUC, Brier score. Every number comes from code
  (`reports/metrics.json`), never typed by hand.
- Protected attributes are excluded from the features (fairness): every column in `PROTECTED_COLUMNS`
  in `features.py`, now `CODE_GENDER` (D-03), `NAME_FAMILY_STATUS` and `CNT_FAM_MEMBERS` (D-08).
  Do not add other protected attributes.
- `DAYS_EMPLOYED = 365243` is a placeholder value, not a real one. Handle it as recorded in DECISIONS.md.
- Check installed versions (`uv pip list`) before using version-sensitive APIs.

## Code rules
- Package code in `src/credit_risk/`, SQL in `sql/`, notebooks only for exploration and figures.
- Type hints, small functions, a pytest test for every metric and feature function
  (toy inputs with known answers). Tests must not need the Kaggle data: use small fixtures.
- OOP where there is state or a contract (readers/stores, sklearn-style transformers and models, frozen dataclasses for specs and configs); stateless computations (metrics such as Gini/KS, small helpers) stay plain functions.
- No spaghetti: one responsibility per class or function, dependencies passed in, no global mutable state, no abstraction layers without a second implementation.
- Figures go to `reports/figures/` as PNG.
- Dependencies via `uv add`; run everything via `uv run`.

## LLM layer rules
- The LLM may cite only the factors returned by the `explain_decision` tool. Any other factor counts as a failure in the eval.
- Output is structured JSON: `{decision, pd, factors: [{feature, direction}], summary}`, so the eval is
  deterministic (no LLM-as-judge). Temperature 0.
- Eval criteria are pre-registered in DECISIONS.md before the first run and are not changed after seeing results.

## DECISIONS.md entry template
```
### D-XX · <short title> · <YYYY-MM-DD>
- Options considered: …
- Choice (Andrew): …
- Why: …
- Effect on metrics, if measured: …
```
