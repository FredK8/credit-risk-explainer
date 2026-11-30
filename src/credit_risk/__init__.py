"""credit_risk: probability-of-default model, explanations and eval on the Home Credit data.

Modules: data (raw tables -> parquet copies), split (train/valid/test ids), features, bureau
(SQL bureau features), train, evaluate, explain (SHAP), tools (score_applicant,
explain_decision), llm (Gemini), mcp_server (MCP), faithfulness (LLM eval), results_table.
"""
