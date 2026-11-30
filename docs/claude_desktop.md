# Claude Desktop and MCP Inspector (Windows)

The MCP server `credit_risk.mcp_server` exposes two tools over stdio: `score_applicant` and
`explain_decision` (see `src/credit_risk/tools.py`). It uses the saved D-14 model and the
valid applicants, so the data and the model must exist locally first.

## Before you start

1. The parquet copies and the split exist: `data/processed/application_train.parquet` and
   `data/processed/split_ids.parquet` (`uv run python -m credit_risk.data`, then
   `uv run python -m credit_risk.split`).
2. The model exists: `models/lightgbm.joblib` and `models/lightgbm.json`
   (`uv run python -m credit_risk.train`).
3. The server starts: `uv run python -m credit_risk.mcp_server` prints nothing and waits on
   stdin (it speaks MCP, not text). Stop it with Ctrl+C.
4. `uv` is at `C:\Users\User\.local\bin\uv.exe` (`where uv`). Claude Desktop does not always
   see the PATH of your terminal, so the config below uses the full path.

## Claude Desktop config

Open Claude Desktop, then Settings > Developer > Edit Config. This opens
`%APPDATA%\Claude\claude_desktop_config.json` (for the Microsoft Store version the file can
be under `%LOCALAPPDATA%\Packages\Claude_*\LocalCache\Roaming\Claude\`). Add the server under
`mcpServers`, keeping any servers already there:

```json
{
  "mcpServers": {
    "credit-risk-explainer": {
      "command": "C:\\Users\\User\\.local\\bin\\uv.exe",
      "args": [
        "run",
        "--directory",
        "C:\\Users\\User\\Documents\\GitHub\\credit-risk-explainer",
        "python",
        "-m",
        "credit_risk.mcp_server"
      ]
    }
  }
}
```

`uv run --directory <repo>` runs the module with the repo's `.venv`, the versions pinned in
`uv.lock`. Backslashes are doubled because the file is JSON.

## Check it in Claude Desktop

1. Quit Claude Desktop completely (tray icon > Quit; closing the window is not enough) and
   start it again.
2. In a new chat, open the tools menu: `credit-risk-explainer` should be listed with
   `score_applicant` and `explain_decision`.
3. Ask: "Use the credit-risk-explainer tools to explain the credit decision for
   SK_ID_CURR 100006." (100006 is in the valid part.) Claude asks for permission before the
   first tool call.
4. Expected now:
   - `explain_decision` returns the PD and five factors, with `AFFORDABILITY` as one factor
     holding six members;
   - `score_applicant` returns `{pd, decision, cutoff}` with `cutoff` = 0.10
     (`DECISION_CUTOFF` in `src/credit_risk/tools.py`, D-20): `approve` when PD < 0.10.
     Restart Claude Desktop after changing it.
   - An id outside the valid part returns "SK_ID_CURR ... is not among the ... applicants".
5. The first call takes a few seconds: the server loads the model and the valid applicants
   then, not at start.
6. If the server does not appear, read `%APPDATA%\Claude\logs\mcp.log` and
   `%APPDATA%\Claude\logs\mcp-server-credit-risk-explainer.log`. Typical causes: a wrong path
   in the config, a missing `models/lightgbm.joblib`, or a model written with other package
   versions ("rerun credit_risk.train").

## MCP Inspector

The Inspector is a browser UI for calling the tools by hand. It needs Node.js
(`node --version`; v24 is installed). From any folder:

```powershell
npx @modelcontextprotocol/inspector C:\Users\User\.local\bin\uv.exe run --directory C:\Users\User\Documents\GitHub\credit-risk-explainer python -m credit_risk.mcp_server
```

1. Open the URL it prints (it includes a session token) and press Connect (transport: STDIO;
   the command and arguments are already filled in from the command line).
2. Tools > List Tools: both tools appear with the descriptions from `TOOL_DESCRIPTIONS` and
   an integer argument `sk_id`.
3. Run `explain_decision` with `sk_id` = 100006: the result has `structuredContent` with
   `sk_id`, `pd`, `base_value`, `log_odds` and `factors`.
4. Run `score_applicant`: an error result until the cutoff is set.
5. Stop the Inspector with Ctrl+C in the terminal.

## Data rule (D-17)

Tool results contain one applicant's feature values from the public Kaggle data. Answers,
screenshots or GIFs that show values stay out of git (the README and demo use value-free
material only). Sending the public Kaggle data to an LLM is allowed; real bank data is not.
