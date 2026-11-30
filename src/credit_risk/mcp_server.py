"""MCP server (Stage 6): the two credit tools for Claude Desktop or any other MCP client.

mcp 2.3 (checked on the installed version): FastMCP was renamed ``MCPServer``
(``mcp.server.mcpserver``); the decorator API is the same. The tools wrap tools.py:

- ``score_applicant(sk_id)`` -> {pd, decision, cutoff};
- ``explain_decision(sk_id)`` -> the PD and the top-5 factors (AFFORDABILITY as one group).

Their descriptions are ``tools.TOOL_DESCRIPTIONS``, the same texts Gemini sees (llm.py).

- Loading: the D-14 model and the valid applicants are loaded on the first tool call, not at
  start, so the server answers the client's handshake and tool listing at once.
- Errors: an unknown applicant, a bad argument or a missing cutoff come back as a tool error
  with a clear message (``ToolError``); mcp hides the text of any other exception.
- Transport: stdio. Nothing may be printed to stdout, which carries the protocol; the loaders
  print nothing, and mcp logs to stderr.
- The PD cutoff is ``tools.DECISION_CUTOFF`` (0.10, D-20). Tools built with ``cutoff=None``
  make score_applicant return a tool error that says so, while explain_decision still works.

Usage: ``uv run python -m credit_risk.mcp_server`` (see docs/claude_desktop.md).
"""

from __future__ import annotations

import threading
from collections.abc import Callable
from typing import Any

from mcp.server.mcpserver import MCPServer
from mcp.server.mcpserver.exceptions import ToolError

from credit_risk.tools import (
    DECISION_CUTOFF,
    TOOL_DESCRIPTIONS,
    CreditTools,
    CutoffNotSetError,
    UnknownApplicantError,
)

SERVER_NAME = "credit-risk-explainer"
INSTRUCTIONS = (
    "Tools of a probability-of-default model trained on the public Home Credit data. "
    "Applicants are looked up by SK_ID_CURR (valid part of the split only). "
    "When explaining a decision, cite only the factors that explain_decision returns, with "
    "their directions; never add other reasons. A missing DAYS_EMPLOYED value means the "
    "applicant is not employed (pensioner or unemployed)."
)


class LazyTools:
    """Builds CreditTools on first use, once, also when two tool calls arrive together (mcp
    runs synchronous tools in worker threads)."""

    def __init__(self, load: Callable[[], CreditTools]) -> None:
        self._load = load
        self._tools: CreditTools | None = None
        self._lock = threading.Lock()

    def get(self) -> CreditTools:
        with self._lock:
            if self._tools is None:
                self._tools = self._load()
            return self._tools


def build_server(load_tools: Callable[[], CreditTools]) -> MCPServer:
    """An MCPServer with score_applicant and explain_decision over the tools ``load_tools``
    returns (called on the first tool call)."""
    tools = LazyTools(load_tools)
    server = MCPServer(SERVER_NAME, instructions=INSTRUCTIONS)

    @server.tool(name="score_applicant", description=TOOL_DESCRIPTIONS["score_applicant"])
    def score_applicant(sk_id: int) -> dict[str, Any]:
        return _as_tool_error(lambda: tools.get().score_applicant(sk_id))

    @server.tool(name="explain_decision", description=TOOL_DESCRIPTIONS["explain_decision"])
    def explain_decision(sk_id: int) -> dict[str, Any]:
        return _as_tool_error(lambda: tools.get().explain_decision(sk_id))

    return server


def _as_tool_error(call: Callable[[], dict[str, Any]]) -> dict[str, Any]:
    """Run a tool; turn the errors an analyst can act on into ToolError, whose text mcp shows."""
    try:
        return call()
    except UnknownApplicantError as err:
        raise ToolError(str(err.args[0])) from err
    except (CutoffNotSetError, TypeError, ValueError) as err:
        raise ToolError(str(err)) from err


def main() -> None:
    """Serve the tools over stdio for the saved D-14 model and the valid applicants."""
    build_server(lambda: CreditTools.from_project(cutoff=DECISION_CUTOFF)).run("stdio")


if __name__ == "__main__":
    main()
