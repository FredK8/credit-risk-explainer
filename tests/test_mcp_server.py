"""Tests for credit_risk.mcp_server: tools called on the server directly and through the mcp
SDK's in-process client (mcp 2.3: ``Client(server)``), on the toy model."""

import asyncio
from typing import Any

import pandas as pd
import pytest
from mcp import Client
from mcp.server.mcpserver import MCPServer
from mcp.server.mcpserver.exceptions import ToolError

from credit_risk.explain import ShapExplainer
from credit_risk.mcp_server import build_server
from credit_risk.tools import TOOL_DESCRIPTIONS, CreditTools


def server_for(
    explainer: ShapExplainer, applicants: pd.DataFrame, cutoff: float | None
) -> tuple[MCPServer, list[int]]:
    loads: list[int] = []

    def load() -> CreditTools:
        loads.append(1)
        return CreditTools(explainer, applicants, cutoff=cutoff)

    return build_server(load), loads


async def via_client(
    server: MCPServer, calls: list[tuple[str, dict[str, Any]]]
) -> tuple[Any, list[Any]]:
    async with Client(server) as client:
        listed = await client.list_tools()
        results = [await client.call_tool(name, args) for name, args in calls]
    return listed, results


class TestDirect:
    def test_results_equal_the_tools(
        self, toy_explainer: ShapExplainer, toy_applicants: pd.DataFrame
    ) -> None:
        server, loads = server_for(toy_explainer, toy_applicants, cutoff=0.1)
        assert loads == []
        sk_id = int(toy_applicants.index[0])
        reference = CreditTools(toy_explainer, toy_applicants, cutoff=0.1)
        scored = asyncio.run(server.call_tool("score_applicant", {"sk_id": sk_id}))
        explained = asyncio.run(server.call_tool("explain_decision", {"sk_id": sk_id}))
        assert scored.structured_content == reference.score_applicant(sk_id)
        assert explained.structured_content == reference.explain_decision(sk_id)
        assert loads == [1]

    def test_errors_are_tool_errors(
        self, toy_explainer: ShapExplainer, toy_applicants: pd.DataFrame
    ) -> None:
        server, _ = server_for(toy_explainer, toy_applicants, cutoff=None)
        sk_id = int(toy_applicants.index[0])
        with pytest.raises(ToolError, match="cutoff is not set"):
            asyncio.run(server.call_tool("score_applicant", {"sk_id": sk_id}))
        with pytest.raises(ToolError, match="999999 is not among"):
            asyncio.run(server.call_tool("explain_decision", {"sk_id": 999_999}))


class TestThroughTheClient:
    def test_listing_does_not_load_the_model(
        self, toy_explainer: ShapExplainer, toy_applicants: pd.DataFrame
    ) -> None:
        server, loads = server_for(toy_explainer, toy_applicants, cutoff=0.1)
        listed, _ = asyncio.run(via_client(server, []))
        tools = {tool.name: tool for tool in listed.tools}
        assert set(tools) == {"score_applicant", "explain_decision"}
        for name, tool in tools.items():
            assert tool.description == TOOL_DESCRIPTIONS[name]
            assert tool.input_schema["required"] == ["sk_id"]
            assert tool.input_schema["properties"]["sk_id"]["type"] == "integer"
        assert loads == []

    def test_calls_errors_and_bad_arguments(
        self, toy_explainer: ShapExplainer, toy_applicants: pd.DataFrame
    ) -> None:
        server, _ = server_for(toy_explainer, toy_applicants, cutoff=None)
        sk_id = int(toy_applicants.index[2])
        _, (explained, scored, unknown, bad) = asyncio.run(
            via_client(
                server,
                [
                    ("explain_decision", {"sk_id": sk_id}),
                    ("score_applicant", {"sk_id": sk_id}),
                    ("explain_decision", {"sk_id": 999_999}),
                    ("explain_decision", {"sk_id": "abc"}),
                ],
            )
        )
        reference = CreditTools(toy_explainer, toy_applicants, cutoff=None).explain_decision(sk_id)
        assert explained.is_error is False and explained.structured_content == reference
        assert scored.is_error is True and "cutoff is not set" in scored.content[0].text
        assert unknown.is_error is True and "999999 is not among" in unknown.content[0].text
        assert bad.is_error is True and "sk_id" in bad.content[0].text
