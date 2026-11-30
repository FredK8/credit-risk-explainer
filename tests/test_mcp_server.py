"""Tests for credit_risk.mcp_server: the tools called directly on the server and through the
mcp SDK's in-process client (mcp 2.3: ``Client(server)``). Synthetic model, no Kaggle data."""

import asyncio
from typing import Any

import pandas as pd
import pytest
from mcp import Client
from mcp.server.mcpserver import MCPServer
from mcp.server.mcpserver.exceptions import ToolError
from sklearn.pipeline import Pipeline

from credit_risk.explain import FeatureNames, ShapExplainer
from credit_risk.mcp_server import build_server
from credit_risk.tools import TOOL_DESCRIPTIONS, CreditTools
from credit_risk.train import features_and_target


@pytest.fixture(scope="module")
def applicants(toy_parts: dict[str, pd.DataFrame]) -> pd.DataFrame:
    features, _ = features_and_target(toy_parts["valid"])
    return features


@pytest.fixture(scope="module")
def explainer(toy_model: Pipeline) -> ShapExplainer:
    return ShapExplainer(toy_model, FeatureNames({}))


def server_for(explainer: ShapExplainer, applicants: pd.DataFrame, cutoff: float | None) -> tuple[MCPServer, list[int]]:
    loads: list[int] = []

    def load() -> CreditTools:
        loads.append(1)
        return CreditTools(explainer, applicants, cutoff=cutoff)

    return build_server(load), loads


async def via_client(server: MCPServer, calls: list[tuple[str, dict[str, Any]]]) -> tuple[Any, list[Any]]:
    async with Client(server) as client:
        listed = await client.list_tools()
        results = [await client.call_tool(name, args) for name, args in calls]
    return listed, results


class TestDirect:
    def test_tools_return_the_tools_py_results(self, explainer: ShapExplainer, applicants: pd.DataFrame) -> None:
        server, loads = server_for(explainer, applicants, cutoff=0.1)
        assert loads == []  # nothing is loaded before the first call
        sk_id = int(applicants.index[0])
        reference = CreditTools(explainer, applicants, cutoff=0.1)
        scored = asyncio.run(server.call_tool("score_applicant", {"sk_id": sk_id}))
        explained = asyncio.run(server.call_tool("explain_decision", {"sk_id": sk_id}))
        assert scored.structured_content == reference.score_applicant(sk_id)
        assert explained.structured_content == reference.explain_decision(sk_id)
        assert loads == [1]  # loaded once for both calls

    def test_errors_are_tool_errors_with_the_message(self, explainer: ShapExplainer, applicants: pd.DataFrame) -> None:
        server, _ = server_for(explainer, applicants, cutoff=None)
        with pytest.raises(ToolError, match="cutoff is not set"):
            asyncio.run(server.call_tool("score_applicant", {"sk_id": int(applicants.index[0])}))
        with pytest.raises(ToolError, match="999999 is not among"):
            asyncio.run(server.call_tool("explain_decision", {"sk_id": 999_999}))


class TestThroughTheClient:
    def test_listing_descriptions_and_schema(self, explainer: ShapExplainer, applicants: pd.DataFrame) -> None:
        server, loads = server_for(explainer, applicants, cutoff=0.1)
        listed, _ = asyncio.run(via_client(server, []))
        tools = {tool.name: tool for tool in listed.tools}
        assert set(tools) == {"score_applicant", "explain_decision"}
        for name, tool in tools.items():
            assert tool.description == TOOL_DESCRIPTIONS[name]
            assert tool.input_schema["required"] == ["sk_id"]
            assert tool.input_schema["properties"]["sk_id"]["type"] == "integer"
        assert loads == []  # listing does not load the model

    def test_calls_errors_and_bad_arguments(self, explainer: ShapExplainer, applicants: pd.DataFrame) -> None:
        server, _ = server_for(explainer, applicants, cutoff=None)
        sk_id = int(applicants.index[2])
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
        reference = CreditTools(explainer, applicants, cutoff=None).explain_decision(sk_id)
        assert explained.is_error is False and explained.structured_content == reference
        assert scored.is_error is True and "cutoff is not set" in scored.content[0].text
        assert unknown.is_error is True and "999999 is not among" in unknown.content[0].text
        assert bad.is_error is True and "sk_id" in bad.content[0].text
