"""The MCP servers as another client sees them: started as a program, over stdio."""

import asyncio
import os
import sys

import pytest
from mcp import Client
from mcp.client.stdio import StdioServerParameters

from authpilot.config import Settings
from authpilot.services import build_server


def test_a_server_runs_over_stdio(tmp_path):
    async def ask():
        command = StdioServerParameters(
            command=sys.executable,
            args=["-m", "authpilot.cli", "mcp", "code-lookup"],
            env={**os.environ, "AUTHPILOT_DATA_DIR": str(tmp_path)},
        )
        async with Client(command) as client:
            tools = await client.list_tools()
            answer = await client.call_tool("find_code", {"procedure": "lumbar MRI"})
        return [tool.name for tool in tools.tools], answer.structured_content

    names, answer = asyncio.run(ask())
    assert names == ["describe_code", "find_code"]
    assert answer["info"]["code"] == "72148"


def test_an_unknown_server_name_lists_the_choices():
    with pytest.raises(ValueError, match="fhir, policy-search, code-lookup, request-drafter"):
        build_server("submit", Settings(_env_file=None))
