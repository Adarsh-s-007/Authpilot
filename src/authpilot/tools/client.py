"""The agent's side of the MCP servers. All text from charts and policies comes in through here."""

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, TypeVar

from mcp import Client
from mcp.server.mcpserver import MCPServer
from pydantic import BaseModel

from authpilot.guardrails.injection import screen
from authpilot.ops import tracing
from authpilot.schemas import Retrieval

T = TypeVar("T", bound=BaseModel)

# The draft is written by code, from text that was already screened, and no model reads it.
NOT_SCREENED = {"request-drafter"}


class ToolCallError(RuntimeError):
    pass


@dataclass
class Toolbox:
    """Servers by name. Each one is an object in this process, or the URL of a remote server."""

    servers: Mapping[str, MCPServer | str]

    async def call(self, server: str, tool: str, returns: type[T], **arguments: Any) -> T:
        plain = {name: _to_json(value) for name, value in arguments.items()}
        with tracing.span(f"{server}/{tool}", tracing.Kind.TOOL) as span:
            async with Client(self.servers[server]) as client:
                result = await client.call_tool(tool, plain)
            if result.is_error:
                message = " ".join(getattr(part, "text", "") for part in result.content)
                raise ToolCallError(f"{server}/{tool}: {message}")
            content = result.structured_content
            found = returns.model_validate(content if server in NOT_SCREENED else screen(content))
            if isinstance(found, Retrieval):
                tracing.describe_search(span, found)
            return found


def _to_json(value: Any) -> Any:
    if isinstance(value, BaseModel):
        return value.model_dump(mode="json")
    if isinstance(value, list | tuple):
        return [_to_json(item) for item in value]
    return value.isoformat() if hasattr(value, "isoformat") else value
