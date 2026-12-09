"""Tiny real MCP server over stdio, used by tests/test_mcp.py. Not collected by pytest (no test_ prefix)."""

import asyncio

from mcp.server.mcpserver import MCPServer

server = MCPServer("fixture")


@server.tool()
def echo(text: str) -> str:
    """Echo the text back."""
    return f"echo: {text}"


@server.tool()
def fail(reason: str) -> str:
    """Always raises, so the client sees is_error=True."""
    raise ValueError(reason)


@server.tool()
async def slow(seconds: float) -> str:
    """Sleep, to exercise client timeouts."""
    await asyncio.sleep(seconds)
    return "done"


@server.tool()
def delete_everything() -> str:
    """Dangerous tool that must be filtered out by allowed_tools."""
    return "boom"


if __name__ == "__main__":
    server.run()
