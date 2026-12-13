"""MCP client tool source.

Flow: mcp_servers.json -> load_mcp_configs() -> list[MCPServerConfig]
      -> MCPToolSource(config) -> await connect() -> ToolRegistry([...]).

MCPToolSource satisfies core.tools.ToolSource structurally (Protocol), so core
never imports this module: dependencies keep pointing inward.
"""

import asyncio
import json
import logging
from collections.abc import Awaitable, Callable
from contextlib import AsyncExitStack
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

from mcp import ClientSession, types
from mcp.client.stdio import (
    StdioServerParameters,
    get_default_environment,
    stdio_client,
)
from mcp.client.streamable_http import create_mcp_http_client, streamable_http_client

from zalo_grok.core.models import ToolContext, ToolSpec
from zalo_grok.errors import ConfigError, ToolError

logger = logging.getLogger(__name__)

TRANSPORTS = ("stdio", "streamable_http")
SCOPES = ("public", "owner_only", "user_oauth")
RETRY_BACKOFF_S = 0.5
# Boot is separate from per-call timeout_s: npx/uvx servers may download packages on first start.
CONNECT_TIMEOUT_S = 30.0


@dataclass(frozen=True)
class MCPServerConfig:
    name: str
    transport: Literal["stdio", "streamable_http"]
    scope: Literal["public", "owner_only", "user_oauth"] = "owner_only"
    command: str = ""
    args: tuple[str, ...] = ()
    env: dict[str, str] | None = None
    url: str = ""
    allowed_tools: tuple[str, ...] = ()
    timeout_s: float = 15.0
    max_retries: int = 1


def _str_list(value: Any, field: str, server: str) -> tuple[str, ...]:
    if not isinstance(value, list) or not all(isinstance(v, str) for v in value):
        raise ConfigError(f"MCP server {server!r}: '{field}' must be a list of strings")
    return tuple(value)


def _parse_server(item: Any, seen: set[str]) -> MCPServerConfig:
    if not isinstance(item, dict):
        raise ConfigError(f"MCP server entry must be an object, got: {item!r}")

    name = str(item.get("name") or "").strip()
    if not name:
        raise ConfigError("MCP server is missing 'name'")
    if name in seen:
        raise ConfigError(f"Duplicate MCP server name: {name!r}")

    transport = item.get("transport")
    if transport not in TRANSPORTS:
        raise ConfigError(
            f"MCP server {name!r}: 'transport' must be one of {TRANSPORTS}"
        )

    scope = item.get("scope", "owner_only")
    if scope not in SCOPES:
        raise ConfigError(f"MCP server {name!r}: 'scope' must be one of {SCOPES}")

    command = str(item.get("command") or "").strip()
    url = str(item.get("url") or "").strip()
    if transport == "stdio" and not command:
        raise ConfigError(f"MCP server {name!r}: stdio transport requires 'command'")
    if transport == "streamable_http" and not url:
        raise ConfigError(
            f"MCP server {name!r}: streamable_http transport requires 'url'"
        )

    env = item.get("env")
    if env is not None and not (
        isinstance(env, dict)
        and all(isinstance(k, str) and isinstance(v, str) for k, v in env.items())
    ):
        raise ConfigError(
            f"MCP server {name!r}: 'env' must be an object of string -> string"
        )

    timeout_s = item.get("timeout_s", 15.0)
    # bool is a subclass of int, so reject it explicitly.
    if (
        isinstance(timeout_s, bool)
        or not isinstance(timeout_s, (int, float))
        or timeout_s <= 0
    ):
        raise ConfigError(f"MCP server {name!r}: 'timeout_s' must be a positive number")

    max_retries = item.get("max_retries", 1)
    if (
        isinstance(max_retries, bool)
        or not isinstance(max_retries, int)
        or max_retries < 0
    ):
        raise ConfigError(f"MCP server {name!r}: 'max_retries' must be an integer >= 0")

    return MCPServerConfig(
        name=name,
        transport=transport,
        scope=scope,
        command=command,
        args=_str_list(item.get("args", []), "args", name),
        env=env,
        url=url,
        allowed_tools=_str_list(item.get("allowed_tools", []), "allowed_tools", name),
        timeout_s=float(timeout_s),
        max_retries=max_retries,
    )


def load_mcp_configs(path: str) -> list[MCPServerConfig]:
    """Parse mcp_servers.json. Missing file -> []. Malformed file -> ConfigError (fail fast)."""
    if not path:
        return []
    try:
        raw = Path(path).read_text(encoding="utf-8")
    except FileNotFoundError:
        # Not an error (MCP is optional), but never silent: a wrong relative path looks identical to "no MCP".
        logger.warning(
            "MCP config not found at %s: no MCP tools loaded", Path(path).resolve()
        )
        return []
    try:
        data = json.loads(raw)
    except ValueError:
        raise ConfigError(f"Invalid JSON in {path}") from None

    servers = data.get("servers") if isinstance(data, dict) else None
    if not isinstance(servers, list):
        raise ConfigError(f"{path} must contain a 'servers' list")

    configs: list[MCPServerConfig] = []
    seen: set[str] = set()
    for item in servers:
        config = _parse_server(item, seen)
        seen.add(config.name)
        configs.append(config)
    return configs


def _render_result(result: types.CallToolResult) -> str:
    parts: list[str] = []
    for block in result.content:
        if isinstance(block, types.TextContent):
            parts.append(block.text)
        else:
            parts.append(f"[{block.type} content omitted]")
    if not parts and result.structured_content is not None:
        parts.append(json.dumps(result.structured_content, ensure_ascii=False))
    return "\n".join(parts)


class MCPToolSource:
    """One connected MCP server exposed as a ToolSource.

    Lifecycle: `await connect()` -> `list_specs()` (sync, cached) -> `await call()` ...
    -> `await close()`. connect() and close() must run in the same task (anyio
    cancel scopes), which is the case when main() owns both.
    """

    def __init__(
        self,
        config: MCPServerConfig,
        header_provider: Callable[[ToolContext], Awaitable[dict[str, str]]]
        | None = None,
    ):
        self._config = config
        self._header_provider = header_provider
        self._stack: AsyncExitStack | None = None
        self._session: ClientSession | None = None
        self._specs: list[ToolSpec] = []

    @property
    def name(self) -> str:
        return self._config.name

    def _transport(self):
        cfg = self._config
        if cfg.transport == "stdio":
            # A custom env REPLACES the child's environment, so merge with the safe defaults (PATH, HOME...).
            env = {**get_default_environment(), **cfg.env} if cfg.env else None
            return stdio_client(
                StdioServerParameters(command=cfg.command, args=list(cfg.args), env=env)
            )
        # Stage 2: pass http_client=httpx2.AsyncClient(headers={"Authorization": ...}) per user.
        return streamable_http_client(cfg.url)

    async def connect(self) -> None:
        if self._session is not None:
            return
        cfg = self._config
        stack = AsyncExitStack()
        try:
            async with asyncio.timeout(CONNECT_TIMEOUT_S):
                read, write = await stack.enter_async_context(self._transport())
                session = await stack.enter_async_context(ClientSession(read, write))
                await session.initialize()
                tools = await self._list_all_tools(session)
        except Exception as exc:
            await stack.aclose()
            raise ToolError(
                f"MCP server {cfg.name!r} failed to connect: {exc!r}"
            ) from exc

        self._stack, self._session = stack, session
        self._specs = self._build_specs(tools)
        logger.info(
            "MCP server %r connected | %d/%d tools exposed: %s",
            cfg.name,
            len(self._specs),
            len(tools),
            ", ".join(s.name for s in self._specs) or "-",
        )

    @staticmethod
    async def _list_all_tools(session: ClientSession) -> list[types.Tool]:
        tools: list[types.Tool] = []
        cursor: str | None = None
        while True:
            params = types.PaginatedRequestParams(cursor=cursor) if cursor else None
            page = await session.list_tools(params=params)
            tools.extend(page.tools)
            cursor = page.next_cursor
            if not cursor:
                return tools

    def _build_specs(self, tools: list[types.Tool]) -> list[ToolSpec]:
        cfg = self._config
        allowed = set(cfg.allowed_tools)
        if not allowed:
            logger.warning(
                "MCP server %r has empty allowed_tools: exposing ALL its tools",
                cfg.name,
            )
        else:
            missing = allowed - {t.name for t in tools}
            if missing:
                logger.warning(
                    "MCP server %r: allowed_tools not found on server: %s",
                    cfg.name,
                    sorted(missing),
                )
        return [
            ToolSpec(
                name=t.name,
                description=t.description or t.title or t.name,
                parameters=t.input_schema or {"type": "object", "properties": {}},
                scope=cfg.scope,
                always_loaded=False,
            )
            for t in sorted(
                tools, key=lambda t: t.name
            )  # deterministic order keeps the prompt prefix cacheable
            if not allowed or t.name in allowed
        ]

    def list_specs(self) -> list[ToolSpec]:
        return list(self._specs)

    async def _call_once(
        self, name: str, arguments: dict[str, Any], ctx: ToolContext
    ) -> Any:
        cfg = self._config
        if (
            cfg.transport == "streamable_http"
            and cfg.scope == "user_oauth"
            and self._header_provider is not None
        ):
            headers = await self._header_provider(ctx)
            async with AsyncExitStack() as call_stack:
                http_client = await call_stack.enter_async_context(
                    create_mcp_http_client(headers=headers)
                )
                read, write = await call_stack.enter_async_context(
                    streamable_http_client(cfg.url, http_client=http_client)
                )
                session = await call_stack.enter_async_context(
                    ClientSession(read, write)
                )
                await session.initialize()
                return await session.call_tool(name, arguments)
        assert self._session is not None
        return await self._session.call_tool(name, arguments)

    async def call(self, name: str, arguments: dict[str, Any], ctx: ToolContext) -> str:
        cfg = self._config
        if self._session is None:
            raise ToolError(f"MCP server {cfg.name!r} is not connected")
        if name not in {s.name for s in self._specs}:
            raise ToolError(f"Tool {name!r} is not exposed by MCP server {cfg.name!r}")

        for attempt in range(cfg.max_retries + 1):
            try:
                async with asyncio.timeout(cfg.timeout_s):
                    result = await self._call_once(name, arguments, ctx)
                break
            except TimeoutError:
                # Only timeouts are retried. allowed_tools should stay read-only, because a
                # timed-out call may still have run on the server.
                logger.warning(
                    "MCP %s.%s timed out after %.1fs (attempt %d/%d)",
                    cfg.name,
                    name,
                    cfg.timeout_s,
                    attempt + 1,
                    cfg.max_retries + 1,
                )
                if attempt == cfg.max_retries:
                    raise ToolError(f"MCP tool {name!r} timed out") from None
                await asyncio.sleep(RETRY_BACKOFF_S * (2**attempt))
            except ToolError:
                raise
            except Exception as exc:
                raise ToolError(f"MCP tool {name!r} failed: {exc!r}") from exc

        if not isinstance(result, types.CallToolResult):
            raise ToolError(
                f"MCP tool {name!r} returned unsupported result: {type(result).__name__}"
            )
        text = _render_result(result)
        if result.is_error:
            # Fail fast: the server ran the tool and reported an error; retrying won't help.
            raise ToolError(f"MCP tool {name!r} reported an error: {text[:300]}")
        return text

    async def close(self) -> None:
        stack, self._stack, self._session, self._specs = self._stack, None, None, []
        if stack is not None:
            try:
                await stack.aclose()
            except Exception:
                logger.warning(
                    "MCP server %r did not shut down cleanly",
                    self._config.name,
                    exc_info=True,
                )


async def connect_mcp_sources(
    configs: list[MCPServerConfig],
    header_provider: Callable[[ToolContext], Awaitable[dict[str, str]]] | None = None,
) -> list[MCPToolSource]:
    """Connect every configured server. A server that fails is logged and skipped, so the bot still boots."""
    sources: list[MCPToolSource] = []
    for config in configs:
        source = MCPToolSource(config, header_provider=header_provider)
        try:
            await source.connect()
        except ToolError as exc:
            logger.warning("Skipping MCP server: %s", exc)
            continue
        sources.append(source)
    return sources
