import asyncio
import json
import sys
from pathlib import Path

import pytest

from zalo_grok.core.models import ToolContext
from zalo_grok.core.tools import ToolRegistry
from zalo_grok.errors import ConfigError, ToolError
from zalo_grok.tools.mcp import (
    MCPServerConfig,
    MCPToolSource,
    connect_mcp_sources,
    load_mcp_configs,
)

FIXTURE_SERVER = str(Path(__file__).parent / "mcp_fixture_server.py")
OWNER_DM = ToolContext(user_id="owner", chat_id="c1", is_group=False)


def write_config(tmp_path: Path, servers) -> str:
    path = tmp_path / "mcp_servers.json"
    path.write_text(json.dumps({"servers": servers}), encoding="utf-8")
    return str(path)


def fixture_config(**overrides) -> MCPServerConfig:
    fields = {
        "name": "fixture",
        "transport": "stdio",
        "command": sys.executable,
        "args": (FIXTURE_SERVER,),
        "allowed_tools": ("echo", "fail", "slow"),
        "timeout_s": 5.0,
        "max_retries": 1,
    }
    fields.update(overrides)
    return MCPServerConfig(**fields)


# ---------- load_mcp_configs ----------


def test_missing_or_empty_path_returns_no_servers(tmp_path):
    assert load_mcp_configs("") == []
    assert load_mcp_configs(str(tmp_path / "nope.json")) == []


def test_invalid_json_raises(tmp_path):
    path = tmp_path / "mcp_servers.json"
    path.write_text("{not json", encoding="utf-8")
    with pytest.raises(ConfigError, match="Invalid JSON"):
        load_mcp_configs(str(path))


def test_servers_must_be_a_list(tmp_path):
    path = tmp_path / "mcp_servers.json"
    path.write_text(json.dumps({"servers": {}}), encoding="utf-8")
    with pytest.raises(ConfigError, match="'servers' list"):
        load_mcp_configs(str(path))


def test_minimal_entries_get_defaults_and_tuples(tmp_path):
    path = write_config(
        tmp_path,
        [
            {
                "name": "local",
                "transport": "stdio",
                "command": "uv",
                "args": ["run", "s.py"],
            },
            {
                "name": "remote",
                "transport": "streamable_http",
                "url": "https://x.test/mcp",
            },
        ],
    )
    local, remote = load_mcp_configs(path)
    assert local.args == ("run", "s.py")
    assert local.scope == "owner_only"
    assert local.timeout_s == 15.0 and local.max_retries == 1
    assert remote.args == () and remote.allowed_tools == () and remote.env is None


@pytest.mark.parametrize(
    ("entry", "message"),
    [
        ({"transport": "stdio", "command": "x"}, "missing 'name'"),
        ({"name": "a", "transport": "sse", "command": "x"}, "'transport'"),
        (
            {"name": "a", "transport": "stdio", "command": "x", "scope": "admin"},
            "'scope'",
        ),
        ({"name": "a", "transport": "stdio"}, "requires 'command'"),
        ({"name": "a", "transport": "streamable_http"}, "requires 'url'"),
        (
            {"name": "a", "transport": "stdio", "command": "x", "args": "run s.py"},
            "'args'",
        ),
        (
            {"name": "a", "transport": "stdio", "command": "x", "allowed_tools": [1]},
            "'allowed_tools'",
        ),
        ({"name": "a", "transport": "stdio", "command": "x", "env": {"K": 1}}, "'env'"),
        (
            {"name": "a", "transport": "stdio", "command": "x", "timeout_s": 0},
            "'timeout_s'",
        ),
        (
            {"name": "a", "transport": "stdio", "command": "x", "max_retries": True},
            "'max_retries'",
        ),
        ("not-an-object", "must be an object"),
    ],
)
def test_invalid_entries_raise(tmp_path, entry, message):
    with pytest.raises(ConfigError, match=message):
        load_mcp_configs(write_config(tmp_path, [entry]))


def test_duplicate_names_raise(tmp_path):
    entry = {"name": "dup", "transport": "stdio", "command": "x"}
    with pytest.raises(ConfigError, match="Duplicate"):
        load_mcp_configs(write_config(tmp_path, [entry, entry]))


def test_example_file_is_valid():
    example = Path(__file__).parent.parent / "mcp_servers.example.json"
    assert load_mcp_configs(str(example))


# ---------- MCPToolSource against a real stdio server ----------


def test_connect_filters_allowed_tools_and_calls_tool():
    async def scenario():
        source = MCPToolSource(fixture_config())
        await source.connect()
        try:
            specs = source.list_specs()
            names = [s.name for s in specs]
            out = await source.call("echo", {"text": "hi"}, OWNER_DM)
            return names, specs, out
        finally:
            await source.close()

    names, specs, out = asyncio.run(scenario())
    assert names == ["echo", "fail", "slow"]  # delete_everything filtered, sorted order
    assert all(s.scope == "owner_only" and not s.always_loaded for s in specs)
    echo = next(s for s in specs if s.name == "echo")
    assert echo.parameters["properties"]["text"]["type"] == "string"
    assert out == "echo: hi"


def test_server_error_fails_fast_and_session_survives():
    async def scenario():
        source = MCPToolSource(fixture_config())
        await source.connect()
        try:
            with pytest.raises(ToolError, match="reported an error"):
                await source.call("fail", {"reason": "nope"}, OWNER_DM)
            return await source.call("echo", {"text": "still alive"}, OWNER_DM)
        finally:
            await source.close()

    assert asyncio.run(scenario()) == "echo: still alive"


def test_timeout_retries_then_raises():
    async def scenario():
        source = MCPToolSource(fixture_config(timeout_s=0.3, max_retries=1))
        await source.connect()
        try:
            loop = asyncio.get_running_loop()
            start = loop.time()
            with pytest.raises(ToolError, match="timed out"):
                await source.call("slow", {"seconds": 10}, OWNER_DM)
            elapsed = loop.time() - start
            after = await source.call("echo", {"text": "ok"}, OWNER_DM)
            return elapsed, after
        finally:
            await source.close()

    elapsed, after = asyncio.run(scenario())
    # 2 attempts x 0.3s + 0.5s backoff, with headroom
    assert 1.0 <= elapsed < 4.0
    assert after == "echo: ok"


def test_unexposed_tool_is_rejected_client_side():
    async def scenario():
        source = MCPToolSource(fixture_config())
        await source.connect()
        try:
            await source.call("delete_everything", {}, OWNER_DM)
        finally:
            await source.close()

    with pytest.raises(ToolError, match="not exposed"):
        asyncio.run(scenario())


def test_bad_server_is_skipped_and_good_one_works_through_registry():
    async def scenario():
        broken = fixture_config(
            name="broken", command="definitely-not-a-real-binary-xyz", args=()
        )
        sources = await connect_mcp_sources([broken, fixture_config()])
        try:
            registry = ToolRegistry(sources, owner_user_ids={"owner"})
            group_ctx = ToolContext(user_id="owner", chat_id="g1", is_group=True)
            return (
                [s.name for s in sources],
                await registry.execute("echo", {"text": "via registry"}, OWNER_DM),
                await registry.execute("echo", {"text": "x"}, group_ctx),
            )
        finally:
            for source in sources:
                await source.close()

    names, owner_out, group_out = asyncio.run(scenario())
    assert names == ["fixture"]
    assert owner_out == "<tool_result>\necho: via registry\n</tool_result>"
    assert group_out.startswith("Tool is not allowed")  # owner_only blocked in groups


def test_close_is_idempotent_and_call_after_close_raises():
    async def scenario():
        source = MCPToolSource(fixture_config())
        await source.connect()
        await source.close()
        await source.close()
        assert source.list_specs() == []
        await source.call("echo", {"text": "x"}, OWNER_DM)

    with pytest.raises(ToolError, match="not connected"):
        asyncio.run(scenario())
