import asyncio
from typing import Any

import pytest

from zalo_grok.core.models import ToolContext, ToolSpec
from zalo_grok.core.tools import ToolRegistry
from zalo_grok.errors import SearchError, ToolError
from zalo_grok.tools.clock import ClockToolSource


class FakeToolSource:
    def __init__(
        self,
        specs: list[ToolSpec],
        result: str = "ok",
        error: Exception | None = None,
    ) -> None:
        self._specs = specs
        self._result = result
        self._error = error
        self.calls: list[tuple[str, dict[str, Any], ToolContext]] = []

    def list_specs(self) -> list[ToolSpec]:
        return list(self._specs)

    async def call(self, name: str, arguments: dict[str, Any], ctx: ToolContext) -> str:
        self.calls.append((name, arguments, ctx))
        if self._error is not None:
            raise self._error
        return self._result


def _spec(
    name: str,
    *,
    scope: str = "public",
    always_loaded: bool = False,
) -> ToolSpec:
    return ToolSpec(
        name=name,
        description=f"desc for {name}",
        parameters={"type": "object", "properties": {}, "required": []},
        scope=scope,  # type: ignore[arg-type]
        always_loaded=always_loaded,
    )


def test_duplicate_tool_name_raises_value_error():
    s1 = FakeToolSource([_spec("dup")])
    s2 = FakeToolSource([_spec("dup")])
    with pytest.raises(ValueError, match="Duplicate tool"):
        ToolRegistry([s1, s2])


def test_scope_filtering_for_owner_stranger_and_group():
    source = FakeToolSource(
        [
            _spec("web_search", scope="public", always_loaded=True),
            _spec("gmail_search", scope="owner_only", always_loaded=False),
            _spec("calendar_list", scope="user_oauth", always_loaded=False),
        ]
    )
    registry = ToolRegistry([source], owner_user_ids={"owner_1"})

    owner_dm = ToolContext(user_id="owner_1", chat_id="owner_1", is_group=False)
    stranger_dm = ToolContext(user_id="other_2", chat_id="other_2", is_group=False)
    owner_group = ToolContext(user_id="owner_1", chat_id="zgr-1", is_group=True)

    # Initial always_loaded tools
    assert [s.name for s in registry.initial_specs(owner_dm)] == ["web_search"]
    assert [s.name for s in registry.initial_specs(stranger_dm)] == ["web_search"]
    assert [s.name for s in registry.initial_specs(owner_group)] == ["web_search"]

    # On-demand tools respect scope
    assert [s.name for s in registry.on_demand_specs(owner_dm)] == [
        "gmail_search",
        "calendar_list",
    ]
    assert [s.name for s in registry.on_demand_specs(stranger_dm)] == ["calendar_list"]
    assert registry.on_demand_specs(owner_group) == []

    # get_spec enforces the same bouncer
    assert registry.get_spec("gmail_search", owner_dm) is not None
    assert registry.get_spec("gmail_search", stranger_dm) is None
    assert registry.get_spec("gmail_search", owner_group) is None
    assert registry.get_spec("missing", owner_dm) is None


def test_execute_runs_allowed_tool_and_blocks_disallowed():
    source = FakeToolSource(
        [_spec("gmail_search", scope="owner_only")],
        result="Found 2 invoices.",
    )
    registry = ToolRegistry([source], owner_user_ids={"owner_1"})

    owner_dm = ToolContext(user_id="owner_1", chat_id="owner_1", is_group=False)
    stranger_dm = ToolContext(user_id="other_2", chat_id="other_2", is_group=False)

    blocked = asyncio.run(
        registry.execute("gmail_search", {"query": "invoice"}, stranger_dm)
    )
    assert "not allowed" in blocked.lower() or "not available" in blocked.lower()
    assert source.calls == []

    allowed = asyncio.run(
        registry.execute("gmail_search", {"query": "invoice"}, owner_dm)
    )
    assert allowed == "<tool_result>\nFound 2 invoices.\n</tool_result>"
    assert len(source.calls) == 1


def test_execute_truncates_large_output_and_preserves_web_results():
    big_source = FakeToolSource([_spec("read_email")], result="x" * 100)
    web_source = FakeToolSource(
        [_spec("web_search")],
        result="<web_results>\n1. News\n</web_results>",
    )
    registry = ToolRegistry([big_source, web_source], max_output_chars=50)
    ctx = ToolContext(user_id="u1", chat_id="c1", is_group=False)

    big_out = asyncio.run(registry.execute("read_email", {}, ctx))
    assert big_out.startswith("<tool_result>\n")
    assert "truncated" in big_out
    assert "x" * 51 not in big_out

    web_out = asyncio.run(registry.execute("web_search", {}, ctx))
    assert web_out == "<web_results>\n1. News\n</web_results>"


def test_execute_catches_tool_error_and_search_error():
    mcp_fail = FakeToolSource([_spec("broken_mcp")], error=ToolError("timeout"))
    search_fail = FakeToolSource([_spec("web_search")], error=SearchError("502"))
    registry = ToolRegistry([mcp_fail, search_fail])
    ctx = ToolContext(user_id="u1", chat_id="c1", is_group=False)

    out1 = asyncio.run(registry.execute("broken_mcp", {}, ctx))
    out2 = asyncio.run(registry.execute("web_search", {}, ctx))
    assert "broken_mcp" in out1
    assert "web_search" in out2


def test_clock_tool_source_default_custom_and_invalid_zone():
    clock = ClockToolSource()
    ctx = ToolContext(user_id="u1", chat_id="c1", is_group=False)

    default_time = asyncio.run(clock.call("get_time", {}, ctx))
    assert "+07" in default_time

    us_time = asyncio.run(clock.call("get_time", {"zone": "America/New_York"}, ctx))
    assert "EST" in us_time or "EDT" in us_time

    with pytest.raises(ToolError, match="Unknown time zone"):
        asyncio.run(clock.call("get_time", {"zone": "Not/A_Real_Zone"}, ctx))
