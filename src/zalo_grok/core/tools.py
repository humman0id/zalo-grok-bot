import logging
from collections.abc import Callable
from typing import Any, Protocol

from zalo_grok.core.models import ToolContext, ToolSpec
from zalo_grok.errors import ToolError

logger = logging.getLogger(__name__)


class ToolSource(Protocol):
    def list_specs(self) -> list[ToolSpec]: ...
    async def call(
        self, name: str, arguments: dict[str, Any], ctx: ToolContext
    ) -> str: ...


class ToolRegistry:
    def __init__(
        self,
        sources: list[ToolSource],
        owner_user_ids: set[str] | None = None,
        max_output_chars: int = 40000,
        is_user_connected: Callable[[str], bool] | None = None,
    ):
        self._owner_user_ids = set(owner_user_ids or ())
        self._max_output_chars = max_output_chars
        self._is_user_connected = is_user_connected
        self._tools = {}
        for source in sources:
            for spec in source.list_specs():
                if spec.name in self._tools:
                    raise ValueError(f"Duplicate tool: {spec.name}")
                self._tools[spec.name] = (spec, source)

    def is_allowed(self, spec: ToolSpec, ctx: ToolContext) -> bool:
        if spec.scope == "public":
            return True
        if spec.scope == "owner_only":
            return not ctx.is_group and ctx.user_id in self._owner_user_ids
        if spec.scope == "user_oauth":
            if ctx.is_group:
                return False
            return (
                True
                if self._is_user_connected is None
                else self._is_user_connected(ctx.user_id)
            )
        return False

    def get_spec(self, name: str, ctx: ToolContext) -> ToolSpec | None:
        # gets a spec
        entry = self._tools.get(name)
        if entry is None:
            return None
        spec, _ = (
            entry  # saves the first element (type: ToolSpec) of tuple into spec, ignoring source
        )
        return spec if self.is_allowed(spec, ctx) else None

    def initial_specs(self, ctx: ToolContext) -> list[ToolSpec]:
        # loads always on specs that are allowed. Check permission via injecting ToolContext
        return [
            spec
            for spec, _ in self._tools.values()
            if spec.always_loaded and self.is_allowed(spec, ctx)
        ]

    def on_demand_specs(self, ctx: ToolContext) -> list[ToolSpec]:
        # load names of all tools
        return [
            spec
            for spec, _ in self._tools.values()
            if self.is_allowed(spec, ctx) and not spec.always_loaded
        ]

    async def execute(
        self, name: str, arguments: dict[str, Any], ctx: ToolContext
    ) -> str:
        entry = self._tools.get(name)
        if entry is None:
            return "Failed to fetch tool | Tool does not exist"
        spec, source = entry
        if not self.is_allowed(spec, ctx):
            return f"Tool is not allowed: {name}"
        try:
            result = await source.call(name=name, arguments=arguments, ctx=ctx)
        except ToolError as exc:
            logger.warning("Tool call raised an error: %s", exc)
            return f"Failed to fetch {name}'s result"
        if len(result) > self._max_output_chars:
            result = result[: self._max_output_chars] + "\n...[truncated]"
        return (
            f"<tool_result>\n{result}\n</tool_result>"
            if not result.startswith("<web_results>")
            else result
        )
