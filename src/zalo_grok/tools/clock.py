from datetime import datetime
from typing import Any
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from zalo_grok.core.models import ToolContext, ToolSpec
from zalo_grok.errors import ToolError


class ClockToolSource:
    def __init__(self):
        self._spec = []

    def list_specs(self) -> list[ToolSpec]:
        self._spec = [
            ToolSpec(
                name="get_time",
                description="get specific time, given a specific time zone, and if user did not specify, default to Asia/Ho_Chi_Minh",
                parameters={
                    "type": "object",
                    "properties": {
                        "zone": {
                            "type": "string",
                            "description": "Time zone, default to Asia/Ho_Chi_Minh unless specified",
                        }
                    },
                    "required": ["zone"],
                },
                scope="public",
                always_loaded=True,
            )
        ]
        return self._spec

    def get_current_time(self, zone: str):
        try:
            ZoneInfo(zone)
        except (ZoneInfoNotFoundError, ValueError):
            raise ToolError(f"Unknown time zone: {zone}") from None
        return datetime.now(ZoneInfo(zone)).strftime("%A, %Y-%m-%d %H:%M:%S %Z")

    async def call(self, name: str, arguments: dict[str, Any], ctx: ToolContext) -> str:
        zone = str(arguments.get("zone") or "").strip() or "Asia/Ho_Chi_Minh"
        raw_result = self.get_current_time(zone)
        return raw_result
