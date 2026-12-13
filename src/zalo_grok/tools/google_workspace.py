"""Built-in read-only Google Workspace tool source (Drive, Calendar, Gmail).

Authenticates every call with the requesting user's per-user OAuth Bearer token
via GoogleOAuthClient.auth_headers(ctx). Exposed with scope="user_oauth" and
always_loaded=False so tools stay hidden until the user runs /connect google in DM.
"""

from datetime import UTC, datetime, timedelta
from typing import Any

import httpx

from zalo_grok.core.models import ToolContext, ToolSpec
from zalo_grok.errors import ToolError
from zalo_grok.tools.google_oauth import GoogleOAuthClient

DRIVE_FILES_URL = "https://www.googleapis.com/drive/v3/files"
CALENDAR_EVENTS_URL = "https://www.googleapis.com/calendar/v3/calendars/primary/events"
GMAIL_MESSAGES_URL = "https://gmail.googleapis.com/gmail/v1/users/me/messages"


def _clamp_int(value: Any, default: int, lo: int, hi: int) -> int:
    try:
        n = int(value)
    except (TypeError, ValueError):
        return default
    return max(lo, min(hi, n))


class GoogleWorkspaceToolSource:
    def __init__(self, oauth: GoogleOAuthClient, timeout_s: float = 15.0) -> None:
        self._oauth = oauth
        self._client = httpx.AsyncClient(timeout=timeout_s)
        self._specs = [
            ToolSpec(
                name="drive_search",
                description="Search the user's Google Drive files by keyword or name (read-only).",
                parameters={
                    "type": "object",
                    "properties": {
                        "query": {
                            "type": "string",
                            "description": "Search keyword to match file names or full text",
                        },
                        "max_results": {
                            "type": "integer",
                            "description": "Maximum files to return (1-10, default 5)",
                        },
                    },
                    "required": ["query"],
                },
                scope="user_oauth",
                always_loaded=False,
            ),
            ToolSpec(
                name="calendar_list_events",
                description="List upcoming events from the user's primary Google Calendar (read-only).",
                parameters={
                    "type": "object",
                    "properties": {
                        "days_ahead": {
                            "type": "integer",
                            "description": "Number of days ahead to fetch (1-30, default 7)",
                        },
                        "max_results": {
                            "type": "integer",
                            "description": "Maximum events to return (1-20, default 10)",
                        },
                    },
                    "required": [],
                },
                scope="user_oauth",
                always_loaded=False,
            ),
            ToolSpec(
                name="gmail_search",
                description="Search the user's Gmail messages using a Gmail search query (e.g. 'from:prof', 'is:unread', 'invoice') and return subjects, senders, dates, and snippets (read-only).",
                parameters={
                    "type": "object",
                    "properties": {
                        "query": {
                            "type": "string",
                            "description": "Gmail search query (leave empty for most recent emails)",
                        },
                        "max_results": {
                            "type": "integer",
                            "description": "Maximum messages to return (1-10, default 5)",
                        },
                    },
                    "required": ["query"],
                },
                scope="user_oauth",
                always_loaded=False,
            ),
        ]

    async def close(self) -> None:
        await self._client.aclose()

    def list_specs(self) -> list[ToolSpec]:
        return list(self._specs)

    async def _get_json(
        self, url: str, headers: dict[str, str], params: dict[str, Any]
    ) -> dict[str, Any]:
        try:
            res = await self._client.get(url, headers=headers, params=params)
        except httpx.HTTPError as exc:
            raise ToolError(f"Google API network error: {exc}") from None
        if res.status_code in (401, 403):
            raise ToolError(
                f"Google API denied access (HTTP {res.status_code}). "
                "Enable the API and run /connect google again if scopes changed."
            )
        if res.status_code != 200:
            raise ToolError(f"Google API error (HTTP {res.status_code})")
        try:
            data = res.json()
        except ValueError:
            raise ToolError("Google API returned invalid JSON") from None
        if not isinstance(data, dict):
            raise ToolError("Google API returned unexpected payload")
        return data

    async def _drive_search(
        self, arguments: dict[str, Any], headers: dict[str, str]
    ) -> str:
        raw_query = str(arguments.get("query") or "").strip()
        if not raw_query:
            raise ToolError("drive_search requires a non-empty 'query'")
        limit = _clamp_int(arguments.get("max_results"), default=5, lo=1, hi=10)
        escaped = raw_query.replace("\\", "\\\\").replace("'", "\\'")
        q = f"trashed = false and (name contains '{escaped}' or fullText contains '{escaped}')"
        data = await self._get_json(
            DRIVE_FILES_URL,
            headers=headers,
            params={
                "q": q,
                "pageSize": limit,
                "fields": "files(id,name,mimeType,modifiedTime,webViewLink)",
                "orderBy": "modifiedTime desc",
            },
        )
        files = data.get("files") or []
        if not files:
            return f"No Google Drive files matched '{raw_query}'."
        lines: list[str] = []
        for idx, f in enumerate(files, 1):
            name = f.get("name", "(untitled)")
            mime = f.get("mimeType", "")
            mod = f.get("modifiedTime", "")
            link = f.get("webViewLink", "")
            lines.append(f"{idx}. {name} ({mime}) | modified: {mod}\n   {link}".strip())
        return "\n".join(lines)

    async def _calendar_list_events(
        self, arguments: dict[str, Any], headers: dict[str, str]
    ) -> str:
        days = _clamp_int(arguments.get("days_ahead"), default=7, lo=1, hi=30)
        limit = _clamp_int(arguments.get("max_results"), default=10, lo=1, hi=20)
        now = datetime.now(UTC)
        data = await self._get_json(
            CALENDAR_EVENTS_URL,
            headers=headers,
            params={
                "timeMin": now.isoformat(),
                "timeMax": (now + timedelta(days=days)).isoformat(),
                "maxResults": limit,
                "singleEvents": "true",
                "orderBy": "startTime",
            },
        )
        items = data.get("items") or []
        if not items:
            return f"No upcoming calendar events in the next {days} days."
        lines: list[str] = []
        for idx, ev in enumerate(items, 1):
            summary = ev.get("summary") or "(no title)"
            start_obj = ev.get("start") or {}
            end_obj = ev.get("end") or {}
            start = start_obj.get("dateTime") or start_obj.get("date") or "?"
            end = end_obj.get("dateTime") or end_obj.get("date") or ""
            loc = ev.get("location")
            line = f"{idx}. {summary} | {start}" + (f" -> {end}" if end else "")
            if loc:
                line += f" | @ {loc}"
            lines.append(line)
        return "\n".join(lines)

    async def _gmail_search(
        self, arguments: dict[str, Any], headers: dict[str, str]
    ) -> str:
        query = str(arguments.get("query") or "").strip()
        limit = _clamp_int(arguments.get("max_results"), default=5, lo=1, hi=10)
        params: dict[str, Any] = {"maxResults": limit}
        if query:
            params["q"] = query
        listing = await self._get_json(
            GMAIL_MESSAGES_URL, headers=headers, params=params
        )
        messages = listing.get("messages") or []
        if not messages:
            return (
                f"No Gmail messages matched '{query}'."
                if query
                else "No recent Gmail messages found."
            )
        lines: list[str] = []
        for idx, item in enumerate(messages[:limit], 1):
            msg_id = item.get("id")
            if not msg_id:
                continue
            detail = await self._get_json(
                f"{GMAIL_MESSAGES_URL}/{msg_id}",
                headers=headers,
                params={
                    "format": "metadata",
                    "metadataHeaders": ["From", "Subject", "Date"],
                },
            )
            payload_headers = (detail.get("payload") or {}).get("headers") or []
            hdr_map = {
                str(h.get("name", "")).lower(): str(h.get("value", ""))
                for h in payload_headers
                if isinstance(h, dict)
            }
            subject = hdr_map.get("subject") or "(no subject)"
            sender = hdr_map.get("from") or "(unknown sender)"
            date = hdr_map.get("date") or ""
            snippet = str(detail.get("snippet") or "").strip()[:240]
            lines.append(
                f"{idx}. {subject}\n   From: {sender} | Date: {date}\n   Snippet: {snippet}"
            )
        return "\n".join(lines)

    async def call(self, name: str, arguments: dict[str, Any], ctx: ToolContext) -> str:
        headers = await self._oauth.auth_headers(ctx)
        if name == "drive_search":
            return await self._drive_search(arguments, headers)
        if name == "calendar_list_events":
            return await self._calendar_list_events(arguments, headers)
        if name == "gmail_search":
            return await self._gmail_search(arguments, headers)
        raise ToolError(f"Unknown Google Workspace tool: {name}")
