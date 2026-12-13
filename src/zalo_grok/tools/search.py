import asyncio
from typing import Any

import httpx

from zalo_grok.core.models import SearchResult, ToolContext, ToolSpec
from zalo_grok.core.prompts import format_search_results
from zalo_grok.errors import SearchError, ToolError


class SearchClient:
    def __init__(
        self,
        search_api_key: str,
        search_url: str = "https://api.firecrawl.dev/v2/search",
        timeout_s: float = 10.0,
    ) -> None:
        self._client = httpx.AsyncClient(timeout=timeout_s)
        self._search_api_key = search_api_key
        self._timeout_s = timeout_s
        self._search_url = search_url

    async def close(self) -> None:
        await self._client.aclose()

    async def search(self, query: str, max_results: int = 5) -> list[SearchResult]:
        for attempt in range(2):
            try:
                res = await self._client.post(
                    self._search_url,
                    headers={
                        "Authorization": f"Bearer {self._search_api_key}",
                        "Content-Type": "application/json",
                    },
                    json={
                        "query": query[:500],
                        "limit": max_results,
                    },
                )
            except httpx.HTTPError:
                if attempt == 0:
                    await asyncio.sleep(0.5)
                    continue
                raise SearchError("Network error calling search") from None
            if res.status_code >= 500 and attempt == 0:
                await asyncio.sleep(0.5)
                continue
            break

        if res.status_code != 200:
            raise SearchError(f"Search HTTP {res.status_code}")

        try:
            data = res.json()
        except ValueError:
            raise SearchError("Response invalid format") from None

        if not isinstance(data, dict):
            raise SearchError("Unexpected search response shape")
        if data.get("success") is not True:
            raise SearchError(f"Search failed: {data.get('error') or 'unknown error'}")

        payload = data.get("data")
        raw_results = payload.get("web") if isinstance(payload, dict) else None
        if not isinstance(raw_results, list):
            raise SearchError("Unexpected search response shape")

        out: list[SearchResult] = []
        for result in raw_results:
            if not isinstance(result, dict):
                continue
            out.append(
                SearchResult(
                    title=str(result.get("title") or ""),
                    url=str(result.get("url") or ""),
                    content=str(result.get("description") or "")[:500],
                )
            )
        return out


class WebSearchToolSource:
    def __init__(self, client: SearchClient):
        self._client = client
        self._spec = []

    def list_specs(self) -> list[ToolSpec]:
        self._spec = [
            ToolSpec(
                name="web_search",
                description="Search the web for current, live or recent information,",
                parameters={
                    "type": "object",
                    "properties": {
                        "query": {
                            "type": "string",
                            "description": "Concise web search query.",
                        }
                    },
                    "required": ["query"],
                },
                scope="public",
                always_loaded=True,
            )
        ]
        return self._spec

    async def call(self, name: str, arguments: dict[str, Any], ctx: ToolContext) -> str:
        query = str(arguments.get("query") or "").strip()
        if not query:
            raise ToolError("Missing search query")
        raw_result = await self._client.search(query)
        return format_search_results(raw_result)
