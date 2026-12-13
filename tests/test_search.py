import asyncio
import json

import httpx
import pytest

from zalo_grok.core.models import SearchResult
from zalo_grok.errors import SearchError
from zalo_grok.tools.search import SearchClient, format_search_results


async def _make_client(handler) -> SearchClient:
    client = SearchClient("test-key", timeout_s=5.0)
    await client.close()
    client._client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    return client


def test_search_parses_and_truncates_content():
    seen_headers: dict[str, str] = {}
    seen_url = ""
    seen_body: dict = {}

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal seen_url, seen_body
        seen_url = str(request.url)
        seen_headers.update(dict(request.headers))
        seen_body = json.loads(request.content.decode("utf-8"))
        return httpx.Response(
            200,
            json={
                "success": True,
                "data": {
                    "web": [
                        {
                            "title": "Example",
                            "url": "https://example.com",
                            "description": "x" * 700,
                        },
                        {"title": None, "url": None, "description": None},
                    ]
                },
            },
        )

    async def run() -> list[SearchResult]:
        client = await _make_client(handler)
        try:
            return await client.search("test query", max_results=2)
        finally:
            await client.close()

    results = asyncio.run(run())
    assert seen_url == "https://api.firecrawl.dev/v2/search"
    assert seen_headers.get("authorization") == "Bearer test-key"
    assert seen_body == {"query": "test query", "limit": 2}
    assert len(results) == 2
    assert results[0].title == "Example"
    assert results[0].url == "https://example.com"
    assert len(results[0].content) == 500
    assert results[1] == SearchResult(title="", url="", content="")


def test_search_retries_once_on_500_then_succeeds(monkeypatch):
    calls = 0

    async def no_sleep(_: float) -> None:
        return None

    monkeypatch.setattr("zalo_grok.tools.search.asyncio.sleep", no_sleep)

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        if calls == 1:
            return httpx.Response(502, text="Bad Gateway")
        return httpx.Response(
            200,
            json={
                "success": True,
                "data": {
                    "web": [
                        {
                            "title": "OK",
                            "url": "https://ok.test",
                            "description": "recovered",
                        }
                    ]
                },
            },
        )

    async def run() -> list[SearchResult]:
        client = await _make_client(handler)
        try:
            return await client.search("retry test")
        finally:
            await client.close()

    results = asyncio.run(run())
    assert calls == 2
    assert results == [
        SearchResult(title="OK", url="https://ok.test", content="recovered")
    ]


@pytest.mark.parametrize("status_code", [401, 402, 429])
def test_search_does_not_retry_on_4xx(status_code):
    calls = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        return httpx.Response(status_code, text="Client error")

    async def run() -> None:
        client = await _make_client(handler)
        try:
            await client.search("bad key")
        finally:
            await client.close()

    with pytest.raises(SearchError):
        asyncio.run(run())
    assert calls == 1


def test_search_retries_once_on_network_error_then_raises(monkeypatch):
    calls = 0

    async def no_sleep(_: float) -> None:
        return None

    monkeypatch.setattr("zalo_grok.tools.search.asyncio.sleep", no_sleep)

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        raise httpx.ConnectError("connection dropped")

    async def run() -> None:
        client = await _make_client(handler)
        try:
            await client.search("offline")
        finally:
            await client.close()

    with pytest.raises(SearchError):
        asyncio.run(run())
    assert calls == 2


@pytest.mark.parametrize(
    "payload",
    [
        {"success": False, "error": "Insufficient credits"},
        {"success": True, "data": {"web": "not-a-list"}},
        {"success": True, "data": []},
    ],
)
def test_search_raises_on_invalid_or_failed_payload(payload):
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json=payload)

    async def run() -> None:
        client = await _make_client(handler)
        try:
            await client.search("bad shape")
        finally:
            await client.close()

    with pytest.raises(SearchError):
        asyncio.run(run())


def test_format_search_results_empty_and_non_empty():
    assert (
        format_search_results([]) == "<web_results>\nNo results found.\n</web_results>"
    )
    formatted = format_search_results(
        [SearchResult(title="News", url="https://news.test", content="hello")]
    )
    assert formatted.startswith("<web_results>\n")
    assert formatted.endswith("\n</web_results>")
    assert "1. News" in formatted
    assert "URL: https://news.test" in formatted
    assert "Snippet: hello" in formatted
