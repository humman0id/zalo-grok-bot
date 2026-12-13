import asyncio
import base64
import io

import httpx
import pytest
from PIL import Image

from zalo_grok.core.chat import handle_message
from zalo_grok.core.dedupe import MessageDeduplicator
from zalo_grok.core.models import ChatMessage, IncomingMessage, LLMResponse
from zalo_grok.core.store import ConversationStore
from zalo_grok.errors import TransportError
from zalo_grok.llm.client import _serialize_message
from zalo_grok.tools.media import HttpImageFetcher, encode_image_bytes


def _make_png(width: int, height: int) -> bytes:
    buf = io.BytesIO()
    Image.new("RGBA", (width, height), (20, 120, 220, 255)).save(buf, format="PNG")
    return buf.getvalue()


class FakeLLM:
    def __init__(self, reply: str = "Looks like a blue rectangle.") -> None:
        self.reply = reply
        self.seen_messages: list[list[ChatMessage]] = []

    async def generate(self, messages, tools=None) -> LLMResponse:
        self.seen_messages.append(list(messages))
        return LLMResponse(text=self.reply, elapsed_s=0.1, completion_tokens=10)


class FakeImageFetcher:
    def __init__(
        self, data_url: str = "data:image/jpeg;base64,AAAA", fail: bool = False
    ) -> None:
        self.data_url = data_url
        self.fail = fail
        self.calls: list[str] = []

    async def fetch_data_url(self, url: str) -> str:
        self.calls.append(url)
        if self.fail:
            raise TransportError("boom")
        return self.data_url


def test_encode_image_bytes_resizes_in_memory():
    raw = _make_png(2400, 1200)
    data_url = encode_image_bytes(raw, max_dim=1024)
    assert data_url.startswith("data:image/jpeg;base64,")
    decoded = base64.b64decode(data_url.split(",", 1)[1])
    with Image.open(io.BytesIO(decoded)) as out:
        assert out.format == "JPEG"
        assert max(out.size) == 1024
        assert out.size == (1024, 512)


def test_encode_image_bytes_rejects_corrupt_bytes():
    with pytest.raises(TransportError, match="Invalid or corrupted image"):
        encode_image_bytes(b"not an image")


def test_http_image_fetcher_enforces_size_and_content_type():
    png = _make_png(64, 64)

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/ok":
            return httpx.Response(
                200, content=png, headers={"content-type": "image/png"}
            )
        if request.url.path == "/big":
            return httpx.Response(
                200, content=b"x" * 2048, headers={"content-type": "image/jpeg"}
            )
        if request.url.path == "/html":
            return httpx.Response(
                200, content=b"<html>", headers={"content-type": "text/html"}
            )
        return httpx.Response(404)

    async def run_cases() -> None:
        fetcher = HttpImageFetcher(max_bytes=1024)
        fetcher._client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
        try:
            url = await fetcher.fetch_data_url("https://cdn.test/ok")
            assert url.startswith("data:image/jpeg;base64,")
            with pytest.raises(TransportError, match="limit"):
                await fetcher.fetch_data_url("https://cdn.test/big")
            with pytest.raises(TransportError, match="content-type"):
                await fetcher.fetch_data_url("https://cdn.test/html")
            with pytest.raises(TransportError, match="HTTP 404"):
                await fetcher.fetch_data_url("https://cdn.test/missing")
        finally:
            await fetcher.close()

    asyncio.run(run_cases())


def test_serialize_message_multimodal_format():
    msg = ChatMessage(
        role="user",
        content="What is this?",
        image_data_url="data:image/jpeg;base64,XYZ",
    )
    assert _serialize_message(msg) == {
        "role": "user",
        "content": [
            {"type": "text", "text": "What is this?"},
            {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64,XYZ"}},
        ],
    }


def test_vision_disabled_returns_clean_message(tmp_path):
    store = ConversationStore(str(tmp_path / "bot.db"))
    llm = FakeLLM()
    fetcher = FakeImageFetcher()
    msg = IncomingMessage(
        "m1", "c1", "u1", False, text=None, image_url="https://cdn.test/p.jpg"
    )
    reply = asyncio.run(
        handle_message(
            msg,
            MessageDeduplicator(10),
            llm,
            store,
            vision_enabled=False,
            image_fetcher=fetcher,
        )
    )
    store.close()
    assert reply is not None
    assert "not enabled" in reply.text.lower() or "aren't enabled" in reply.text.lower()
    assert fetcher.calls == []
    assert llm.seen_messages == []


def test_vision_enabled_sends_image_and_stores_compact_placeholder(tmp_path):
    store = ConversationStore(str(tmp_path / "bot.db"))
    llm = FakeLLM("That is a receipt.")
    fetcher = FakeImageFetcher("data:image/jpeg;base64,FAKEB64")
    msg = IncomingMessage(
        "m1",
        "c1",
        "u1",
        False,
        text="Summarize this",
        image_url="https://cdn.test/receipt.jpg",
    )
    reply = asyncio.run(
        handle_message(
            msg,
            MessageDeduplicator(10),
            llm,
            store,
            vision_enabled=True,
            image_fetcher=fetcher,
        )
    )
    _, rows = store.get_window("c1")
    store.close()

    assert reply is not None and reply.text == "That is a receipt."
    assert fetcher.calls == ["https://cdn.test/receipt.jpg"]
    user_sent = llm.seen_messages[0][-1]
    assert user_sent.content == "Summarize this"
    assert user_sent.image_data_url == "data:image/jpeg;base64,FAKEB64"
    # SQLite stores only the compact placeholder, never base64
    assert rows[0][1].content == "[Image attached] Summarize this"
    assert "FAKEB64" not in rows[0][1].content


def test_vision_fetch_error_degrades_gracefully(tmp_path):
    store = ConversationStore(str(tmp_path / "bot.db"))
    llm = FakeLLM()
    fetcher = FakeImageFetcher(fail=True)
    msg = IncomingMessage(
        "m1", "c1", "u1", False, text=None, image_url="https://cdn.test/bad.jpg"
    )
    reply = asyncio.run(
        handle_message(
            msg,
            MessageDeduplicator(10),
            llm,
            store,
            vision_enabled=True,
            image_fetcher=fetcher,
        )
    )
    store.close()
    assert reply is not None
    assert "Failed to download" in reply.text
    assert llm.seen_messages == []


def test_group_speaker_attribution_prefixes_user_and_history(tmp_path):
    store = ConversationStore(str(tmp_path / "bot.db"))
    llm = FakeLLM("Hey Bình!")
    msg = IncomingMessage(
        "m1",
        "g1",
        "u1",
        is_group=True,
        text="Who won?",
        display_name="Bình",
    )
    reply = asyncio.run(handle_message(msg, MessageDeduplicator(10), llm, store))
    _, rows = store.get_window("g1")
    store.close()
    assert reply is not None and reply.text == "Hey Bình!"
    assert llm.seen_messages[0][-1].content == "[Bình]: Who won?"
    assert rows[0][1].content == "[Bình]: Who won?"
