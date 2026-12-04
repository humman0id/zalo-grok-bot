import asyncio
from typing import Any

from zalo_grok.core.chat import handle_message
from zalo_grok.core.dedupe import MessageDeduplicator
from zalo_grok.core.models import (
    ChatMessage,
    IncomingMessage,
    LLMResponse,
    OutgoingMessage,
    SearchResult,
    ToolCall,
)
from zalo_grok.core.store import ConversationStore
from zalo_grok.errors import LLMError, SearchError


class FakeLLM:
    def __init__(self, reply: str = "Default") -> None:
        self._reply = reply
        self.calls: list[list[ChatMessage]] = []
        self.tools_seen: list[list[dict[str, Any]] | None] = []

    async def generate(
        self,
        messages: list[ChatMessage],
        tools: list[dict[str, Any]] | None = None,
    ) -> LLMResponse:
        self.calls.append(list(messages))
        self.tools_seen.append(tools)
        return LLMResponse(text=self._reply, elapsed_s=0.1, completion_tokens=5)


class ScriptedLLM:
    def __init__(self, responses: list[LLMResponse]) -> None:
        self._responses = list(responses)
        self.calls: list[list[ChatMessage]] = []
        self.tools_seen: list[list[dict[str, Any]] | None] = []

    async def generate(
        self,
        messages: list[ChatMessage],
        tools: list[dict[str, Any]] | None = None,
    ) -> LLMResponse:
        self.calls.append(list(messages))
        self.tools_seen.append(tools)
        return self._responses.pop(0)


class FailingLLM:
    async def generate(
        self,
        messages: list[ChatMessage],
        tools: list[dict[str, Any]] | None = None,
    ) -> LLMResponse:
        raise LLMError("backend down")


class FakeSearch:
    def __init__(self, results: list[SearchResult]) -> None:
        self._results = results
        self.queries: list[str] = []

    async def search(self, query: str, max_results: int = 5) -> list[SearchResult]:
        self.queries.append(query)
        return self._results


class FailingSearch:
    async def search(self, query: str, max_results: int = 5) -> list[SearchResult]:
        raise SearchError("tavily timeout")


def test_valid_chat_response_and_multi_turn_history():
    store = ConversationStore(":memory:")
    deduper = MessageDeduplicator()
    llm = FakeLLM("Nice to meet you, Binh!")
    try:
        msg1 = IncomingMessage("1", "chat_1", "user_1", False, "My name is Binh")
        assert asyncio.run(
            handle_message(msg1, deduper, llm, store)
        ) == OutgoingMessage("chat_1", "Nice to meet you, Binh!")

        msg2 = IncomingMessage("2", "chat_1", "user_1", False, "What is my name?")
        asyncio.run(handle_message(msg2, deduper, llm, store))

        assert llm.calls[0][0].role == "system"
        assert llm.calls[0][1:] == [ChatMessage(role="user", content="My name is Binh")]
        assert llm.calls[1][0].role == "system"
        assert llm.calls[1][1:] == [
            ChatMessage(role="user", content="My name is Binh"),
            ChatMessage(role="assistant", content="Nice to meet you, Binh!"),
            ChatMessage(role="user", content="What is my name?"),
        ]
        # System prompt must not be stored in SQLite history.
        assert all(m.role != "system" for m in store.get_recent_messages("chat_1"))
    finally:
        store.close()


def test_reset_clears_history_without_calling_llm():
    store = ConversationStore(":memory:")
    deduper = MessageDeduplicator()
    llm = FakeLLM("Hi")
    try:
        asyncio.run(
            handle_message(
                IncomingMessage("1", "chat_1", "user_1", False, "Remember this"),
                deduper,
                llm,
                store,
            )
        )
        reset_reply = asyncio.run(
            handle_message(
                IncomingMessage("2", "chat_1", "user_1", False, "/reset"),
                deduper,
                llm,
                store,
            )
        )
        assert reset_reply == OutgoingMessage("chat_1", "Conversation cleared.")
        assert len(llm.calls) == 1
        assert store.get_recent_messages("chat_1") == []
    finally:
        store.close()


def test_llm_error_returns_fallback_and_does_not_save_history():
    store = ConversationStore(":memory:")
    try:
        msg = IncomingMessage("1", "chat_1", "user_1", False, "Hello")
        assert asyncio.run(
            handle_message(msg, MessageDeduplicator(), FailingLLM(), store)
        ) == OutgoingMessage("chat_1", "Failed to generate a response.")
        assert store.get_recent_messages("chat_1") == []
    finally:
        store.close()


def test_long_reply_preserved_untruncated_for_core_and_store():
    store = ConversationStore(":memory:")
    try:
        msg = IncomingMessage("1", "chat_1", "user_1", False, "Write an essay")
        long_text = "a" * 2500
        reply = asyncio.run(
            handle_message(msg, MessageDeduplicator(), FakeLLM(long_text), store)
        )
        assert reply == OutgoingMessage("chat_1", long_text)
        assert store.get_recent_messages("chat_1")[-1] == ChatMessage(
            role="assistant", content=long_text
        )
    finally:
        store.close()


def test_duplicate_and_non_text_skip_llm():
    store = ConversationStore(":memory:")
    deduper = MessageDeduplicator()
    llm = FakeLLM("Hi")
    try:
        msg = IncomingMessage("1", "chat_1", "user_1", False, "Hello")
        assert asyncio.run(handle_message(msg, deduper, llm, store)) == OutgoingMessage(
            "chat_1", "Hi"
        )
        assert asyncio.run(handle_message(msg, deduper, llm, store)) is None

        sticker = IncomingMessage("2", "chat_1", "user_1", False, None)
        assert asyncio.run(
            handle_message(sticker, deduper, llm, store)
        ) == OutgoingMessage("chat_1", "Pictures are unsupported for now.")
        assert len(llm.calls) == 1
    finally:
        store.close()


def test_tool_call_runs_search_and_does_not_persist_tool_results():
    store = ConversationStore(":memory:")
    search = FakeSearch(
        [
            SearchResult(
                title="HCMC Weather",
                url="https://weather.test/hcmc",
                content="31C and sunny",
            )
        ]
    )
    llm = ScriptedLLM(
        [
            LLMResponse(
                text="",
                elapsed_s=0.1,
                completion_tokens=10,
                tool_calls=(
                    ToolCall(
                        id="call_1",
                        name="web_search",
                        arguments='{"query": "HCMC weather"}',
                    ),
                ),
            ),
            LLMResponse(
                text="It is 31C and sunny.\n\nSources:\nhttps://weather.test/hcmc",
                elapsed_s=0.2,
                completion_tokens=15,
            ),
        ]
    )
    try:
        msg = IncomingMessage("1", "chat_1", "user_1", False, "HCMC weather?")
        reply = asyncio.run(
            handle_message(msg, MessageDeduplicator(), llm, store, search=search)
        )
        assert reply == OutgoingMessage(
            "chat_1",
            "It is 31C and sunny.\n\nSources:\nhttps://weather.test/hcmc",
        )
        assert search.queries == ["HCMC weather"]
        assert len(llm.calls) == 2
        tool_msg = llm.calls[1][-1]
        assert tool_msg.role == "tool"
        assert tool_msg.tool_call_id == "call_1"
        assert "<web_results>" in tool_msg.content
        assert "31C and sunny" in tool_msg.content
        # Only user prompt and final grounded reply are saved to SQLite.
        saved = store.get_recent_messages("chat_1")
        assert saved == [
            ChatMessage(role="user", content="HCMC weather?"),
            ChatMessage(
                role="assistant",
                content="It is 31C and sunny.\n\nSources:\nhttps://weather.test/hcmc",
            ),
        ]
    finally:
        store.close()


def test_search_error_degrades_gracefully():
    store = ConversationStore(":memory:")
    llm = ScriptedLLM(
        [
            LLMResponse(
                text="",
                elapsed_s=0.1,
                tool_calls=(
                    ToolCall(
                        id="call_err",
                        name="web_search",
                        arguments='{"query": "breaking news"}',
                    ),
                ),
            ),
            LLMResponse(
                text="Live search is currently down, so I can't verify today's news.",
                elapsed_s=0.1,
            ),
        ]
    )
    try:
        msg = IncomingMessage("1", "chat_1", "user_1", False, "Any news?")
        reply = asyncio.run(
            handle_message(
                msg, MessageDeduplicator(), llm, store, search=FailingSearch()
            )
        )
        assert reply == OutgoingMessage(
            "chat_1",
            "Live search is currently down, so I can't verify today's news.",
        )
        assert "unavailable" in llm.calls[1][-1].content.lower()
    finally:
        store.close()


def test_max_tool_steps_breaks_loop_and_forces_final_answer():
    store = ConversationStore(":memory:")
    search = FakeSearch([])
    loop_call = LLMResponse(
        text="",
        elapsed_s=0.1,
        tool_calls=(
            ToolCall(id="call_loop", name="web_search", arguments='{"query": "loop"}'),
        ),
    )
    llm = ScriptedLLM(
        [
            loop_call,
            loop_call,
            LLMResponse(text="Forced final reply.", elapsed_s=0.1),
        ]
    )
    try:
        msg = IncomingMessage("1", "chat_1", "user_1", False, "Keep searching")
        reply = asyncio.run(
            handle_message(
                msg,
                MessageDeduplicator(),
                llm,
                store,
                search=search,
                max_tool_steps=2,
            )
        )
        assert reply == OutgoingMessage("chat_1", "Forced final reply.")
        assert len(search.queries) == 2
        assert llm.tools_seen[0] is not None
        assert llm.tools_seen[1] is not None
        assert llm.tools_seen[2] is None
    finally:
        store.close()


def test_no_search_provider_disables_tools():
    store = ConversationStore(":memory:")
    llm = FakeLLM("Static answer")
    try:
        msg = IncomingMessage("1", "chat_1", "user_1", False, "What is 2+2?")
        reply = asyncio.run(
            handle_message(msg, MessageDeduplicator(), llm, store, search=None)
        )
        assert reply == OutgoingMessage("chat_1", "Static answer")
        assert llm.tools_seen == [None]
        assert "web_search" not in llm.calls[0][0].content
    finally:
        store.close()
