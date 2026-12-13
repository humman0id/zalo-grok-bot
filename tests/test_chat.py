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
    ToolContext,
    ToolSpec,
)
from zalo_grok.core.prompts import build_system_prompt
from zalo_grok.core.store import ConversationStore
from zalo_grok.core.tools import ToolRegistry
from zalo_grok.errors import LLMError, SearchError
from zalo_grok.tools.search import WebSearchToolSource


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


class FakeOnDemandSource:
    def __init__(self, result: str = "Invoice #42 from Binh") -> None:
        self._result = result
        self.calls: list[tuple[str, dict[str, Any], ToolContext]] = []

    def list_specs(self) -> list[ToolSpec]:
        return [
            ToolSpec(
                name="gmail_search",
                description="Search Gmail messages by query",
                parameters={
                    "type": "object",
                    "properties": {"query": {"type": "string"}},
                    "required": ["query"],
                },
                scope="owner_only",
                always_loaded=False,
            )
        ]

    async def call(self, name: str, arguments: dict[str, Any], ctx: ToolContext) -> str:
        self.calls.append((name, arguments, ctx))
        return self._result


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
    registry = ToolRegistry([WebSearchToolSource(search)])  # type: ignore[arg-type]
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
            handle_message(msg, MessageDeduplicator(), llm, store, tools=registry)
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
        # Compact provenance receipt is saved without raw <web_results> payloads.
        saved = store.get_recent_messages("chat_1")
        assert saved[0] == ChatMessage(role="user", content="HCMC weather?")
        assert saved[1].role == "assistant"
        assert "[Tools called: web_search(" in saved[1].content
        assert "<web_results>" not in saved[1].content
        assert saved[1].content.endswith(
            "It is 31C and sunny.\n\nSources:\nhttps://weather.test/hcmc"
        )
    finally:
        store.close()


def test_search_error_degrades_gracefully():
    store = ConversationStore(":memory:")
    registry = ToolRegistry([WebSearchToolSource(FailingSearch())])  # type: ignore[arg-type]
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
            handle_message(msg, MessageDeduplicator(), llm, store, tools=registry)
        )
        assert reply == OutgoingMessage(
            "chat_1",
            "Live search is currently down, so I can't verify today's news.",
        )
        assert "failed" in llm.calls[1][-1].content.lower()
    finally:
        store.close()


def test_max_tool_steps_breaks_loop_and_forces_final_answer():
    store = ConversationStore(":memory:")
    search = FakeSearch([])
    registry = ToolRegistry([WebSearchToolSource(search)])  # type: ignore[arg-type]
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
                tools=registry,
                max_tool_steps=2,
            )
        )
        assert reply == OutgoingMessage("chat_1", "Forced final reply.")
        assert len(search.queries) == 2
        assert llm.tools_seen[0] is not None
        assert llm.tools_seen[1] is not None
        assert llm.tools_seen[2] is None
        assert llm.calls[2][-1].role == "user"
        assert "tool step limit reached" in llm.calls[2][-1].content.lower()
    finally:
        store.close()


def test_no_tools_disables_tools():
    store = ConversationStore(":memory:")
    llm = FakeLLM("Static answer")
    try:
        msg = IncomingMessage("1", "chat_1", "user_1", False, "What is 2+2?")
        reply = asyncio.run(
            handle_message(msg, MessageDeduplicator(), llm, store, tools=None)
        )
        assert reply == OutgoingMessage("chat_1", "Static answer")
        assert llm.tools_seen == [None]
        assert "web_search" not in llm.calls[0][0].content
    finally:
        store.close()


def test_progressive_load_tools_unlocks_on_demand_tool_for_owner():
    store = ConversationStore(":memory:")
    gmail = FakeOnDemandSource("Invoice #42 from Binh")
    registry = ToolRegistry([gmail], owner_user_ids={"owner_1"})
    llm = ScriptedLLM(
        [
            LLMResponse(
                text="",
                elapsed_s=0.1,
                tool_calls=(
                    ToolCall(
                        id="c1",
                        name="load_tools",
                        arguments='{"names": ["gmail_search"]}',
                    ),
                ),
            ),
            LLMResponse(
                text="",
                elapsed_s=0.1,
                tool_calls=(
                    ToolCall(
                        id="c2",
                        name="gmail_search",
                        arguments='{"query": "invoice"}',
                    ),
                ),
            ),
            LLMResponse(text="Found Invoice #42 from Binh.", elapsed_s=0.1),
        ]
    )
    try:
        msg = IncomingMessage("1", "owner_1", "owner_1", False, "Find my invoice")
        reply = asyncio.run(
            handle_message(msg, MessageDeduplicator(), llm, store, tools=registry)
        )
        assert reply == OutgoingMessage("owner_1", "Found Invoice #42 from Binh.")
        # Pass 1 only exposes load_tools (not gmail_search schema yet).
        pass1_names = [t["function"]["name"] for t in (llm.tools_seen[0] or [])]
        assert pass1_names == ["load_tools"]
        assert "gmail_search" in llm.calls[0][0].content
        # Pass 2 unlocks gmail_search dynamically.
        pass2_names = [t["function"]["name"] for t in (llm.tools_seen[1] or [])]
        assert set(pass2_names) == {"load_tools", "gmail_search"}
        assert len(gmail.calls) == 1
        assert "<tool_result>" in llm.calls[2][-1].content
        # Compact provenance receipt is saved without raw <tool_result> dumps.
        saved = store.get_recent_messages("owner_1")
        assert saved[0] == ChatMessage(role="user", content="Find my invoice")
        assert saved[1].role == "assistant"
        assert "[Tools called: gmail_search(" in saved[1].content
        assert "<tool_result>" not in saved[1].content
        assert saved[1].content.endswith("Found Invoice #42 from Binh.")
    finally:
        store.close()


def test_owner_only_tools_hidden_from_stranger_and_group():
    store = ConversationStore(":memory:")
    gmail = FakeOnDemandSource()
    registry = ToolRegistry([gmail], owner_user_ids={"owner_1"})
    llm = FakeLLM("Hi")
    try:
        stranger = IncomingMessage("1", "other_2", "other_2", False, "Check emails")
        group = IncomingMessage("2", "zgr-1", "owner_1", True, "Check emails")
        asyncio.run(
            handle_message(stranger, MessageDeduplicator(), llm, store, tools=registry)
        )
        asyncio.run(
            handle_message(group, MessageDeduplicator(), llm, store, tools=registry)
        )
        assert llm.tools_seen == [None, None]
        assert "gmail_search" not in llm.calls[0][0].content
        assert "gmail_search" not in llm.calls[1][0].content
        assert gmail.calls == []
    finally:
        store.close()


def test_show_stats_footer_appended_to_reply_but_excluded_from_store():
    store = ConversationStore(":memory:")
    llm = ScriptedLLM(
        [
            LLMResponse(
                text="Clean reply.",
                elapsed_s=2.0,
                completion_tokens=100,
                prompt_tokens=400,
                cached_tokens=300,
            )
        ]
    )
    try:
        msg = IncomingMessage("1", "chat_1", "user_1", False, "Hi")
        reply = asyncio.run(
            handle_message(msg, MessageDeduplicator(), llm, store, show_stats=True)
        )
        assert reply is not None
        assert reply.text.startswith("Clean reply.\n\n[")
        assert "50.0 tok/s" in reply.text
        assert "in: 400 (300 cached, 75%)" in reply.text
        assert "out: 100" in reply.text
        # SQLite must store only clean text so the model never mimics stats footers.
        assert store.get_recent_messages("chat_1")[-1] == ChatMessage(
            role="assistant", content="Clean reply."
        )
    finally:
        store.close()


def test_build_system_prompt_is_static_and_deterministic():
    specs_a = [
        ToolSpec("z_tool", "last", {"type": "object"}),
        ToolSpec("a_tool", "first", {"type": "object"}),
    ]
    specs_b = list(reversed(specs_a))
    p1 = build_system_prompt(
        "Be concise.", search_enabled=True, on_demand_tools=specs_a
    )
    p2 = build_system_prompt(
        "Be concise.", search_enabled=True, on_demand_tools=specs_b
    )
    assert p1 == p2
    assert p1.index("a_tool") < p1.index("z_tool")


def test_auto_compaction_preserves_recent_tail_and_updates_summary():
    store = ConversationStore(":memory:")
    store.add_message("chat_1", "user", "old question " + "a" * 80)
    store.add_message("chat_1", "assistant", "old answer " + "b" * 80)
    store.add_message("chat_1", "user", "recent question " + "c" * 40)
    store.add_message("chat_1", "assistant", "recent answer " + "d" * 40)

    llm = ScriptedLLM(
        [
            LLMResponse(text="Earlier: user asked old question.", elapsed_s=0.1),
            LLMResponse(text="Final reply after compact.", elapsed_s=0.1),
        ]
    )
    try:
        msg = IncomingMessage("1", "chat_1", "user_1", False, "Follow-up")
        reply = asyncio.run(
            handle_message(
                msg,
                MessageDeduplicator(),
                llm,
                store,
                compact_max_chars=200,
            )
        )
        assert reply == OutgoingMessage("chat_1", "Final reply after compact.")
        assert len(llm.calls) == 2
        # Call #2 includes the persisted summary in system prompt and keeps the recent tail.
        sys_prompt = llm.calls[1][0].content
        assert "Earlier: user asked old question." in sys_prompt
        # Kept tail starts cleanly on a "user" turn and omits old messages.
        history_sent = llm.calls[1][1:-1]
        assert history_sent[0].role == "user"
        assert all("old question" not in m.content for m in history_sent)
        assert any("recent question" in m.content for m in history_sent)
    finally:
        store.close()


def test_manual_compact_command_and_empty_noop():
    store = ConversationStore(":memory:")
    deduper = MessageDeduplicator()
    llm = ScriptedLLM([LLMResponse(text="Compact summary.", elapsed_s=0.1)])
    try:
        # Empty chat: /compact does not call LLM.
        empty_reply = asyncio.run(
            handle_message(
                IncomingMessage("1", "chat_1", "user_1", False, "/compact"),
                deduper,
                llm,
                store,
            )
        )
        assert empty_reply is not None
        assert "nothing" in empty_reply.text.lower()
        assert len(llm.calls) == 0

        # Populate enough messages and run /compact.
        store.add_message("chat_1", "user", "turn 1 " + "x" * 50)
        store.add_message("chat_1", "assistant", "reply 1 " + "y" * 50)
        store.add_message("chat_1", "user", "turn 2 " + "z" * 50)
        store.add_message("chat_1", "assistant", "reply 2 " + "w" * 50)

        compacted = asyncio.run(
            handle_message(
                IncomingMessage("2", "chat_1", "user_1", False, "/compact"),
                deduper,
                llm,
                store,
            )
        )
        assert compacted == OutgoingMessage("chat_1", "Conversation compacted.")
        assert len(llm.calls) == 1
        summary, rows = store.get_window("chat_1")
        assert summary == "Compact summary."
        assert len(rows) < 4
    finally:
        store.close()


def test_compaction_llm_error_preserves_existing_history():
    store = ConversationStore(":memory:")
    store.add_message("chat_1", "user", "a" * 120)
    store.add_message("chat_1", "assistant", "b" * 120)
    store.add_message("chat_1", "user", "c" * 120)
    store.add_message("chat_1", "assistant", "d" * 120)

    class FailThenReplyLLM:
        def __init__(self) -> None:
            self.calls = 0

        async def generate(
            self,
            messages: list[ChatMessage],
            tools: list[dict[str, Any]] | None = None,
        ) -> LLMResponse:
            self.calls += 1
            if self.calls == 1:
                raise LLMError("compact failed")
            return LLMResponse(text="Still answered!", elapsed_s=0.1)

    try:
        llm = FailThenReplyLLM()
        msg = IncomingMessage("1", "chat_1", "user_1", False, "Hi")
        reply = asyncio.run(
            handle_message(
                msg,
                MessageDeduplicator(),
                llm,
                store,
                compact_max_chars=200,
            )
        )
        assert reply == OutgoingMessage("chat_1", "Still answered!")
        # Compaction failed gracefully, so summary stays empty and all rows are preserved.
        summary, rows = store.get_window("chat_1")
        assert summary == ""
        assert len(rows) == 6
    finally:
        store.close()
