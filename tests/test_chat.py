import asyncio

from zalo_grok.core.chat import handle_message
from zalo_grok.core.dedupe import MessageDeduplicator
from zalo_grok.core.models import (
    ChatMessage,
    IncomingMessage,
    LLMResponse,
    OutgoingMessage,
)
from zalo_grok.core.store import ConversationStore
from zalo_grok.errors import LLMError


class FakeLLM:
    def __init__(self, reply: str = "Default") -> None:
        self._reply = reply
        self.calls: list[list[ChatMessage]] = []

    async def generate(self, messages: list[ChatMessage]) -> LLMResponse:
        self.calls.append(messages)
        return LLMResponse(text=self._reply, elapsed_s=0.1, completion_tokens=5)


class FailingLLM:
    async def generate(self, messages: list[ChatMessage]) -> LLMResponse:
        raise LLMError("backend down")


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

        assert llm.calls[0] == [ChatMessage(role="user", content="My name is Binh")]
        assert llm.calls[1] == [
            ChatMessage(role="user", content="My name is Binh"),
            ChatMessage(role="assistant", content="Nice to meet you, Binh!"),
            ChatMessage(role="user", content="What is my name?"),
        ]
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


def test_long_reply_clamped_to_2000_chars():
    store = ConversationStore(":memory:")
    try:
        msg = IncomingMessage("1", "chat_1", "user_1", False, "Write an essay")
        reply = asyncio.run(
            handle_message(msg, MessageDeduplicator(), FakeLLM("a" * 2500), store)
        )
        assert reply is not None
        assert len(reply.text) == 2000
        assert reply.text.endswith("...")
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
