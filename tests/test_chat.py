from zalo_grok.core.chat import handle_message
from zalo_grok.core.dedupe import MessageDeduplicator
from zalo_grok.core.models import IncomingMessage, LLMResponse, OutgoingMessage
from zalo_grok.errors import LLMError


class FakeLLM:
    def __init__(self, reply: str = "Default") -> None:
        self._reply = reply
        self.calls: list[str] = []

    def generate(self, prompt: str) -> LLMResponse:
        self.calls.append(prompt)
        return LLMResponse(text=self._reply, elapsed_s=0.1, completion_tokens=5)


class FailingLLM:
    def generate(self, prompt: str) -> LLMResponse:
        raise LLMError("colab down")


def test_valid_chat_response():
    msg = IncomingMessage("1", "chat_1", "user_1", False, "Hello")
    llm = FakeLLM("Hi there!")
    assert handle_message(msg, MessageDeduplicator(), llm) == OutgoingMessage(
        "chat_1", "Hi there!"
    )
    assert llm.calls == ["Hello"]


def test_llm_error_returns_fallback():
    msg = IncomingMessage("1", "chat_1", "user_1", False, "Hello")
    assert handle_message(msg, MessageDeduplicator(), FailingLLM()) == OutgoingMessage(
        "chat_1", "Failed to generate a response."
    )


def test_long_reply_clamped_to_2000_chars():
    msg = IncomingMessage("1", "chat_1", "user_1", False, "Write an essay")
    reply = handle_message(msg, MessageDeduplicator(), FakeLLM("a" * 2500))
    assert reply is not None
    assert len(reply.text) == 2000
    assert reply.text.endswith("...")


def test_duplicate_and_non_text_skip_llm():
    deduper = MessageDeduplicator()
    llm = FakeLLM("Hi")
    msg = IncomingMessage("1", "chat_1", "user_1", False, "Hello")
    assert handle_message(msg, deduper, llm) == OutgoingMessage("chat_1", "Hi")
    assert handle_message(msg, deduper, llm) is None

    sticker = IncomingMessage("2", "chat_1", "user_1", False, None)
    assert handle_message(sticker, deduper, llm) == OutgoingMessage(
        "chat_1", "Pictures are unsupported for now."
    )
    assert llm.calls == ["Hello"]
