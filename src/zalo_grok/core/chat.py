import logging
from typing import Protocol

from zalo_grok.core.dedupe import MessageDeduplicator
from zalo_grok.core.models import (
    ChatMessage,
    IncomingMessage,
    LLMResponse,
    OutgoingMessage,
)
from zalo_grok.core.store import ConversationStore
from zalo_grok.errors import LLMError

logger = logging.getLogger(__name__)


class Generator(Protocol):
    async def generate(self, messages: list[ChatMessage]) -> LLMResponse: ...


async def handle_message(
    msg: IncomingMessage,
    dedupe: MessageDeduplicator,
    llm: Generator,
    store: ConversationStore,
) -> OutgoingMessage | None:
    if dedupe.is_duplicate(msg.message_id):
        return None
    if msg.text is None:
        return OutgoingMessage(msg.chat_id, "Pictures are unsupported for now.")
    if msg.text.strip() == "/reset":
        store.clear_chat(msg.chat_id)
        return OutgoingMessage(msg.chat_id, "Conversation cleared.")
    history = store.get_recent_messages(msg.chat_id)
    messages = [*history, ChatMessage(role="user", content=msg.text)]
    try:
        response = await llm.generate(messages=messages)
    except LLMError as exc:
        logger.warning("LLMError: %s", exc)
        return OutgoingMessage(msg.chat_id, "Failed to generate a response.")
    text = response.text
    if len(text) > 2000:
        text = text[:1997] + "..."
    store.add_message(chat_id=msg.chat_id, role="user", content=msg.text)
    store.add_message(chat_id=msg.chat_id, role="assistant", content=text)
    return OutgoingMessage(msg.chat_id, text)
