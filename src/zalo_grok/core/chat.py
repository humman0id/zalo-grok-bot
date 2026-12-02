import logging
from typing import Protocol

from zalo_grok.core.dedupe import MessageDeduplicator
from zalo_grok.core.models import IncomingMessage, LLMResponse, OutgoingMessage
from zalo_grok.errors import LLMError

logger = logging.getLogger(__name__)


class Generator(Protocol):
    def generate(self, prompt: str) -> LLMResponse: ...


def handle_message(
    msg: IncomingMessage, dedupe: MessageDeduplicator, llm: Generator
) -> OutgoingMessage | None:
    if dedupe.is_duplicate(msg.message_id):
        return None
    if msg.text is None:
        return OutgoingMessage(msg.chat_id, "Pictures are unsupported for now.")
    message = msg.text
    try:
        response = llm.generate(prompt=message)
    except LLMError as exc:
        logger.warning("LLMError: %s", exc)
        return OutgoingMessage(msg.chat_id, "Failed to generate a response.")
    text = response.text
    if len(text) > 2000:
        text = text[:1997] + "..."
    return OutgoingMessage(msg.chat_id, text)
