from zalo_grok.core.dedupe import MessageDeduplicator
from zalo_grok.core.models import IncomingMessage, OutgoingMessage


def handle_echo(
    msg: IncomingMessage, deduper: MessageDeduplicator
) -> OutgoingMessage | None:
    if deduper.is_duplicate(msg.message_id):
        return None
    if msg.text is None:
        return OutgoingMessage(msg.chat_id, "Pictures are unsupported for now.")
    message = msg.text
    return OutgoingMessage(msg.chat_id, f"Echoing: {message}")
