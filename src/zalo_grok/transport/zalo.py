from zalo_grok.core.models import IncomingMessage


def parse_update(payload: dict) -> IncomingMessage | None:
    if payload.get("error_code") == 408:
        return None
    if not payload.get("ok"):
        return None
    result = payload.get("result") or {}
    message = result.get("message") or {}
    chat = message.get("chat") or {}
    sender = message.get("from") or {}
    message_id = message.get("message_id")
    date = message.get("date")
    chat_id = chat.get("id")
    user_id = sender.get("id")
    is_bot = sender.get("is_bot")
    display_name = sender.get("display_name")
    is_group = chat.get("chat_type") != "PRIVATE"
    text = message.get("text")
    if not message_id or not chat_id or not user_id:
        return None
    if is_bot:
        return None
    msg = IncomingMessage(
        message_id,
        chat_id,
        user_id,
        is_group,
        text,
        timestamp_ms=date,
        display_name=display_name,
    )
    return msg
