import logging
import re

import httpx

from zalo_grok.core.models import IncomingMessage, OutgoingMessage
from zalo_grok.errors import AuthError, TransportError

logger = logging.getLogger(__name__)


def split_text(text: str, limit: int = 2000) -> list[str]:
    chunks: list[str] = []
    while len(text) > limit:
        cut = max(
            text.rfind("\n\n", 0, limit + 1),
            text.rfind("\n", 0, limit + 1),
            text.rfind(" ", 0, limit + 1),
        )
        if cut <= 0:
            cut = limit
        chunks.append(text[:cut].rstrip())
        text = text[cut:].lstrip()
    if text:
        chunks.append(text)
    return chunks


def parse_update(payload: dict, bot_name: str = "") -> IncomingMessage | None:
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
    msg_type = message.get("message_type")
    if msg_type == "CHAT_STICKER":
        return None
    image_url: str | None = None
    if msg_type == "CHAT_PHOTO":
        image_url = (message.get("photo_url") or "").strip() or None
        text = (message.get("caption") or "").strip() or None
    else:
        text = message.get("text")
    if is_group and text and bot_name:
        mention = f"@{bot_name}"
        if mention in text:
            text = re.sub(r"[ \t]{2,}", " ", text.replace(mention, "")).strip()
            if not text and image_url is None:
                logger.info("Mentioned bot, yet no input.")
                return None
            if not text:
                text = None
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
        image_url=image_url,
        timestamp_ms=date,
        display_name=display_name,
    )
    return msg


class ZaloClient:
    def __init__(self, bot_token: str, poll_timeout: int = 60) -> None:
        self._base_url = f"https://bot-api.zaloplatforms.com/bot{bot_token}"
        self._poll_timeout = poll_timeout
        self._client = httpx.AsyncClient(timeout=poll_timeout + 10)
        self._bot_name = ""

    async def load_bot_name(self) -> str:
        try:
            res = await self._client.post(
                f"{self._base_url}/getMe",
            )
        except httpx.HTTPError:
            raise TransportError("Network error calling getUpdates") from None
        if res.status_code == 401 or res.status_code == 403:
            raise AuthError()
        elif res.status_code != 200:
            raise TransportError(f"HTTP {res.status_code}")
        try:
            data = res.json()
        except ValueError:
            raise TransportError("Invalid JSON | Calling getMe") from None
        if data.get("error_code") in (401, 403):
            raise AuthError("Invalid bot token!")
        if not data.get("ok"):
            raise TransportError(
                f"{data.get('error_code')} | {data.get('description')}"
            )
        logger.debug("Raw Zalo getMe: %s", data)
        self._bot_name = (data.get("result") or {}).get("display_name") or ""
        return self._bot_name

    async def close(self) -> None:
        await self._client.aclose()

    async def get_update(self) -> IncomingMessage | None:
        try:
            res = await self._client.post(
                f"{self._base_url}/getUpdates",
                json={"timeout": str(self._poll_timeout)},
            )
        except httpx.HTTPError:
            raise TransportError("Network error calling getUpdates") from None
        if res.status_code == 401 or res.status_code == 403:
            raise AuthError()
        elif res.status_code != 200:
            raise TransportError(f"HTTP {res.status_code}")
        try:
            data = res.json()
        except ValueError:
            raise TransportError("Invalid JSON | Caling getUpdate") from None
        if data.get("error_code") == 408:
            return None
        if data.get("error_code") in (401, 403):
            raise AuthError("Invalid bot token!")
        if not data.get("ok"):
            raise TransportError(
                f"{data.get('error_code')} | {data.get('description')}"
            )
        logger.debug("Raw Zalo update: %s", data)
        return parse_update(data, bot_name=self._bot_name)

    async def send_message(self, msg: OutgoingMessage) -> None:
        for chunk in split_text(msg.text):
            try:
                res = await self._client.post(
                    f"{self._base_url}/sendMessage",
                    json={"chat_id": msg.chat_id, "text": chunk},
                )
            except httpx.HTTPError:
                raise TransportError("Network error calling sendMessage") from None
            if res.status_code == 401 or res.status_code == 403:
                raise AuthError("Invalid bot token!")
            if res.status_code != 200:
                raise TransportError(f"HTTPS {res.status_code}")
            try:
                data = res.json()
            except ValueError:
                raise TransportError("Invalid JSON from Zalo") from None
            if data.get("error_code") in (401, 403):
                raise AuthError("Invalid bot token!")
            if not data.get("ok"):
                raise TransportError(
                    f"{data.get('error_code')} | {data.get('description')}"
                )
