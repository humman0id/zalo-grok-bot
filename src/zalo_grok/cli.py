import asyncio
import logging
import uuid

from zalo_grok.config.logging import setup_logging
from zalo_grok.config.settings import load_settings
from zalo_grok.core.chat import handle_message
from zalo_grok.core.dedupe import MessageDeduplicator
from zalo_grok.core.models import IncomingMessage
from zalo_grok.core.store import ConversationStore
from zalo_grok.llm.client import LLMClient


async def run() -> None:
    settings = load_settings()
    setup_logging(settings.log_level)
    logger = logging.getLogger(__name__)
    dedupe = MessageDeduplicator(1000)
    store = ConversationStore(settings.db_path)
    llm = LLMClient(
        settings.llm_base_url,
        settings.llm_api_key.get_secret_value(),
        settings.llm_model,
        settings.llm_timeout_s,
        settings.llm_max_token,
    )

    try:
        while True:
            inp = input("You: ").strip()
            if inp in ("/quit", "/exit"):
                break
            if not inp:
                continue
            msg = IncomingMessage(
                message_id=str(uuid.uuid4()),
                chat_id="cli",
                user_id="cli",
                is_group=False,
                text=inp,
            )
            reply = await handle_message(msg, dedupe, llm, store)
            if reply is not None:
                print(f"\nBot: {reply.text}\n")
                logger.info("RECIEVED: %s; SENT: %s", msg.text, reply.text)
    except EOFError:
        logger.info("EXIT")
    finally:
        await llm.close()
        store.close()


def main() -> None:
    try:
        asyncio.run(run())
    except KeyboardInterrupt:
        logging.getLogger(__name__).info("Stopped Operations")
