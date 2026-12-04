import asyncio
import logging
import uuid

from zalo_grok.config.logging import setup_logging
from zalo_grok.config.settings import load_settings
from zalo_grok.core.chat import handle_message
from zalo_grok.core.dedupe import MessageDeduplicator
from zalo_grok.core.models import IncomingMessage
from zalo_grok.core.prompts import load_persona
from zalo_grok.core.store import ConversationStore
from zalo_grok.llm.client import LLMClient
from zalo_grok.tools.search import SearchClient


async def run() -> None:
    settings = load_settings()
    setup_logging(settings.log_level)
    logger = logging.getLogger(__name__)
    dedupe = MessageDeduplicator(1000)
    store = ConversationStore(settings.db_path)
    persona = load_persona(settings.persona_path)
    search = (
        SearchClient(settings.search_api_key.get_secret_value())
        if settings.search_api_key is not None
        else None
    )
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
            reply = await handle_message(
                msg, dedupe, llm, store, persona, search=search
            )
            if reply is not None:
                print(f"\nBot: {reply.text}\n")
                logger.info("RECIEVED: %s; SENT: %s", msg.text, reply.text)
    except EOFError:
        logger.info("EXIT")
    finally:
        if search is not None:
            await search.close()
        await llm.close()
        store.close()


def main() -> None:
    try:
        asyncio.run(run())
    except KeyboardInterrupt:
        logging.getLogger(__name__).info("Stopped Operations")
