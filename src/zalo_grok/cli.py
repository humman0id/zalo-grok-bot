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
from zalo_grok.core.tools import ToolRegistry
from zalo_grok.llm.client import LLMClient
from zalo_grok.tools.clock import ClockToolSource
from zalo_grok.tools.mcp import (
    connect_mcp_sources,
    load_mcp_configs,
)
from zalo_grok.tools.search import SearchClient, WebSearchToolSource


async def run() -> None:
    settings = load_settings()
    setup_logging(settings.log_level)
    logger = logging.getLogger(__name__)
    dedupe = MessageDeduplicator(1000)
    store = ConversationStore(settings.db_path)
    max_tool_steps = settings.max_tool_steps
    persona = load_persona(settings.persona_path)
    search_key = (
        settings.search_api_key.get_secret_value().strip()
        if settings.search_api_key is not None
        else ""
    )
    search = SearchClient(search_key) if search_key else None
    mcp_sources = await connect_mcp_sources(load_mcp_configs(settings.mcp_config_path))
    sources = (
        [WebSearchToolSource(search), ClockToolSource(), *mcp_sources]
        if search
        else [ClockToolSource(), *mcp_sources]
    )
    owners = {u.strip() for u in settings.owner_user_ids.split(",") if u.strip()}
    tool_registry = ToolRegistry(
        sources=sources,
        owner_user_ids=owners,
        max_output_chars=settings.max_tool_output_chars,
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
            inp = (await asyncio.to_thread(input, "You: ")).strip()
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
                msg,
                dedupe,
                llm,
                store,
                persona,
                tools=tool_registry,
                max_tool_steps=max_tool_steps,
                show_stats=settings.show_stats,
                compact_max_chars=settings.compact_max_chars,
                vision_enabled=settings.vision_enabled,
            )
            if reply is not None:
                print(f"Bot: {reply.text}")
    except EOFError:
        logger.info("EXIT")
    finally:
        if search is not None:
            await search.close()
        await llm.close()
        store.close()
        cancelled = False
        for s in reversed(mcp_sources):
            try:
                await s.close()
            except asyncio.CancelledError:
                cancelled = True
            except Exception:
                logger.exception("Error closing MCP source")
        if cancelled:
            raise asyncio.CancelledError


def main() -> None:
    try:
        asyncio.run(run())
    except KeyboardInterrupt:
        logging.getLogger(__name__).info("Stopped Operations")
