import asyncio
import logging

from zalo_grok.config.logging import setup_logging
from zalo_grok.config.settings import load_settings
from zalo_grok.core.chat import handle_message
from zalo_grok.core.dedupe import MessageDeduplicator
from zalo_grok.core.models import IncomingMessage
from zalo_grok.core.prompts import load_persona
from zalo_grok.core.store import ConversationStore
from zalo_grok.core.tools import ToolRegistry
from zalo_grok.errors import AuthError, TransportError
from zalo_grok.llm.client import LLMClient
from zalo_grok.tools.clock import ClockToolSource
from zalo_grok.tools.mcp import (
    connect_mcp_sources,
    load_mcp_configs,
)
from zalo_grok.tools.search import SearchClient, WebSearchToolSource
from zalo_grok.transport.zalo import ZaloClient


async def run() -> None:
    settings = load_settings()
    token = settings.bot_token.get_secret_value()
    client = ZaloClient(token, poll_timeout=10)
    dedupe = MessageDeduplicator(1000)
    setup_logging(settings.log_level)
    logger = logging.getLogger(__name__)
    store = ConversationStore(settings.db_path)
    queue: asyncio.Queue[IncomingMessage] = asyncio.Queue(maxsize=10)
    persona = load_persona(settings.persona_path)
    max_tool_steps = settings.max_tool_steps
    search_key = (
        settings.search_api_key.get_secret_value().strip()
        if settings.search_api_key is not None
        else ""
    )
    mcp_sources = await connect_mcp_sources(load_mcp_configs(settings.mcp_config_path))

    search = (SearchClient(search_key)) if search_key else None
    sources = (
        [WebSearchToolSource(search), ClockToolSource(), *mcp_sources]
        if search
        else [ClockToolSource(), *mcp_sources]
    )
    owners = {u.strip() for u in settings.owner_user_ids.split(",") if u.strip()}
    llm = LLMClient(
        settings.llm_base_url,
        settings.llm_api_key.get_secret_value(),
        settings.llm_model,
        settings.llm_timeout_s,
        settings.llm_max_token,
    )

    async def poller() -> None:
        backoff = 1
        while True:
            try:
                msg = await client.get_update()
                backoff = 1
                if msg is None:
                    continue
                try:
                    queue.put_nowait(msg)
                    logger.info(
                        "Queued msg=%s | Queue_size=%d", msg.message_id, queue.qsize()
                    )
                except asyncio.QueueFull:
                    logger.warning("Queue full, dropping msg=%s", msg.message_id)
            except AuthError:
                logger.error("AUTH ERROR PLEASE CHECK TOKEN!!!")
                break
            except TransportError as exc:
                logger.warning("TRANSPORT ERROR (%s), retrying in %ss", exc, backoff)
                await asyncio.sleep(backoff)
                backoff = min(backoff * 2, 30)

    async def worker() -> None:
        while True:
            msg = await queue.get()
            try:
                reply = await handle_message(
                    msg,
                    dedupe,
                    llm,
                    store,
                    persona,
                    tools=ToolRegistry(sources=sources, owner_user_ids=owners),
                    max_tool_steps=max_tool_steps,
                    show_stats=settings.show_stats,
                    compact_max_chars=settings.compact_max_chars,
                )
                if reply is not None:
                    await client.send_message(reply)
                    logger.info("RECIEVED: %s; SENT: %s", msg.text, reply.text)
            except TransportError as exc:
                logger.warning("Failed to send reply: %s", exc)
            except Exception:
                logger.exception("Unhandled worker error")
            finally:
                queue.task_done()

    worker_task = None
    try:
        try:
            await client.load_bot_name()
        except AuthError:
            logger.error("Auth Error - Check Bot Token")
            return
        except TransportError as exc:
            logger.warning("Failed to call getMe: %s", exc)
        worker_task = asyncio.create_task(worker())
        await poller()
    finally:
        if worker_task is not None:
            worker_task.cancel()
            await asyncio.gather(worker_task, return_exceptions=True)
        if search is not None:
            await search.close()
        await llm.close()
        await client.close()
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
