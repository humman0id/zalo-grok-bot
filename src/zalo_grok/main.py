import asyncio
import logging

import uvicorn

from zalo_grok.config.logging import setup_logging
from zalo_grok.config.settings import load_settings
from zalo_grok.core.chat import handle_message
from zalo_grok.core.dedupe import MessageDeduplicator
from zalo_grok.core.models import IncomingMessage
from zalo_grok.core.oauth import OAuthStore
from zalo_grok.core.prompts import load_persona
from zalo_grok.core.store import ConversationStore
from zalo_grok.core.tools import ToolRegistry
from zalo_grok.errors import AuthError, TransportError
from zalo_grok.llm.client import LLMClient
from zalo_grok.tools.clock import ClockToolSource
from zalo_grok.tools.google_oauth import GoogleOAuthClient
from zalo_grok.tools.google_workspace import GoogleWorkspaceToolSource
from zalo_grok.tools.mcp import (
    connect_mcp_sources,
    load_mcp_configs,
)
from zalo_grok.tools.media import HttpImageFetcher
from zalo_grok.tools.search import SearchClient, WebSearchToolSource
from zalo_grok.transport.oauth_server import create_oauth_app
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
    oauth_store: OAuthStore | None = None
    google_oauth: GoogleOAuthClient | None = None
    google_workspace: GoogleWorkspaceToolSource | None = None
    oauth_server: uvicorn.Server | None = None
    if settings.oauth_configured():
        assert settings.oauth_encryption_key is not None
        assert settings.google_client_secret is not None
        oauth_store = OAuthStore(
            settings.db_path, settings.oauth_encryption_key.get_secret_value()
        )
        google_oauth = GoogleOAuthClient(
            store=oauth_store,
            client_id=settings.google_client_id,
            client_secret=settings.google_client_secret.get_secret_value(),
            public_base_url=settings.oauth_public_base_url,
            scopes=settings.google_oauth_scopes,
        )
        google_workspace = GoogleWorkspaceToolSource(google_oauth)
        oauth_server = uvicorn.Server(
            uvicorn.Config(
                create_oauth_app(google_oauth),
                host=settings.oauth_host,
                port=settings.oauth_port,
                log_level="warning",
            )
        )

    mcp_sources = await connect_mcp_sources(
        load_mcp_configs(settings.mcp_config_path),
        header_provider=google_oauth.auth_headers if google_oauth else None,
    )

    search = (SearchClient(search_key)) if search_key else None
    image_fetcher = HttpImageFetcher() if settings.vision_enabled else None
    sources = [ClockToolSource(), *mcp_sources]
    if search is not None:
        sources.insert(0, WebSearchToolSource(search))
    if google_workspace is not None:
        sources.append(google_workspace)
    owners = {u.strip() for u in settings.owner_user_ids.split(",") if u.strip()}
    tool_registry = ToolRegistry(
        sources=sources,
        owner_user_ids=owners,
        max_output_chars=settings.max_tool_output_chars,
        is_user_connected=google_oauth.is_connected if google_oauth else None,
    )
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
                    tools=tool_registry,
                    max_tool_steps=max_tool_steps,
                    show_stats=settings.show_stats,
                    compact_max_chars=settings.compact_max_chars,
                    vision_enabled=settings.vision_enabled,
                    image_fetcher=image_fetcher,
                    oauth_manager=google_oauth,
                )
                if reply is not None:
                    await client.send_message(reply)
                    logger.info(
                        "RECIEVED: %s; SENT: %s",
                        msg.text or "[image]",
                        reply.text,
                    )
            except TransportError as exc:
                logger.warning("Failed to send reply: %s", exc)
            except Exception:
                logger.exception("Unhandled worker error")
            finally:
                queue.task_done()

    worker_task = None
    oauth_task = None
    try:
        try:
            await client.load_bot_name()
        except AuthError:
            logger.error("Auth Error - Check Bot Token")
            return
        except TransportError as exc:
            logger.warning("Failed to call getMe: %s", exc)
        if oauth_server is not None:
            oauth_task = asyncio.create_task(oauth_server.serve())
            logger.info(
                "OAuth callback server listening on http://%s:%d",
                settings.oauth_host,
                settings.oauth_port,
            )
        worker_task = asyncio.create_task(worker())
        await poller()
    finally:
        if oauth_server is not None:
            oauth_server.should_exit = True
        if oauth_task is not None:
            await asyncio.gather(oauth_task, return_exceptions=True)
        if worker_task is not None:
            worker_task.cancel()
            await asyncio.gather(worker_task, return_exceptions=True)
        if search is not None:
            await search.close()
        if image_fetcher is not None:
            await image_fetcher.close()
        if google_workspace is not None:
            await google_workspace.close()
        if google_oauth is not None:
            await google_oauth.close()
        if oauth_store is not None:
            oauth_store.close()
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
