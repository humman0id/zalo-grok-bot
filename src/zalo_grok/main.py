import logging
from time import sleep

from zalo_grok.config.logging import setup_logging
from zalo_grok.config.settings import load_settings
from zalo_grok.core.chat import handle_message
from zalo_grok.core.dedupe import MessageDeduplicator
from zalo_grok.errors import AuthError, TransportError
from zalo_grok.llm.client import LLMClient
from zalo_grok.transport.zalo import ZaloClient


def main() -> None:
    settings = load_settings()
    token = settings.bot_token.get_secret_value()
    client = ZaloClient(token, poll_timeout=10)
    dedupe = MessageDeduplicator(1000)
    backoff = 1
    setup_logging(settings.log_level)
    logger = logging.getLogger(__name__)
    llm = LLMClient(
        settings.llm_base_url,
        settings.llm_api_key.get_secret_value(),
        settings.llm_model,
        settings.llm_timeout_s,
        settings.llm_max_token,
    )
    try:
        while True:
            try:
                msg = client.get_update()
                backoff = 1
                if msg is None:
                    continue
                reply = handle_message(msg, dedupe, llm)
                if reply is not None:
                    client.send_message(reply)
                    logger.info("RECIEVED: %s; SENT: %s", msg.text, reply.text)
            except AuthError:
                logger.error("AUTH ERROR PLEASE CHECK TOKEN!!!")
                break
            except TransportError as exc:
                logger.warning("TRANSPORT ERROR (%s), retrying in %ss", exc, backoff)
                sleep(backoff)
                backoff = min(backoff * 2, 30)
    except KeyboardInterrupt:
        logger.info("KEYBOARD INTERUPT")
    finally:
        llm.close()
        client.close()
