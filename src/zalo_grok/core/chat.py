import json
import logging
from typing import Any, Protocol

from zalo_grok.core.dedupe import MessageDeduplicator
from zalo_grok.core.models import (
    ChatMessage,
    IncomingMessage,
    LLMResponse,
    OutgoingMessage,
    SearchResult,
    ToolCall,
)
from zalo_grok.core.prompts import build_system_prompt, format_search_results
from zalo_grok.core.store import ConversationStore
from zalo_grok.errors import LLMError, SearchError

logger = logging.getLogger(__name__)

WEB_SEARCH_TOOL: dict[str, Any] = {
    "type": "function",
    "function": {
        "name": "web_search",
        "description": "Search the web for current, live, or recent information.",
        "parameters": {
            "type": "object",
            "properties": {
                "query": {
                    "type": "string",
                    "description": "Concise web search query.",
                }
            },
            "required": ["query"],
        },
    },
}


class Generator(Protocol):
    async def generate(
        self,
        messages: list[ChatMessage],
        tools: list[dict[str, Any]] | None = None,
    ) -> LLMResponse: ...


class SearchProvider(Protocol):
    async def search(self, query: str, max_results: int = 5) -> list[SearchResult]: ...


async def _execute_tool_call(call: ToolCall, search: SearchProvider) -> str:
    if call.name != "web_search":
        return f"Unknown tool: {call.name}"
    try:
        args = json.loads(call.arguments)
    except (json.JSONDecodeError, TypeError):
        return "Invalid tool arguments."
    query = str(args.get("query") or "").strip() if isinstance(args, dict) else ""
    if not query:
        return "Missing search query."
    logger.info("Tool call: web_search(query=%r)", query)
    try:
        results = await search.search(query)
    except SearchError as exc:
        logger.warning("SearchError: %s", exc)
        return (
            "Web search is currently unavailable. Answer using your own knowledge "
            "and clearly note that live search could not be reached."
        )
    return format_search_results(results)


async def handle_message(
    msg: IncomingMessage,
    dedupe: MessageDeduplicator,
    llm: Generator,
    store: ConversationStore,
    persona: str = "",
    search: SearchProvider | None = None,
    max_tool_steps: int = 2,
) -> OutgoingMessage | None:
    if dedupe.is_duplicate(msg.message_id):
        return None
    if msg.text is None:
        return OutgoingMessage(msg.chat_id, "Pictures are unsupported for now.")
    if msg.text.strip() == "/reset":
        store.clear_chat(msg.chat_id)
        return OutgoingMessage(msg.chat_id, "Conversation cleared.")

    history = store.get_recent_messages(msg.chat_id)
    messages: list[ChatMessage] = [
        ChatMessage(
            role="system",
            content=build_system_prompt(persona, search_enabled=search is not None),
        ),
        *history,
        ChatMessage(role="user", content=msg.text),
    ]
    tools = [WEB_SEARCH_TOOL] if search is not None else None

    try:
        for _ in range(max_tool_steps):
            response = await llm.generate(messages=messages, tools=tools)
            if not response.tool_calls or search is None:
                break
            messages.append(
                ChatMessage(
                    role="assistant",
                    content=response.text,
                    tool_calls=response.tool_calls,
                )
            )
            for call in response.tool_calls:
                tool_output = await _execute_tool_call(call, search)
                messages.append(
                    ChatMessage(
                        role="tool",
                        content=tool_output,
                        tool_call_id=call.id,
                    )
                )
        else:
            response = await llm.generate(messages=messages, tools=None)
    except LLMError as exc:
        logger.warning("LLMError: %s", exc)
        return OutgoingMessage(msg.chat_id, "Failed to generate a response.")

    text = response.text
    if not text:
        return OutgoingMessage(msg.chat_id, "Failed to generate a response.")

    store.add_message(chat_id=msg.chat_id, role="user", content=msg.text)
    store.add_message(chat_id=msg.chat_id, role="assistant", content=text)
    return OutgoingMessage(msg.chat_id, text)
