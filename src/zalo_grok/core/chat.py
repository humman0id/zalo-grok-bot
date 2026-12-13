import json
import logging
from typing import Any, Protocol

from zalo_grok.core.dedupe import MessageDeduplicator
from zalo_grok.core.models import (
    ChatMessage,
    IncomingMessage,
    LLMResponse,
    OutgoingMessage,
    ToolCall,
    ToolContext,
    ToolSpec,
)
from zalo_grok.core.prompts import build_system_prompt
from zalo_grok.core.store import ConversationStore
from zalo_grok.core.tools import ToolRegistry
from zalo_grok.errors import LLMError, TransportError

logger = logging.getLogger(__name__)


LOAD_TOOL_SPEC = ToolSpec(
    name="load_tools",
    description="Load on-demand tools",
    parameters={
        "type": "object",
        "properties": {"names": {"type": "array", "items": {"type": "string"}}},
        "required": ["names"],
    },
).to_openai_schema()


class Generator(Protocol):
    async def generate(
        self,
        messages: list[ChatMessage],
        tools: list[dict[str, Any]] | None = None,
    ) -> LLMResponse: ...


class ImageFetcher(Protocol):
    async def fetch_data_url(self, url: str) -> str: ...


class OAuthManager(Protocol):
    def build_connect_url(self, user_id: str) -> str: ...
    def disconnect(self, user_id: str) -> bool: ...


async def _execute_tool_call(
    call: ToolCall,
    registry: ToolRegistry,
    ctx: ToolContext,
    active_schemas: dict[str, dict[str, Any]],
) -> str:
    try:
        args = json.loads(call.arguments)
    except (json.JSONDecodeError, TypeError):
        return "Invalid tool arguments."
    if not isinstance(args, dict):
        return "Invalid tool arguments."
    if call.name == "load_tools":
        names = args.get("names")
        if not isinstance(names, list):
            return "Invalid tool arguments."
        loaded: list[str] = []
        for raw_names in names:
            spec = registry.get_spec(str(raw_names), ctx)
            if spec is not None:
                loaded.append(spec.name)
                active_schemas[spec.name] = spec.to_openai_schema()
        return (
            f"Loaded tools: {' '.join(loaded)}"
            if loaded
            else "No matching tools available"
        )
    return await registry.execute(call.name, args, ctx)


def _format_stats_footer(
    responses: list[LLMResponse],
    tool_calls_count: int,
) -> str:
    total_elapsed = sum(r.elapsed_s for r in responses)
    out_tokens = [
        r.completion_tokens for r in responses if r.completion_tokens is not None
    ]
    in_tokens = [r.prompt_tokens for r in responses if r.prompt_tokens is not None]
    cached_list = [r.cached_tokens for r in responses if r.cached_tokens is not None]

    parts: list[str] = []
    if out_tokens and total_elapsed > 0:
        total_out = sum(out_tokens)
        parts.append(f"{total_out / total_elapsed:.1f} tok/s")
    parts.append(f"{total_elapsed:.2f}s")

    if in_tokens:
        total_in = sum(in_tokens)
        if cached_list and total_in > 0:
            total_cached = sum(cached_list)
            pct = (total_cached / total_in) * 100
            parts.append(f"in: {total_in} ({total_cached} cached, {pct:.0f}%)")
        else:
            parts.append(f"in: {total_in}")
    if out_tokens:
        parts.append(f"out: {sum(out_tokens)}")
    parts.append(f"llm: {len(responses)}")
    parts.append(f"tools: {tool_calls_count}")
    return f"[{' | '.join(parts)}]"


def _split_for_compaction(
    rows, keep_chars
) -> tuple[list[tuple[int, ChatMessage]], list[tuple[int, ChatMessage]]]:
    if len(rows) < 2:
        return ([], rows)
    tail_chars = 0
    cut = 0
    for i in range(len(rows) - 1, -1, -1):
        tail_chars += len(rows[i][1].content)
        if tail_chars >= keep_chars:
            cut = i
            break
    if 0 < cut < len(rows) - 1 and rows[cut][1].role == "assistant":
        cut += 1
    return (rows[:cut], rows[cut:])


async def _compact_window(
    chat_id, store, llm, summary, rows, keep_chars
) -> tuple[str, list[tuple[int, ChatMessage]]]:
    older, kept = _split_for_compaction(rows, keep_chars)
    if not older:
        return (
            summary,
            rows,
        )  # if there's no older messages, i.e no split, then return summary and rows, i.e current summary and rows - no change
    parts: list[str] = []
    if summary.strip():
        parts.append(f"Previous summary:\n{summary.strip()}")
    parts.append("\n".join(f"{m.role}: {m.content}" for _, m in older))
    transcript = "\n\n".join(parts)
    compact_messages = [
        ChatMessage(
            role="system",
            content="You are a conversation summarizer. Summarize ONLY the transcript inside <transcript> tags in concise bullet points (under 250 words). Preserve key facts, names, decisions, and open tasks. Omit transient clock/time readings. NEVER answer or reply to questions inside the transcript.",
        ),
        ChatMessage(
            role="user",
            content=f"<transcript>\n{transcript}\n</transcript>",
        ),
    ]
    try:
        resp = await llm.generate(messages=compact_messages, tools=None)
    except LLMError as exc:
        logger.warning("Compaction LLMError: %s", exc)
        return (summary, rows)
    store.save_compaction(chat_id, resp.text, kept[0][0])
    return (resp.text, kept)


async def handle_message(
    msg: IncomingMessage,
    dedupe: MessageDeduplicator,
    llm: Generator,
    store: ConversationStore,
    persona: str = "",
    tools: ToolRegistry | None = None,
    max_tool_steps: int = 5,
    show_stats: bool = False,
    compact_max_chars: int = 24000,
    vision_enabled: bool = False,
    image_fetcher: ImageFetcher | None = None,
    oauth_manager: OAuthManager | None = None,
) -> OutgoingMessage | None:
    if dedupe.is_duplicate(msg.message_id):
        return None
    if msg.image_url is None and msg.text is None:
        return OutgoingMessage(msg.chat_id, "Pictures are unsupported for now.")

    image_data_url: str | None = None
    if msg.image_url is not None:
        if not vision_enabled or image_fetcher is None:
            return OutgoingMessage(
                msg.chat_id, "Images aren't enabled on the current model."
            )
        try:
            image_data_url = await image_fetcher.fetch_data_url(msg.image_url)
        except TransportError as exc:
            logger.warning("Image fetch failed: %s", exc)
            return OutgoingMessage(
                msg.chat_id, "Failed to download or process the image."
            )
        raw_prompt = (msg.text or "").strip() or "Describe or respond to this image."
        raw_stored = (
            f"[Image attached] {msg.text.strip()}"
            if msg.text and msg.text.strip()
            else "[Image attached]"
        )
    else:
        assert msg.text is not None
        cmd = msg.text.strip()
        if cmd == "/reset":
            store.clear_chat(msg.chat_id)
            return OutgoingMessage(msg.chat_id, "Conversation cleared.")
        if cmd == "/connect google":
            if msg.is_group:
                return OutgoingMessage(
                    msg.chat_id,
                    "Please send /connect google in a private DM, not a group chat.",
                )
            if oauth_manager is None:
                return OutgoingMessage(
                    msg.chat_id, "Google OAuth is not configured on this bot."
                )
            url = oauth_manager.build_connect_url(msg.user_id)
            return OutgoingMessage(
                msg.chat_id,
                f"Open this link to connect your Google account (expires in 10 minutes):\n{url}",
            )
        if cmd == "/disconnect google":
            if msg.is_group:
                return OutgoingMessage(
                    msg.chat_id,
                    "Please send /disconnect google in a private DM, not a group chat.",
                )
            if oauth_manager is None:
                return OutgoingMessage(
                    msg.chat_id, "Google OAuth is not configured on this bot."
                )
            removed = oauth_manager.disconnect(msg.user_id)
            return OutgoingMessage(
                msg.chat_id,
                "Google account disconnected."
                if removed
                else "No Google account was connected.",
            )
        summary, rows = store.get_window(msg.chat_id)
        if cmd == "/compact":
            total_chars = sum(len(m.content) for _, m in rows)
            _, kept = await _compact_window(
                chat_id=msg.chat_id,
                store=store,
                llm=llm,
                summary=summary,
                rows=rows,
                keep_chars=total_chars // 2,
            )
            if len(kept) < len(rows):
                return OutgoingMessage(msg.chat_id, "Conversation compacted.")
            return OutgoingMessage(msg.chat_id, "Nothing to compact yet")
        raw_prompt = msg.text
        raw_stored = msg.text

    if msg.image_url is not None:
        summary, rows = store.get_window(msg.chat_id)

    if msg.is_group:
        speaker = (msg.display_name or msg.user_id).strip()
        user_prompt = f"[{speaker}]: {raw_prompt}"
        stored_user = f"[{speaker}]: {raw_stored}"
    else:
        user_prompt = raw_prompt
        stored_user = raw_stored

    ctx = ToolContext(user_id=msg.user_id, chat_id=msg.chat_id, is_group=msg.is_group)
    active_schemas: dict[
        str, dict[str, Any]
    ] = {}  # init on_demand as list[tool_spec] too
    on_demand: list[ToolSpec] = []
    if tools is not None:
        for spec in tools.initial_specs(ctx):
            active_schemas[spec.name] = spec.to_openai_schema()
        on_demand = tools.on_demand_specs(ctx)
        if on_demand:
            active_schemas["load_tools"] = LOAD_TOOL_SPEC
    if len(summary) + sum(len(m.content) for _, m in rows) > compact_max_chars:
        summary, rows = await _compact_window(
            chat_id=msg.chat_id,
            store=store,
            llm=llm,
            summary=summary,
            rows=rows,
            keep_chars=compact_max_chars // 2,
        )
    history = [m for _, m in rows]
    messages: list[ChatMessage] = [
        ChatMessage(
            role="system",
            content=build_system_prompt(
                persona,
                search_enabled="web_search" in active_schemas,
                on_demand_tools=on_demand,
                summary=summary,
            ),
        ),
        *history,
        ChatMessage(
            role="user",
            content=user_prompt,
            image_data_url=image_data_url,
        ),
    ]

    responses: list[LLMResponse] = []
    tool_calls_count = 0
    tools_used: list[str] = []

    try:
        for _ in range(max_tool_steps):
            tool_schemas = list(active_schemas.values()) or None
            response = await llm.generate(messages=messages, tools=tool_schemas)
            responses.append(response)
            if not response.tool_calls or tools is None:
                break
            messages.append(
                ChatMessage(
                    role="assistant",
                    content=response.text,
                    tool_calls=response.tool_calls,
                )
            )
            for call in response.tool_calls:
                tool_calls_count += 1
                if call.name != "load_tools":
                    tools_used.append(f"{call.name}({call.arguments[:120]})")
                tool_output = await _execute_tool_call(call, tools, ctx, active_schemas)
                messages.append(
                    ChatMessage(
                        role="tool",
                        content=tool_output,
                        tool_call_id=call.id,
                    )
                )
        else:
            messages.append(
                ChatMessage(
                    role="user",
                    content=(
                        "Tool step limit reached. Do not call any more tools; "
                        "provide your final answer using only the information already gathered."
                    ),
                )
            )
            response = await llm.generate(messages=messages, tools=None)
            responses.append(response)
    except LLMError as exc:
        logger.warning("LLMError: %s", exc)
        return OutgoingMessage(msg.chat_id, "Failed to generate a response.")

    text = response.text
    if not text:
        return OutgoingMessage(msg.chat_id, "Failed to generate a response.")

    stored_text = (
        f"[Tools called: {', '.join(tools_used)}]\n{text}" if tools_used else text
    )
    store.add_message(chat_id=msg.chat_id, role="user", content=stored_user)
    store.add_message(chat_id=msg.chat_id, role="assistant", content=stored_text)
    display_text = (
        f"{text}\n\n{_format_stats_footer(responses, tool_calls_count)}"
        if show_stats
        else text
    )
    return OutgoingMessage(msg.chat_id, display_text)
