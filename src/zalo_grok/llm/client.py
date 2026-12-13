import logging
import time
from typing import Any

from openai import AsyncOpenAI, OpenAIError

from zalo_grok.core.models import ChatMessage, LLMResponse, ToolCall
from zalo_grok.errors import LLMError

logger = logging.getLogger(__name__)


def _serialize_message(m: ChatMessage) -> dict[str, Any]:
    if m.role == "tool":
        return {
            "role": "tool",
            "tool_call_id": m.tool_call_id or "",
            "content": m.content,
        }
    if m.tool_calls:
        return {
            "role": m.role,
            "content": m.content or None,
            "tool_calls": [
                {
                    "id": tc.id,
                    "type": "function",
                    "function": {"name": tc.name, "arguments": tc.arguments},
                }
                for tc in m.tool_calls
            ],
        }
    if m.image_data_url:
        return {
            "role": m.role,
            "content": [
                {"type": "text", "text": m.content},
                {"type": "image_url", "image_url": {"url": m.image_data_url}},
            ],
        }
    return {"role": m.role, "content": m.content}


def _extract_cached_tokens(resp: Any) -> int | None:
    usage = getattr(resp, "usage", None)
    if usage is not None:
        details = getattr(usage, "prompt_tokens_details", None)
        cached = (
            getattr(details, "cached_tokens", None) if details is not None else None
        )
        if isinstance(cached, int):
            return cached
        flat = getattr(usage, "prompt_cache_hit_tokens", None)
        if isinstance(flat, int):
            return flat
    timings = getattr(resp, "timings", None)
    if isinstance(timings, dict):
        cache_n = timings.get("cache_n")
        if isinstance(cache_n, int):
            return cache_n
    return None


class LLMClient:
    def __init__(
        self,
        base_url: str,
        api_key: str,
        model: str,
        timeout_s: float = 60,
        max_token: int = 2000,
    ) -> None:
        self._base_url = base_url
        self._api_key = api_key
        self._model = model
        self._timeout_s = timeout_s
        self._max_token = max_token
        self._client = AsyncOpenAI(
            base_url=base_url, api_key=api_key, timeout=timeout_s, max_retries=0
        )

    async def close(self) -> None:
        await self._client.close()

    async def generate(
        self,
        messages: list[ChatMessage],
        tools: list[dict[str, Any]] | None = None,
    ) -> LLMResponse:
        start = time.perf_counter()
        kwargs: dict[str, Any] = {
            "model": self._model,
            "max_tokens": self._max_token,
            "messages": [_serialize_message(m) for m in messages],
        }
        if tools:
            kwargs["tools"] = tools
            kwargs["tool_choice"] = "auto"
        try:
            resp = await self._client.chat.completions.create(**kwargs)
        except OpenAIError:
            raise LLMError("LLM request failed") from None
        tokens = resp.usage.completion_tokens if resp.usage else None
        prompt_tokens = resp.usage.prompt_tokens if resp.usage else None
        cached_tokens = _extract_cached_tokens(resp)
        if not resp.choices or not resp.choices[0].message:
            raise LLMError("LLM returned empty response")
        msg = resp.choices[0].message
        content = (msg.content or "").strip()
        tool_calls = tuple(
            ToolCall(
                id=tc.id,
                name=tc.function.name,
                arguments=tc.function.arguments or "{}",
            )
            for tc in (msg.tool_calls or [])
        )
        if not content and not tool_calls:
            logger.warning(
                "Empty LLM response | finish_reason=%s | tokens=%s",
                resp.choices[0].finish_reason,
                tokens,
            )
            raise LLMError("LLM returned empty response")
        elapsed_s = time.perf_counter() - start
        tok_s = (
            float(tokens / elapsed_s) if (tokens is not None and elapsed_s > 0) else 0.0
        )
        cache_pct = (
            f"{(cached_tokens / prompt_tokens) * 100:.0f}%"
            if (
                cached_tokens is not None
                and prompt_tokens is not None
                and prompt_tokens > 0
            )
            else "n/a"
        )
        logger.info(
            "in: %s (cached: %s, %s) | out: %s | elapsed: %.2fs | tok/s: %.1f | tool_calls: %d",
            prompt_tokens,
            cached_tokens,
            cache_pct,
            tokens,
            elapsed_s,
            tok_s,
            len(tool_calls),
        )
        return LLMResponse(
            content,
            elapsed_s=elapsed_s,
            completion_tokens=tokens,
            prompt_tokens=prompt_tokens,
            cached_tokens=cached_tokens,
            tool_calls=tool_calls,
        )
