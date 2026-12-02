import logging
import time

from openai import AsyncOpenAI, OpenAIError

from zalo_grok.core.models import ChatMessage, LLMResponse
from zalo_grok.errors import LLMError

logger = logging.getLogger(__name__)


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

    async def generate(self, messages: list[ChatMessage]) -> LLMResponse:
        start = time.perf_counter()
        try:
            resp = await self._client.chat.completions.create(
                model=self._model,
                max_tokens=self._max_token,
                messages=[{"role": m.role, "content": m.content} for m in messages],
            )
        except OpenAIError:
            raise LLMError("LLM request failed") from None
        tokens = resp.usage.completion_tokens if resp.usage else None
        if not resp.choices or not resp.choices[0].message:
            raise LLMError("LLM returned empty response")
        content = (resp.choices[0].message.content or "").strip()
        if not content:
            logger.warning(
                "Empty LLM response | finish_reason=%s | tokens=%s",
                resp.choices[0].finish_reason,
                tokens,
            )
            raise LLMError("LLM returned empty response")
        elapsed_s = time.perf_counter() - start
        logger.info(
            "tokens: %s | elapsed time: %.2f | tok/s: %.1f",
            tokens,
            elapsed_s,
            float(tokens / elapsed_s)
            if (tokens is not None and elapsed_s > 0)
            else 0.0,
        )
        return LLMResponse(content, elapsed_s=elapsed_s, completion_tokens=tokens)
