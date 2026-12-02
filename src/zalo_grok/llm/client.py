import logging
import time

from openai import OpenAI, OpenAIError

from zalo_grok.core.models import LLMResponse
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
        self._client = OpenAI(
            base_url=base_url, api_key=api_key, timeout=timeout_s, max_retries=0
        )

    def close(self) -> None:
        self._client.close()

    def generate(self, prompt: str) -> LLMResponse:
        start = time.perf_counter()
        try:
            resp = self._client.chat.completions.create(
                model=self._model,
                max_tokens=self._max_token,
                messages=[{"role": "user", "content": prompt}],
            )
        except OpenAIError:
            raise LLMError("LLM request failed") from None
        if (
            not resp.choices
            or not resp.choices[0].message
            or not resp.choices[0].message.content
        ):
            raise LLMError("LLM returned empty response")
        content = resp.choices[0].message.content.strip()
        if not content:
            raise LLMError("LLM returned empty response")
        tokens = resp.usage.completion_tokens if resp.usage else None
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
