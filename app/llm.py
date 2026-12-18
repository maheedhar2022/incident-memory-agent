"""Groq LLM client wrapper using the OpenAI-compatible SDK."""

from __future__ import annotations

import time
from typing import Any

from openai import OpenAI, RateLimitError

from app.config import Settings, get_settings


class LLMError(RuntimeError):
    """Raised when the LLM request fails or produces invalid output."""


class GroqLLM:
    """Thin client wrapper for Groq via the OpenAI SDK."""

    def __init__(self, settings: Settings | None = None, client: Any | None = None) -> None:
        self.settings = settings or get_settings()
        self._client = client

    @property
    def is_configured(self) -> bool:
        """Return True if an LLM API key is configured."""
        return bool(self.settings.llm_api_key)

    @property
    def client(self) -> OpenAI:
        """Lazily create the OpenAI client pointed at Groq."""
        if self._client is None:
            if not self.settings.llm_api_key:
                raise LLMError("LLM_API_KEY is not configured.")
            self._client = OpenAI(
                api_key=self.settings.llm_api_key,
                base_url=self.settings.llm_base_url,
            )
        return self._client

    def chat(
        self,
        system_prompt: str,
        user_prompt: str,
        max_tokens: int = 1500,
        temperature: float = 0.1,
        max_retries: int = 2,
    ) -> str:
        """Call chat completions with backoff on rate limits."""
        delay = 1.0
        last_exc: Exception | None = None
        for attempt in range(max_retries + 1):
            try:
                resp = self.client.chat.completions.create(
                    model=self.settings.llm_model,
                    messages=[
                        {"role": "system", "content": system_prompt},
                        {"role": "user", "content": user_prompt},
                    ],
                    temperature=temperature,
                    max_tokens=max_tokens,
                )
                content = (resp.choices[0].message.content or "").strip()
                if not content:
                    raise LLMError("LLM returned empty content (increase max_tokens if reasoning exhausted budget).")
                return content
            except RateLimitError as exc:
                last_exc = exc
                if attempt < max_retries:
                    time.sleep(delay)
                    delay *= 2
                else:
                    raise LLMError(f"Groq rate limit exceeded: {exc}") from exc
            except LLMError:
                raise
            except Exception as exc:
                raise LLMError(f"Groq LLM request failed: {exc}") from exc
        raise LLMError(f"Groq LLM request failed: {last_exc}")

    def smoke_test(self) -> str:
        """Run a minimal prompt to verify Groq model connectivity."""
        return self.chat(
            system_prompt="Reply with exactly: OK",
            user_prompt="Health check. Reply with OK.",
            max_tokens=256,
            temperature=0.0,
        )
