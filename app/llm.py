"""Groq LLM client wrapper using the OpenAI-compatible SDK."""

from __future__ import annotations

import json
import logging
import random
import re
import time
from typing import Any, TypeVar

from openai import APIConnectionError, APIStatusError, APITimeoutError, OpenAI, RateLimitError
from pydantic import BaseModel, ValidationError

from app.config import Settings, get_settings

logger = logging.getLogger(__name__)
TModel = TypeVar("TModel", bound=BaseModel)
_FENCE_RE = re.compile(r"^```(?:json)?\s*|\s*```$", re.IGNORECASE)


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
        return bool(self.settings.llm_api_key.get_secret_value())

    @property
    def client(self) -> OpenAI:
        """Lazily create the OpenAI client pointed at Groq."""
        if self._client is None:
            api_key = self.settings.llm_api_key.get_secret_value()
            if not api_key:
                raise LLMError("LLM_API_KEY is not configured.")
            self._client = OpenAI(
                api_key=api_key,
                base_url=self.settings.llm_base_url,
                timeout=30.0,
                max_retries=0,
            )
        return self._client

    def _supports_reasoning_effort(self) -> bool:
        return "gpt-oss" in (self.settings.llm_model or "").lower()

    def chat(
        self,
        system_prompt: str,
        user_prompt: str,
        max_tokens: int = 2048,
        temperature: float = 0.1,
        max_retries: int = 2,
    ) -> str:
        """Call chat completions with exponential backoff + jitter on transient errors."""
        delay = 1.0
        last_exc: Exception | None = None
        for attempt in range(max_retries + 1):
            try:
                create_kwargs: dict[str, Any] = {
                    "model": self.settings.llm_model,
                    "messages": [
                        {"role": "system", "content": system_prompt},
                        {"role": "user", "content": user_prompt},
                    ],
                    "temperature": temperature,
                    "max_tokens": max_tokens,
                }
                if self._supports_reasoning_effort():
                    create_kwargs["reasoning_effort"] = "low"
                resp = self.client.chat.completions.create(**create_kwargs)
                content = (resp.choices[0].message.content or "").strip()
                if not content:
                    raise LLMError("LLM returned empty content (increase max_tokens if reasoning exhausted budget).")
                return content
            except (APIConnectionError, APITimeoutError, RateLimitError) as exc:
                last_exc = exc
                if attempt < max_retries:
                    sleep_for = delay + random.uniform(0.0, 0.5 * delay)
                    logger.warning(
                        "Transient Groq error (%s); retrying in %.2fs",
                        type(exc).__name__,
                        sleep_for,
                    )
                    time.sleep(sleep_for)
                    delay *= 2
                elif isinstance(exc, RateLimitError):
                    raise LLMError(f"Groq rate limit exceeded: {exc}") from exc
                else:
                    raise LLMError(f"Groq LLM request failed: {exc}") from exc
            except APIStatusError as exc:
                if exc.status_code >= 500 and attempt < max_retries:
                    last_exc = exc
                    sleep_for = delay + random.uniform(0.0, 0.5 * delay)
                    logger.warning(
                        "Groq 5xx error (%s); retrying in %.2fs",
                        exc.status_code,
                        sleep_for,
                    )
                    time.sleep(sleep_for)
                    delay *= 2
                    continue
                raise LLMError(f"Groq LLM request failed: {exc}") from exc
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

    def generate_json(
        self,
        system_prompt: str,
        user_prompt: str,
        schema: type[TModel],
        max_tokens: int = 3000,
        temperature: float = 0.1,
    ) -> TModel:
        """Call LLM and validate JSON against a Pydantic schema, retrying once on invalid output."""
        raw = self.chat(
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            max_tokens=max_tokens,
            temperature=temperature,
        )
        try:
            return self._parse_schema(raw, schema)
        except (ValidationError, ValueError) as first_err:
            repair_prompt = (
                "Original request context:\n"
                f"{user_prompt}\n\n"
                "Your previous response was not valid JSON matching the required schema.\n"
                f"Validation error: {str(first_err)[:600]}\n"
                f"Previous output:\n{raw[:1200]}\n\n"
                "Return ONLY valid JSON matching the schema, with no markdown fences or extra text."
            )
            repaired = self.chat(
                system_prompt=system_prompt,
                user_prompt=repair_prompt,
                max_tokens=max_tokens,
                temperature=0.0,
            )
            try:
                return self._parse_schema(repaired, schema)
            except (ValidationError, ValueError) as second_err:
                raise LLMError(f"LLM returned invalid JSON after retry: {second_err}") from second_err

    @staticmethod
    def _parse_schema(raw: str, schema: type[TModel]) -> TModel:
        cleaned = _FENCE_RE.sub("", raw.strip()).strip()
        try:
            return schema.model_validate_json(cleaned)
        except (ValidationError, json.JSONDecodeError):
            start = cleaned.find("{")
            end = cleaned.rfind("}")
            if start != -1 and end > start:
                return schema.model_validate_json(cleaned[start : end + 1])
            raise
