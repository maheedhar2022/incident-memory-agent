"""Hindsight Cloud / server memory wrapper. All Hindsight calls live here."""

from __future__ import annotations

import logging
from typing import Any

from hindsight_client import Hindsight

from app.config import Settings, get_settings
from app.schemas import RecalledMemory

logger = logging.getLogger(__name__)


class HindsightUnavailableError(RuntimeError):
    """Raised when Hindsight cannot be reached or returns an API error."""


class HindsightMemory:
    """Thin wrapper around the installed hindsight-client SDK."""

    def __init__(self, settings: Settings | None = None, client: Any | None = None) -> None:
        self.settings = settings or get_settings()
        self._client = client

    @property
    def client(self) -> Hindsight:
        """Lazily initialize the Hindsight client."""
        if self._client is None:
            self._client = Hindsight(
                base_url=self.settings.hindsight_url,
                api_key=self.settings.hindsight_api_key or None,
                timeout=30.0,
            )
        return self._client

    def close(self) -> None:
        """Close the underlying Hindsight client if initialized."""
        if self._client is not None and hasattr(self._client, "close"):
            try:
                self._client.close()
            except Exception:
                pass

    def health_check(self) -> tuple[bool, str | None, str | None]:
        """Check Hindsight connectivity via get_version().

        Returns (ok, api_version, warning).
        """
        if not self.settings.hindsight_url:
            return False, None, "HINDSIGHT_URL is not configured."
        if "vectorize.io" in self.settings.hindsight_url and not self.settings.hindsight_api_key:
            return False, None, "HINDSIGHT_API_KEY is not set for Hindsight Cloud."
        try:
            version = self.client.get_version()
            return True, getattr(version, "api_version", None), None
        except Exception as exc:  # pragma: no cover - network/SDK errors vary
            logger.warning("Hindsight health check failed: %s", exc)
            return False, None, f"Hindsight unreachable: {exc}"

    def ensure_bank(self, mission: str | None = None) -> None:
        """Ensure the configured memory bank exists."""
        try:
            self.client.create_bank(
                bank_id=self.settings.bank_id,
                name="Incident Memory Agent",
                mission=mission
                or (
                    "Store production incident symptoms, root causes, failed fixes, "
                    "and verified remediations for on-call engineers."
                ),
            )
        except Exception as exc:
            raise HindsightUnavailableError(f"Failed to initialize bank: {exc}") from exc

    def retain_incident(
        self,
        document_id: str,
        content: str,
        context: str | None = None,
        timestamp: str | None = None,
        metadata: dict[str, str] | None = None,
        tags: list[str] | None = None,
    ) -> bool:
        """Retain an incident or outcome with a stable document_id to prevent duplicates."""
        try:
            resp = self.client.retain(
                bank_id=self.settings.bank_id,
                content=content,
                timestamp=timestamp,
                context=context,
                document_id=document_id,
                metadata=metadata,
                tags=tags,
                update_mode="replace",
            )
            return bool(getattr(resp, "success", True))
        except Exception as exc:
            raise HindsightUnavailableError(f"Hindsight retain failed: {exc}") from exc

    def recall_incidents(
        self,
        query: str,
        budget: str = "mid",
        max_tokens: int = 2048,
        tags: list[str] | None = None,
    ) -> list[RecalledMemory]:
        """Recall relevant incident memories from Hindsight."""
        try:
            resp = self.client.recall(
                bank_id=self.settings.bank_id,
                query=query,
                budget=budget,
                max_tokens=max_tokens,
                tags=tags,
            )
        except Exception as exc:
            raise HindsightUnavailableError(f"Hindsight recall failed: {exc}") from exc

        items: list[RecalledMemory] = []
        for r in getattr(resp, "results", []) or []:
            items.append(
                RecalledMemory(
                    id=str(getattr(r, "id", "")),
                    document_id=getattr(r, "document_id", None),
                    text=str(getattr(r, "text", "")),
                    context=getattr(r, "context", None),
                )
            )
        return items

    def reflect_service(self, service: str, query: str | None = None) -> str:
        """Reflect on recurring causes and fix patterns for a service."""
        prompt = query or (
            f"Summarize recurring incident causes, failed fixes to avoid, and reliable "
            f"remediations for service '{service}'."
        )
        try:
            resp = self.client.reflect(
                bank_id=self.settings.bank_id,
                query=prompt,
                budget="low",
                tags=[service] if service else None,
            )
            return str(getattr(resp, "text", ""))
        except Exception as exc:
            raise HindsightUnavailableError(f"Hindsight reflect failed: {exc}") from exc
