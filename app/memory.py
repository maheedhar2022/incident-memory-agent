"""Hindsight Cloud / server memory wrapper. All Hindsight calls live here."""

from __future__ import annotations

import logging
from typing import Any

from hindsight_client import Hindsight

from app.config import Settings, get_settings
from app.schemas import MemoryItem, RecalledMemory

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
            api_key = self.settings.hindsight_api_key.get_secret_value()
            self._client = Hindsight(
                base_url=self.settings.hindsight_url,
                api_key=api_key or None,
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
        if (
            "vectorize.io" in self.settings.hindsight_url
            and not self.settings.hindsight_api_key.get_secret_value()
        ):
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
        min_semantic: float | None = None,
        min_keyword: float | None = None,
        types: list[str] | None = None,
        trace: bool = False,
        prefer_observations: bool | None = None,
    ) -> list[RecalledMemory]:
        """Recall relevant incident memories from Hindsight, filtering low-relevance noise."""
        eff_min_semantic = (
            self.settings.min_semantic_score if min_semantic is None else min_semantic
        )
        eff_min_keyword = (
            self.settings.min_keyword_score if min_keyword is None else min_keyword
        )
        call_kwargs: dict[str, Any] = {
            "bank_id": self.settings.bank_id,
            "query": query,
            "budget": budget,
            "max_tokens": max_tokens,
            "tags": tags,
        }
        if types is not None:
            call_kwargs["types"] = types
        if trace:
            call_kwargs["trace"] = True
        if prefer_observations is not None:
            call_kwargs["prefer_observations"] = prefer_observations
        try:
            resp = self.client.recall(**call_kwargs)
        except Exception as exc:
            raise HindsightUnavailableError(f"Hindsight recall failed: {exc}") from exc

        kept, _ = self._filter_recall_response(
            resp,
            min_semantic=eff_min_semantic,
            min_keyword=eff_min_keyword,
        )
        return kept

    def recall_with_trace(
        self,
        query: str,
        *,
        tags: list[str] | None = None,
        types: list[str] | None = None,
        budget: str = "mid",
        max_tokens: int = 2048,
        prefer_observations: bool | None = None,
        min_semantic: float | None = None,
        min_keyword: float | None = None,
    ) -> dict[str, Any]:
        """Recall memories with trace enabled and return kept results plus filter counts."""
        eff_min_semantic = (
            self.settings.min_semantic_score if min_semantic is None else min_semantic
        )
        eff_min_keyword = (
            self.settings.min_keyword_score if min_keyword is None else min_keyword
        )
        call_kwargs: dict[str, Any] = {
            "bank_id": self.settings.bank_id,
            "query": query,
            "budget": budget,
            "max_tokens": max_tokens,
            "tags": tags,
            "trace": True,
        }
        if types is not None:
            call_kwargs["types"] = types
        if prefer_observations is not None:
            call_kwargs["prefer_observations"] = prefer_observations
        try:
            resp = self.client.recall(**call_kwargs)
        except Exception as exc:
            raise HindsightUnavailableError(f"Hindsight recall failed: {exc}") from exc

        kept, total_raw = self._filter_recall_response(
            resp,
            min_semantic=eff_min_semantic,
            min_keyword=eff_min_keyword,
        )
        total_kept = len(kept)
        return {
            "results": kept,
            "total_raw": total_raw,
            "total_kept": total_kept,
            "filtered_out": total_raw - total_kept,
            "trace_available": getattr(resp, "trace", None) is not None,
        }

    def list_memories(
        self,
        *,
        fact_type: str | None = None,
        tags: list[str] | None = None,
        search_query: str | None = None,
        limit: int = 50,
        offset: int = 0,
    ) -> tuple[list[MemoryItem], int]:
        """List stored memory units from Hindsight."""
        try:
            resp = self.client.list_memories(
                bank_id=self.settings.bank_id,
                type=fact_type,
                search_query=search_query,
                limit=limit,
                offset=offset,
                tags=tags,
            )
        except Exception as exc:
            raise HindsightUnavailableError(f"Hindsight list_memories failed: {exc}") from exc

        raw_items = getattr(resp, "items", None) or []
        items: list[MemoryItem] = []
        for item in raw_items:
            raw_fact_type = getattr(item, "fact_type", None) or None
            doc_id = getattr(item, "document_id", None) or None
            context = getattr(item, "context", None) or None
            r_tags = [str(t) for t in (getattr(item, "tags", None) or [])]
            entities = self._parse_entities(getattr(item, "entities", None))
            proof_count = getattr(item, "proof_count", None)
            occurred_start = (
                getattr(item, "occurred_start", None)
                or getattr(item, "var_date", None)
                or None
            )
            mentioned_at = getattr(item, "mentioned_at", None) or None
            state = getattr(item, "state", None) or None
            items.append(
                MemoryItem(
                    id=str(getattr(item, "id", "")),
                    text=str(getattr(item, "text", "")),
                    fact_type=str(raw_fact_type) if raw_fact_type else None,
                    document_id=str(doc_id) if doc_id else None,
                    context=str(context) if context else None,
                    tags=r_tags,
                    entities=entities,
                    proof_count=int(proof_count) if proof_count is not None else None,
                    occurred_start=str(occurred_start) if occurred_start else None,
                    mentioned_at=str(mentioned_at) if mentioned_at else None,
                    state=str(state) if state else None,
                )
            )
        total = getattr(resp, "total", None)
        return items, int(total) if total is not None else len(items)

    def get_memory_counts(self) -> dict[str, int]:
        """Return memory unit counts across world, experience, and observation types."""
        counts: dict[str, int] = {}
        for fact_type in ("world", "experience", "observation"):
            try:
                resp = self.client.list_memories(
                    bank_id=self.settings.bank_id,
                    type=fact_type,
                    limit=1,
                )
            except Exception as exc:
                raise HindsightUnavailableError(
                    f"Hindsight list_memories count failed for {fact_type}: {exc}"
                ) from exc
            total = getattr(resp, "total", None)
            counts[fact_type] = (
                int(total)
                if total is not None
                else len(getattr(resp, "items", None) or [])
            )
        counts["total"] = counts["world"] + counts["experience"] + counts["observation"]
        return counts

    def _filter_recall_response(
        self,
        resp: Any,
        *,
        min_semantic: float,
        min_keyword: float,
    ) -> tuple[list[RecalledMemory], int]:
        raw_results = getattr(resp, "results", []) or []
        candidates: list[tuple[RecalledMemory, bool]] = []
        matched_incident_ids: set[str] = set()

        for r in raw_results:
            doc_id = getattr(r, "document_id", None)
            r_tags = list(getattr(r, "tags", None) or [])
            incident_id = self._resolve_incident_id(doc_id, r_tags)

            scores = getattr(r, "scores", None)
            sem = getattr(scores, "semantic", None) if scores is not None else None
            kw = getattr(scores, "keyword", None) if scores is not None else None
            final_score = getattr(scores, "final", None) if scores is not None else None
            reranker_score = getattr(scores, "reranker", None) if scores is not None else None
            fact_type = getattr(r, "type", None) or None
            occurred_start = getattr(r, "occurred_start", None) or None

            if scores is None:
                logger.warning(
                    "Hindsight recall result missing scores for id=%s document_id=%s; failing closed.",
                    getattr(r, "id", ""),
                    doc_id,
                )
                passed = False
            else:
                passed = self._is_relevant(
                    sem, kw, min_semantic=min_semantic, min_keyword=min_keyword
                )
            if passed and incident_id:
                matched_incident_ids.add(incident_id)

            mem = RecalledMemory(
                id=str(getattr(r, "id", "")),
                document_id=doc_id,
                incident_id=incident_id,
                text=str(getattr(r, "text", "")),
                context=getattr(r, "context", None),
                tags=r_tags,
                semantic_score=float(sem) if sem is not None else None,
                keyword_score=float(kw) if kw is not None else None,
                fact_type=str(fact_type) if fact_type else None,
                final_score=float(final_score) if final_score is not None else None,
                reranker_score=float(reranker_score) if reranker_score is not None else None,
                occurred_start=str(occurred_start) if occurred_start else None,
            )
            candidates.append((mem, passed))

        kept = [
            mem
            for mem, passed in candidates
            if passed or (mem.incident_id is not None and mem.incident_id in matched_incident_ids)
        ]
        return kept, len(raw_results)

    @staticmethod
    def _parse_entities(raw_entities: Any) -> list[str]:
        if not raw_entities:
            return []
        if isinstance(raw_entities, str):
            return [part.strip() for part in raw_entities.split(",") if part.strip()]
        if isinstance(raw_entities, (list, tuple)):
            return [str(part).strip() for part in raw_entities if str(part).strip()]
        return []

    @staticmethod
    def _resolve_incident_id(doc_id: str | None, tags: list[str]) -> str | None:
        if doc_id:
            return doc_id
        for tag in tags:
            if tag.startswith(("INC-", "FB-")):
                return tag
        return None

    @staticmethod
    def _is_relevant(
        semantic: float | None,
        keyword: float | None,
        min_semantic: float,
        min_keyword: float,
    ) -> bool:
        if semantic is not None and semantic >= min_semantic:
            return True
        if keyword is not None and keyword >= min_keyword:
            return True
        return False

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
