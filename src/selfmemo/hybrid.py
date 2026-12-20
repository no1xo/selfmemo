"""Local-first composition for optional remote document and retrieval providers."""
from __future__ import annotations

from typing import Sequence

from .models import Chunk, Document, IngestReport, SearchResult
from .ports import StorageProvider
from .ranking import order_search_results


class HybridStore:
    """Write locally first; remote failures are explicit and never roll back local data.

    This is best-effort mirroring, not a distributed transaction. Applications that
    require strong cross-provider consistency must add an outbox/reconciliation worker.
    """

    def __init__(self, local: StorageProvider, remote: StorageProvider | None = None) -> None:
        self.local = local
        self.remote = remote

    def upsert_document(self, document: Document, chunks: Sequence[Chunk]) -> IngestReport:
        self.local.upsert_document(document, chunks)
        succeeded = ["local"]
        errors: dict[str, str] = {}
        if self.remote is not None:
            try:
                self.remote.upsert_document(document, chunks)
                succeeded.append("remote")
            except Exception as exc:  # remote outage must not discard local success
                errors["remote"] = f"{type(exc).__name__}: {exc}"
        return IngestReport(document.id, len(chunks), tuple(succeeded), errors)

    def delete_document(self, document_id: str) -> dict[str, bool | str]:
        result: dict[str, bool | str] = {"local": self.local.delete_document(document_id)}
        if self.remote is not None:
            try:
                result["remote"] = self.remote.delete_document(document_id)
            except Exception as exc:
                result["remote_error"] = f"{type(exc).__name__}: {exc}"
        return result

    def search(self, query: str, *, limit: int = 5) -> list[SearchResult]:
        local_results = self.local.search(query, limit=limit)
        if self.remote is None:
            return local_results
        try:
            remote_results = self.remote.search(query, limit=limit)
        except Exception:
            return local_results
        merged = {
            (item.document_id, item.chunk_id): item for item in local_results
        }
        for item in remote_results:
            identity = (item.document_id, item.chunk_id)
            current = merged.get(identity)
            if current is None or item.score > current.score:
                merged[identity] = item
        return order_search_results(list(merged.values()))[:limit]
