"""Deterministic ordering for provider-returned vector search candidates."""
from __future__ import annotations

from .models import SearchResult


def order_search_results(results: list[SearchResult]) -> list[SearchResult]:
    """Order returned candidates by score, chunk ID, then document ID.

    This stabilizes ordering among candidates returned by a vector backend. It
    cannot change candidate membership when a backend resolves an equal-score
    tie at its own top-k cutoff.
    """
    return sorted(
        results,
        key=lambda result: (-result.score, result.chunk_id, result.document_id),
    )
