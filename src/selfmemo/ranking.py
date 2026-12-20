"""Deterministic ordering for provider-returned vector search candidates."""
from __future__ import annotations

from .models import SearchResult


def order_search_results(results: list[SearchResult]) -> list[SearchResult]:
    """Order candidates by descending similarity, then ascending chunk ID.

    This stabilizes ties among candidates returned by a vector backend. It does
    not change which candidates the backend selected at a top-k cutoff.
    """
    return sorted(
        results,
        key=lambda result: (-result.score, result.chunk_id, result.document_id),
    )
