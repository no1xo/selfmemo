"""Normalize common external RAG result shapes without importing their SDKs."""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

from .models import SearchResult


def _read(value: object, *names: str, default: Any = None) -> Any:
    if isinstance(value, Mapping):
        for name in names:
            if name in value:
                return value[name]
    for name in names:
        if hasattr(value, name):
            return getattr(value, name)
    return default


def normalize_external_results(items: Sequence[object]) -> list[SearchResult]:
    """Accept LlamaIndex NodeWithScore and Haystack document-result shapes."""
    normalized: list[SearchResult] = []
    for index, item in enumerate(items):
        node = _read(item, "node", "document", default=item)
        metadata = _read(node, "metadata", "meta", default={}) or {}
        if not isinstance(metadata, Mapping):
            metadata = {}
        text = _read(node, "text", "page_content", "content", default=None)
        if text is None and hasattr(node, "get_content"):
            text = node.get_content()
        if text is None:
            text = _read(item, "text", "page_content", "content", default="")
        document_id = (
            _read(node, "ref_doc_id", "document_id", default=None)
            or metadata.get("document_id")
            or metadata.get("source")
            or _read(node, "id", "id_", default=None)
            or f"external-{index}"
        )
        chunk_id = (
            _read(node, "node_id", "id_", "id", default=None)
            or _read(item, "id", default=None)
            or f"{document_id}:{index}"
        )
        raw_score = _read(item, "score", "similarity", default=0.0)
        try:
            score = float(raw_score or 0.0)
        except (TypeError, ValueError):
            score = 0.0
        normalized.append(SearchResult(
            document_id=str(document_id),
            chunk_id=str(chunk_id),
            text=str(text),
            score=score,
            metadata=dict(metadata),
            source="external",
        ))
    return normalized
