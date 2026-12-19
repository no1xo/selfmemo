"""Stable, provider-neutral data contracts."""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any


@dataclass(frozen=True, slots=True)
class Document:
    id: str
    text: str
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.id or not self.id.strip():
            raise ValueError("document id must not be empty")
        if not isinstance(self.text, str) or not self.text.strip():
            raise ValueError("document text must not be empty")


@dataclass(frozen=True, slots=True)
class Chunk:
    id: str
    document_id: str
    text: str
    ordinal: int
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class SearchResult:
    document_id: str
    chunk_id: str
    text: str
    score: float
    metadata: dict[str, Any] = field(default_factory=dict)
    source: str = "local"


@dataclass(frozen=True, slots=True)
class IngestReport:
    document_id: str
    chunk_count: int
    providers_succeeded: tuple[str, ...] = ("local",)
    provider_errors: dict[str, str] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class ExternalResult:
    document_id: str
    chunk_id: str
    text: str
    score: float
    metadata: dict[str, Any] = field(default_factory=dict)
    source: str = "external"


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()
