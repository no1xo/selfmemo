"""Stable, provider-neutral data contracts."""
from __future__ import annotations
from dataclasses import dataclass, field
from datetime import datetime, timezone
import math
from typing import Any

@dataclass(frozen=True, slots=True)
class Document:
    id: str
    text: str
    metadata: dict[str, Any] = field(default_factory=dict)
    def __post_init__(self) -> None:
        if not self.id or not self.id.strip(): raise ValueError("document id must not be empty")
        if not isinstance(self.text, str) or not self.text.strip(): raise ValueError("document text must not be empty")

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

@dataclass(frozen=True, slots=True)
class EmbeddingSpace:
    """Identity of an embedding coordinate system; dimensions are part of its namespace."""
    provider: str
    model: str
    version: str
    dimensions: int
    def __post_init__(self) -> None:
        if not all(value and value.strip() for value in (self.provider, self.model, self.version)):
            raise ValueError("embedding provider, model, and version must not be empty")
        if self.dimensions <= 0: raise ValueError("embedding dimensions must be positive")

@dataclass(frozen=True, slots=True)
class VectorRecord:
    document_id: str
    chunk_id: str
    space: EmbeddingSpace
    values: tuple[float, ...]
    metadata: dict[str, Any] = field(default_factory=dict)
    text: str = ""
    def __post_init__(self) -> None:
        if len(self.values) != self.space.dimensions:
            raise ValueError("vector length does not match embedding space dimensions")
        if not all(math.isfinite(float(value)) for value in self.values):
            raise ValueError("vector values must be finite numbers")
        if not any(float(value) != 0.0 for value in self.values):
            raise ValueError("zero vectors cannot be indexed")

def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()

from typing import ClassVar

@dataclass(frozen=True, slots=True)
class MemoryRecord:
    """A durable memory with explicit type, salience, confidence, and lifecycle timestamps."""
    TYPES: ClassVar[frozenset[str]] = frozenset({"episodic", "semantic", "procedural"})
    id: str
    content: str
    memory_type: str
    metadata: dict[str, Any] = field(default_factory=dict)
    importance: float = 0.5
    confidence: float = 1.0
    created_at: str = field(default_factory=utc_now_iso)
    updated_at: str = field(default_factory=utc_now_iso)
    last_accessed_at: str | None = None
    access_count: int = 0
    expires_at: str | None = None

    def __post_init__(self) -> None:
        if not self.id or not self.id.strip(): raise ValueError("memory id must not be empty")
        if not isinstance(self.content, str) or not self.content.strip(): raise ValueError("memory content must not be empty")
        if self.memory_type not in self.TYPES: raise ValueError(f"memory_type must be one of {sorted(self.TYPES)}")
        if not 0.0 <= self.importance <= 1.0: raise ValueError("importance must be between 0 and 1")
        if not 0.0 <= self.confidence <= 1.0: raise ValueError("confidence must be between 0 and 1")
        if self.access_count < 0: raise ValueError("access_count must not be negative")
        for field_name in ("created_at", "updated_at", "last_accessed_at", "expires_at"):
            value = getattr(self, field_name)
            if value is None: continue
            try:
                parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
            except (AttributeError, ValueError) as exc:
                raise ValueError(f"{field_name} must be a valid ISO-8601 timestamp") from exc
            if parsed.tzinfo is None: raise ValueError(f"{field_name} must include a timezone")
            object.__setattr__(self, field_name, parsed.astimezone(timezone.utc).isoformat())

@dataclass(frozen=True, slots=True)
class MemoryRecall:
    memory: MemoryRecord
    score: float
    lexical_score: float


@dataclass(frozen=True, slots=True)
class ConsistencyReport:
    """Snapshot of vector-index consistency, including optional repair verification."""
    space: EmbeddingSpace
    documents_checked: int
    chunks_checked: int
    vectors_checked: int
    missing_vectors: tuple[str, ...] = ()
    orphan_vectors: tuple[str, ...] = ()
    stale_vectors: tuple[str, ...] = ()
    corrupt_vectors: tuple[str, ...] = ()
    pending_sync: int = 0
    repaired_documents: tuple[str, ...] = ()
    repair_errors: dict[str, str] = field(default_factory=dict)
    remaining_missing_vectors: tuple[str, ...] = ()
    remaining_orphan_vectors: tuple[str, ...] = ()
    remaining_stale_vectors: tuple[str, ...] = ()
    remaining_corrupt_vectors: tuple[str, ...] = ()
    repair_requested: bool = False
    # Unambiguous document-scoped identities; legacy chunk-ID fields above
    # remain available for compatibility and may contain repeated IDs.
    missing_vector_identities: tuple[tuple[str, str], ...] = ()
    orphan_vector_identities: tuple[tuple[str, str], ...] = ()
    stale_vector_identities: tuple[tuple[str, str], ...] = ()
    corrupt_vector_identities: tuple[tuple[str, str], ...] = ()
    remaining_missing_vector_identities: tuple[tuple[str, str], ...] = ()
    remaining_orphan_vector_identities: tuple[tuple[str, str], ...] = ()
    remaining_stale_vector_identities: tuple[tuple[str, str], ...] = ()
    remaining_corrupt_vector_identities: tuple[tuple[str, str], ...] = ()

    @property
    def is_consistent(self) -> bool:
        return not any((self.pending_sync, self.repair_errors,
                        self.remaining_missing_vectors, self.remaining_orphan_vectors,
                        self.remaining_stale_vectors, self.remaining_corrupt_vectors))


@dataclass(frozen=True, slots=True)
class EmbeddingMigrationReport:
    """Result of copying the authoritative local corpus into a target embedding space."""
    source_space: EmbeddingSpace
    target_space: EmbeddingSpace
    documents_total: int
    chunks_total: int
    documents_migrated: tuple[str, ...] = ()
    errors: dict[str, str] = field(default_factory=dict)
    verification: ConsistencyReport | None = None
    dry_run: bool = True
    cutover: bool = False

    @property
    def successful(self) -> bool:
        return (not self.errors and self.verification is not None
                and self.verification.is_consistent and not self.dry_run)
