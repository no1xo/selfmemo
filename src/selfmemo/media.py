"""Provider-neutral media and extracted-artifact data contracts."""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
import math
from typing import Any, Mapping


def _non_empty(value: str, name: str) -> None:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} must be a non-empty string")


def _optional_positive(value: int | None, name: str) -> None:
    if value is not None and (isinstance(value, bool) or not isinstance(value, int) or value <= 0):
        raise ValueError(f"{name} must be a positive integer when supplied")


@dataclass(frozen=True, slots=True)
class MediaReference:
    """Stable reference to an original media object; uri is opaque to the core."""
    id: str
    uri: str
    media_type: str
    checksum_sha256: str | None = None
    size_bytes: int | None = None
    technical_metadata: MediaMetadata | None = None
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        for name in ("id", "uri", "media_type"):
            _non_empty(getattr(self, name), name)
        if self.checksum_sha256 is not None:
            digest = self.checksum_sha256.lower()
            if len(digest) != 64 or any(c not in "0123456789abcdef" for c in digest):
                raise ValueError("checksum_sha256 must be a 64-character hexadecimal SHA-256 digest")
            object.__setattr__(self, "checksum_sha256", digest)
        if self.size_bytes is not None and (
            isinstance(self.size_bytes, bool) or not isinstance(self.size_bytes, int) or self.size_bytes < 0
        ):
            raise ValueError("size_bytes must be a non-negative integer")
        if self.technical_metadata is not None and not isinstance(self.technical_metadata, MediaMetadata):
            raise TypeError("technical_metadata must be MediaMetadata when supplied")
        object.__setattr__(self, "metadata", dict(self.metadata))


@dataclass(frozen=True, slots=True)
class MediaMetadata:
    """Optional technical properties; unknown values remain None rather than guessed."""
    width: int | None = None
    height: int | None = None
    duration_ms: int | None = None
    page_count: int | None = None
    frame_rate: float | None = None
    codec: str | None = None
    attributes: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        for name in ("width", "height", "page_count"):
            _optional_positive(getattr(self, name), name)
        if self.duration_ms is not None and (
            isinstance(self.duration_ms, bool) or not isinstance(self.duration_ms, int) or self.duration_ms < 0
        ):
            raise ValueError("duration_ms must be a non-negative integer")
        if self.frame_rate is not None and (
            isinstance(self.frame_rate, bool) or not isinstance(self.frame_rate, (int, float))
            or not math.isfinite(self.frame_rate) or self.frame_rate <= 0
        ):
            raise ValueError("frame_rate must be finite and positive")
        if self.codec is not None:
            _non_empty(self.codec, "codec")
        object.__setattr__(self, "attributes", dict(self.attributes))


@dataclass(frozen=True, slots=True)
class ArtifactSegment:
    """A text span anchored to a page, image region, or media timeline."""
    text: str
    ordinal: int
    page_number: int | None = None
    bbox: tuple[float, float, float, float] | None = None
    coordinate_space: str | None = None
    start_ms: int | None = None
    end_ms: int | None = None
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not isinstance(self.text, str):
            raise ValueError("segment text must be a string")
        if isinstance(self.ordinal, bool) or not isinstance(self.ordinal, int) or self.ordinal < 0:
            raise ValueError("ordinal must be a non-negative integer")
        _optional_positive(self.page_number, "page_number")
        if self.bbox is not None:
            if len(self.bbox) != 4 or any(not math.isfinite(float(v)) for v in self.bbox):
                raise ValueError("bbox must contain four finite coordinates")
            x0, y0, x1, y1 = (float(v) for v in self.bbox)
            if x1 < x0 or y1 < y0:
                raise ValueError("bbox coordinates must be ordered as x0,y0,x1,y1")
            object.__setattr__(self, "bbox", (x0, y0, x1, y1))
            if self.coordinate_space is None:
                raise ValueError("coordinate_space is required when bbox is supplied")
        if self.coordinate_space is not None:
            _non_empty(self.coordinate_space, "coordinate_space")
        for name in ("start_ms", "end_ms"):
            value = getattr(self, name)
            if value is not None and (isinstance(value, bool) or not isinstance(value, int) or value < 0):
                raise ValueError(f"{name} must be a non-negative integer")
        if self.start_ms is not None and self.end_ms is not None and self.end_ms < self.start_ms:
            raise ValueError("end_ms must be greater than or equal to start_ms")
        object.__setattr__(self, "metadata", dict(self.metadata))


@dataclass(frozen=True, slots=True)
class Provenance:
    """Records which engine produced an artifact and from which original media."""
    provider: str
    operation: str
    source_media_id: str
    provider_version: str | None = None
    created_at: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    parameters: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        for name in ("provider", "operation", "source_media_id"):
            _non_empty(getattr(self, name), name)
        if self.provider_version is not None:
            _non_empty(self.provider_version, "provider_version")
        try:
            parsed = datetime.fromisoformat(self.created_at.replace("Z", "+00:00"))
        except (AttributeError, ValueError) as exc:
            raise ValueError("created_at must be a valid ISO-8601 timestamp") from exc
        if parsed.tzinfo is None:
            raise ValueError("created_at must include a timezone")
        object.__setattr__(self, "created_at", parsed.astimezone(timezone.utc).isoformat())
        object.__setattr__(self, "parameters", dict(self.parameters))


@dataclass(frozen=True, slots=True)
class ExtractedArtifact:
    """A derived result. OCR, transcription, parsing, and model interpretation stay distinct."""
    id: str
    media_id: str
    modality: str
    artifact_type: str
    content: str
    provenance: Provenance
    segments: tuple[ArtifactSegment, ...] = ()
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        for name in ("id", "media_id", "modality", "artifact_type"):
            _non_empty(getattr(self, name), name)
        if not isinstance(self.content, str):
            raise ValueError("content must be a string")
        if self.provenance.source_media_id != self.media_id:
            raise ValueError("artifact provenance must reference the same source media")
        if any(not isinstance(item, ArtifactSegment) for item in self.segments):
            raise TypeError("segments must contain ArtifactSegment instances")
        object.__setattr__(self, "segments", tuple(self.segments))
        object.__setattr__(self, "metadata", dict(self.metadata))


@dataclass(frozen=True, slots=True)
class ProcessingResult:
    status: str
    artifacts: tuple[ExtractedArtifact, ...] = ()
    warnings: tuple[str, ...] = ()
    error: str | None = None

    def __post_init__(self) -> None:
        if self.status not in {"succeeded", "partial", "failed"}:
            raise ValueError("status must be succeeded, partial, or failed")
        if self.status == "failed" and not self.error:
            raise ValueError("failed processing results require an error")
        if self.status == "succeeded" and self.error is not None:
            raise ValueError("successful processing results cannot contain an error")
        object.__setattr__(self, "artifacts", tuple(self.artifacts))
        object.__setattr__(self, "warnings", tuple(self.warnings))
