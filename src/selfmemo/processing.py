"""Document and OCR processing contracts, independent of concrete engines."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Mapping, Protocol

from .media import MediaReference, ProcessingResult


@dataclass(frozen=True, slots=True)
class OCRRequest:
    media: MediaReference
    languages: tuple[str, ...] = ()
    page_numbers: tuple[int, ...] = ()
    options: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not isinstance(self.media, MediaReference):
            raise TypeError("media must be a MediaReference")
        if any(not isinstance(item, str) or not item.strip() for item in self.languages):
            raise ValueError("languages must contain non-empty language codes")
        if any(isinstance(item, bool) or not isinstance(item, int) or item <= 0 for item in self.page_numbers):
            raise ValueError("page_numbers must contain positive integers")
        object.__setattr__(self, "languages", tuple(self.languages))
        object.__setattr__(self, "page_numbers", tuple(self.page_numbers))
        object.__setattr__(self, "options", dict(self.options))


class OCRProvider(Protocol):
    def extract(self, request: OCRRequest) -> ProcessingResult: ...


@dataclass(frozen=True, slots=True)
class DocumentProcessRequest:
    media: MediaReference
    options: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not isinstance(self.media, MediaReference):
            raise TypeError("media must be a MediaReference")
        object.__setattr__(self, "options", dict(self.options))


class DocumentProcessor(Protocol):
    def process(self, request: DocumentProcessRequest) -> ProcessingResult: ...
