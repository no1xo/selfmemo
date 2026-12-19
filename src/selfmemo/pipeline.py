"""Deterministic orchestration for provider-neutral media extraction."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Mapping

from .media import MediaReference, ProcessingResult
from .processing import (
    DocumentProcessRequest,
    DocumentProcessor,
    OCRProvider,
    OCRRequest,
)


@dataclass(frozen=True, slots=True)
class MediaPipelineRequest:
    """Select extraction stages explicitly; the core never guesses from MIME types."""

    media: MediaReference
    document_processing: bool = False
    ocr: bool = False
    languages: tuple[str, ...] = ()
    page_numbers: tuple[int, ...] = ()
    document_options: Mapping[str, Any] = field(default_factory=dict)
    ocr_options: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not isinstance(self.media, MediaReference):
            raise TypeError("media must be a MediaReference")
        if type(self.document_processing) is not bool or type(self.ocr) is not bool:
            raise TypeError("processing stage selectors must be booleans")
        if not self.document_processing and not self.ocr:
            raise ValueError("at least one processing stage must be selected")
        if any(not isinstance(item, str) or not item.strip() for item in self.languages):
            raise ValueError("languages must contain non-empty language codes")
        if any(
            isinstance(item, bool) or not isinstance(item, int) or item <= 0
            for item in self.page_numbers
        ):
            raise ValueError("page_numbers must contain positive integers")
        if not isinstance(self.document_options, Mapping):
            raise TypeError("document_options must be a mapping")
        if not isinstance(self.ocr_options, Mapping):
            raise TypeError("ocr_options must be a mapping")
        object.__setattr__(self, "languages", tuple(self.languages))
        object.__setattr__(self, "page_numbers", tuple(self.page_numbers))
        object.__setattr__(self, "document_options", dict(self.document_options))
        object.__setattr__(self, "ocr_options", dict(self.ocr_options))


class MediaPipeline:
    """Run explicitly selected extraction providers and merge their results.

    Provider failures are isolated: a successful stage is retained when another
    stage fails. The pipeline performs no file I/O, decoding, model loading, or
    MIME-based dispatch.
    """

    def __init__(
        self,
        *,
        document_processor: DocumentProcessor | None = None,
        ocr_provider: OCRProvider | None = None,
    ) -> None:
        self.document_processor = document_processor
        self.ocr_provider = ocr_provider

    def process(self, request: MediaPipelineRequest) -> ProcessingResult:
        if not isinstance(request, MediaPipelineRequest):
            raise TypeError("request must be a MediaPipelineRequest")
        if request.document_processing and self.document_processor is None:
            raise ValueError("document processing was requested but no DocumentProcessor is configured")
        if request.ocr and self.ocr_provider is None:
            raise ValueError("OCR was requested but no OCRProvider is configured")

        stage_results: list[tuple[str, ProcessingResult]] = []
        if request.document_processing:
            stage_results.append((
                "document",
                self._run_document(request),
            ))
        if request.ocr:
            stage_results.append((
                "ocr",
                self._run_ocr(request),
            ))
        return self._merge(request.media.id, stage_results)

    def _run_document(self, request: MediaPipelineRequest) -> ProcessingResult:
        try:
            result = self.document_processor.process(  # type: ignore[union-attr]
                DocumentProcessRequest(request.media, request.document_options)
            )
            return self._validate_result(result, request.media.id, "document")
        except Exception as exc:
            return ProcessingResult(
                status="failed",
                error=f"document provider failed: {type(exc).__name__}: {exc}",
            )

    def _run_ocr(self, request: MediaPipelineRequest) -> ProcessingResult:
        try:
            result = self.ocr_provider.extract(  # type: ignore[union-attr]
                OCRRequest(
                    request.media,
                    languages=request.languages,
                    page_numbers=request.page_numbers,
                    options=request.ocr_options,
                )
            )
            return self._validate_result(result, request.media.id, "OCR")
        except Exception as exc:
            return ProcessingResult(
                status="failed",
                error=f"OCR provider failed: {type(exc).__name__}: {exc}",
            )

    @staticmethod
    def _validate_result(
        result: ProcessingResult, media_id: str, stage: str
    ) -> ProcessingResult:
        if not isinstance(result, ProcessingResult):
            raise TypeError(f"{stage} provider must return ProcessingResult")
        if any(artifact.media_id != media_id for artifact in result.artifacts):
            raise ValueError(f"{stage} provider returned an artifact for a different media source")
        return result

    @staticmethod
    def _merge(
        media_id: str, stage_results: list[tuple[str, ProcessingResult]]
    ) -> ProcessingResult:
        del media_id  # Source identity is validated before results reach this method.
        artifacts = []
        warnings = []
        failures = []
        statuses = []
        for stage, result in stage_results:
            statuses.append(result.status)
            artifacts.extend(result.artifacts)
            warnings.extend(f"{stage}: {warning}" for warning in result.warnings)
            if result.status == "failed":
                failures.append(result.error or f"{stage} processing failed")
            elif result.status == "partial" and result.error:
                warnings.append(f"{stage}: {result.error}")

        if len(failures) == len(stage_results):
            return ProcessingResult(
                status="failed",
                artifacts=tuple(artifacts),
                warnings=tuple(warnings),
                error="; ".join(failures),
            )
        if failures or "partial" in statuses:
            warnings.extend(failures)
            return ProcessingResult(
                status="partial",
                artifacts=tuple(artifacts),
                warnings=tuple(warnings),
            )
        return ProcessingResult(
            status="succeeded",
            artifacts=tuple(artifacts),
            warnings=tuple(warnings),
        )
