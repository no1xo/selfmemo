"""Deterministic fake providers for dependency-free contract tests and examples."""
from __future__ import annotations

from .media import ExtractedArtifact, ProcessingResult, Provenance
from .processing import DocumentProcessRequest, OCRRequest
from .runtime import (
    GenerationRequest, GenerationResponse, MultimodalRequest, MultimodalResponse,
)


class FakeGenerationProvider:
    def __init__(self, text: str = "fake response", *, model: str = "fake-model") -> None:
        self.text = text
        self.model = model

    def generate(self, request: GenerationRequest) -> GenerationResponse:
        if not isinstance(request, GenerationRequest):
            raise TypeError("request must be a GenerationRequest")
        return GenerationResponse(
            text=self.text, provider="fake", model=self.model,
            finish_reason="stop", usage={"prompt_tokens": 0, "completion_tokens": 0},
        )


class FakeMultimodalProvider:
    def __init__(self, artifacts: tuple[ExtractedArtifact, ...] = (), *,
                 model: str = "fake-multimodal") -> None:
        self.artifacts = tuple(artifacts)
        self.model = model

    def analyze(self, request: MultimodalRequest) -> MultimodalResponse:
        if not isinstance(request, MultimodalRequest):
            raise TypeError("request must be a MultimodalRequest")
        allowed = {item.id for item in request.media}
        if any(item.media_id not in allowed for item in self.artifacts):
            raise ValueError("fake artifacts must reference media included in the request")
        return MultimodalResponse(self.artifacts, "fake", self.model)


class FakeOCRProvider:
    def __init__(self, text: str = "", *, provider_version: str = "1") -> None:
        self.text = text
        self.provider_version = provider_version

    def extract(self, request: OCRRequest) -> ProcessingResult:
        if not isinstance(request, OCRRequest):
            raise TypeError("request must be an OCRRequest")
        media = request.media
        artifact = ExtractedArtifact(
            id=f"{media.id}:ocr",
            media_id=media.id,
            modality="text",
            artifact_type="ocr_text",
            content=self.text,
            provenance=Provenance(
                provider="fake-ocr", operation="extract", provider_version=self.provider_version,
                source_media_id=media.id,
                parameters={"languages": list(request.languages), "pages": list(request.page_numbers)},
            ),
        )
        return ProcessingResult("succeeded", (artifact,))


class FakeDocumentProcessor:
    def __init__(self, text: str = "", *, provider_version: str = "1") -> None:
        self.text = text
        self.provider_version = provider_version

    def process(self, request: DocumentProcessRequest) -> ProcessingResult:
        if not isinstance(request, DocumentProcessRequest):
            raise TypeError("request must be a DocumentProcessRequest")
        media = request.media
        artifact = ExtractedArtifact(
            id=f"{media.id}:document-text",
            media_id=media.id,
            modality="document",
            artifact_type="document_text",
            content=self.text,
            provenance=Provenance(
                provider="fake-document", operation="process",
                provider_version=self.provider_version, source_media_id=media.id,
                parameters=dict(request.options),
            ),
        )
        return ProcessingResult("succeeded", (artifact,))
