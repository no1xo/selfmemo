"""Protocol bridges that expose common adapters as existing provider contracts."""
from __future__ import annotations

from typing import Any

from .adapter import ProviderAdapterBase
from .media import ProcessingResult
from .processing import (
    DocumentProcessRequest,
    DocumentProcessor,
    OCRProvider,
    OCRRequest,
)
from .runtime import MultimodalProvider, MultimodalRequest, MultimodalResponse


class OCRProviderAdapter(ProviderAdapterBase):
    """Adapt ProviderAdapterBase to the OCRProvider.extract contract."""

    def extract(self, request: OCRRequest) -> ProcessingResult:
        if not isinstance(request, OCRRequest):
            raise TypeError("request must be an OCRRequest")
        result = self.execute("ocr.extract", request)
        if not isinstance(result, ProcessingResult):
            raise TypeError("OCR adapter backend must return ProcessingResult")
        if any(item.media_id != request.media.id for item in result.artifacts):
            raise ValueError("OCR adapter returned an artifact for a different media source")
        return result


class DocumentProcessorAdapter(ProviderAdapterBase):
    """Adapt ProviderAdapterBase to the DocumentProcessor.process contract."""

    def process(self, request: DocumentProcessRequest) -> ProcessingResult:
        if not isinstance(request, DocumentProcessRequest):
            raise TypeError("request must be a DocumentProcessRequest")
        result = self.execute("document.process", request)
        if not isinstance(result, ProcessingResult):
            raise TypeError("document adapter backend must return ProcessingResult")
        if any(item.media_id != request.media.id for item in result.artifacts):
            raise ValueError("document adapter returned an artifact for a different media source")
        return result


class MultimodalProviderAdapter(ProviderAdapterBase):
    """Adapt ProviderAdapterBase to the MultimodalProvider.analyze contract."""

    def analyze(self, request: MultimodalRequest) -> MultimodalResponse:
        if not isinstance(request, MultimodalRequest):
            raise TypeError("request must be a MultimodalRequest")
        result = self.execute("multimodal.analyze", request)
        if not isinstance(result, MultimodalResponse):
            raise TypeError("multimodal adapter backend must return MultimodalResponse")
        allowed_media_ids = {item.id for item in request.media}
        if any(item.media_id not in allowed_media_ids for item in result.artifacts):
            raise ValueError("multimodal adapter returned an artifact for media outside the request")
        return result
