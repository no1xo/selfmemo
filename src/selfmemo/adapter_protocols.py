"""Protocol bridges that expose common adapters as existing provider contracts."""
from __future__ import annotations

from .adapter import ProviderAdapterBase, ProviderExecutionPolicy
from .media import ProcessingResult
from .processing import DocumentProcessRequest, OCRRequest
from .providers import ProviderDescriptor
from .runtime import MultimodalRequest, MultimodalResponse


class _ProtocolBridge(ProviderAdapterBase):
    """Validate the declared operation before exposing a protocol method."""

    required_capability = ""

    def __init__(self, descriptor: ProviderDescriptor, *, execution_policy: ProviderExecutionPolicy | None = None) -> None:
        super().__init__(descriptor, execution_policy=execution_policy)
        declared = {item.name for item in descriptor.capabilities}
        if self.required_capability not in declared:
            raise ValueError(
                f"provider descriptor must declare capability: {self.required_capability}"
            )


class OCRProviderAdapter(_ProtocolBridge):
    """Adapt ProviderAdapterBase to the OCRProvider.extract contract."""

    required_capability = "ocr.extract"

    def extract(self, request: OCRRequest) -> ProcessingResult:
        if not isinstance(request, OCRRequest):
            raise TypeError("request must be an OCRRequest")
        result = self.execute(self.required_capability, request)
        if not isinstance(result, ProcessingResult):
            raise TypeError("OCR adapter backend must return ProcessingResult")
        if any(item.media_id != request.media.id for item in result.artifacts):
            raise ValueError("OCR adapter returned an artifact for a different media source")
        return result


class DocumentProcessorAdapter(_ProtocolBridge):
    """Adapt ProviderAdapterBase to the DocumentProcessor.process contract."""

    required_capability = "document.process"

    def process(self, request: DocumentProcessRequest) -> ProcessingResult:
        if not isinstance(request, DocumentProcessRequest):
            raise TypeError("request must be a DocumentProcessRequest")
        result = self.execute(self.required_capability, request)
        if not isinstance(result, ProcessingResult):
            raise TypeError("document adapter backend must return ProcessingResult")
        if any(item.media_id != request.media.id for item in result.artifacts):
            raise ValueError("document adapter returned an artifact for a different media source")
        return result


class MultimodalProviderAdapter(_ProtocolBridge):
    """Adapt ProviderAdapterBase to the MultimodalProvider.analyze contract."""

    required_capability = "multimodal.analyze"

    def analyze(self, request: MultimodalRequest) -> MultimodalResponse:
        if not isinstance(request, MultimodalRequest):
            raise TypeError("request must be a MultimodalRequest")
        result = self.execute(self.required_capability, request)
        if not isinstance(result, MultimodalResponse):
            raise TypeError("multimodal adapter backend must return MultimodalResponse")
        allowed_media_ids = {item.id for item in request.media}
        if any(item.media_id not in allowed_media_ids for item in result.artifacts):
            raise ValueError("multimodal adapter returned an artifact for media outside the request")
        return result
