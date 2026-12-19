import unittest

from selfmemo import (
    ArtifactSegment,
    DocumentProcessRequest,
    DocumentProcessorAdapter,
    ExtractedArtifact,
    MediaReference,
    MultimodalProviderAdapter,
    MediaPipeline,
    MediaPipelineRequest,
    MultimodalRequest,
    MultimodalResponse,
    OCRProviderAdapter,
    OCRRequest,
    ProcessingResult,
    ProviderCapability,
    ProviderDescriptor,
    Provenance,
)


def descriptor(*capabilities):
    return ProviderDescriptor(
        "bridge.test", "Bridge Test", "1",
        tuple(ProviderCapability(item) for item in capabilities),
    )


def artifact(media_id, *, kind="ocr_text"):
    return ExtractedArtifact(
        id=f"{media_id}:{kind}",
        media_id=media_id,
        modality="text",
        artifact_type=kind,
        content="recognized",
        provenance=Provenance(
            provider="bridge.test",
            operation=kind,
            provider_version="1",
            source_media_id=media_id,
        ),
        segments=(ArtifactSegment("recognized", 0),),
    )


class Backend:
    def __init__(self, result):
        self.result = result
        self.calls = []

    def invoke(self, operation, request, *, timeout_seconds):
        self.calls.append((operation, request, timeout_seconds))
        return self.result


class OCRBridge(OCRProviderAdapter):
    def __init__(self, backend, **kwargs):
        super().__init__(descriptor("ocr.extract"), **kwargs)
        self.backend = backend

    def _invoke(self, operation, request, *, timeout_seconds):
        return self.backend.invoke(operation, request, timeout_seconds=timeout_seconds)


class DocumentBridge(DocumentProcessorAdapter):
    def __init__(self, backend, **kwargs):
        super().__init__(descriptor("document.process"), **kwargs)
        self.backend = backend

    def _invoke(self, operation, request, *, timeout_seconds):
        return self.backend.invoke(operation, request, timeout_seconds=timeout_seconds)


class MultimodalBridge(MultimodalProviderAdapter):
    def __init__(self, backend, **kwargs):
        super().__init__(descriptor("multimodal.analyze"), **kwargs)
        self.backend = backend

    def _invoke(self, operation, request, *, timeout_seconds):
        return self.backend.invoke(operation, request, timeout_seconds=timeout_seconds)


class ProviderProtocolBridgeTests(unittest.TestCase):
    def setUp(self):
        self.media = MediaReference("m-1", "file:///tmp/m-1.png", "image/png")

    def test_bridge_requires_matching_declared_capability(self):
        with self.assertRaisesRegex(ValueError, "ocr.extract"):
            class InvalidOCRBridge(OCRProviderAdapter):
                def _invoke(self, operation, request, *, timeout_seconds):
                    return ProcessingResult("succeeded")

            InvalidOCRBridge(
                descriptor("document.process")
            )

    def test_ocr_adapter_implements_ocr_provider_contract(self):
        expected = ProcessingResult("succeeded", (artifact("m-1"),))
        backend = Backend(expected)
        adapter = OCRBridge(backend)
        self.assertIsInstance(adapter, OCRProviderAdapter)
        self.assertEqual(adapter.extract(OCRRequest(self.media)), expected)
        self.assertEqual(backend.calls[0][0], "ocr.extract")

    def test_ocr_adapter_integrates_with_media_pipeline(self):
        expected = ProcessingResult("succeeded", (artifact("m-1"),))
        adapter = OCRBridge(Backend(expected))
        pipeline = MediaPipeline(ocr_provider=adapter)
        result = pipeline.process(MediaPipelineRequest(self.media, ocr=True))
        self.assertEqual(result, expected)

    def test_document_adapter_integrates_with_media_pipeline(self):
        expected = ProcessingResult("succeeded", (artifact("m-1", kind="document_text"),))
        adapter = DocumentBridge(Backend(expected))
        pipeline = MediaPipeline(document_processor=adapter)
        result = pipeline.process(
            MediaPipelineRequest(self.media, document_processing=True)
        )
        self.assertEqual(result, expected)

    def test_ocr_adapter_rejects_wrong_request(self):
        adapter = OCRBridge(Backend(ProcessingResult("succeeded")))
        with self.assertRaises(TypeError):
            adapter.extract(object())

    def test_ocr_adapter_rejects_wrong_result_type(self):
        adapter = OCRBridge(Backend({"not": "a result"}))
        with self.assertRaises(TypeError):
            adapter.extract(OCRRequest(self.media))

    def test_ocr_adapter_rejects_foreign_source_artifact(self):
        adapter = OCRBridge(Backend(ProcessingResult("succeeded", (artifact("other"),))))
        with self.assertRaises(ValueError):
            adapter.extract(OCRRequest(self.media))

    def test_document_adapter_implements_document_processor_contract(self):
        expected = ProcessingResult("succeeded", (artifact("m-1", kind="document_text"),))
        backend = Backend(expected)
        adapter = DocumentBridge(backend)
        self.assertIsInstance(adapter, DocumentProcessorAdapter)
        self.assertEqual(adapter.process(DocumentProcessRequest(self.media)), expected)
        self.assertEqual(backend.calls[0][0], "document.process")

    def test_document_adapter_rejects_wrong_request(self):
        adapter = DocumentBridge(Backend(ProcessingResult("succeeded")))
        with self.assertRaises(TypeError):
            adapter.process(object())

    def test_document_adapter_rejects_wrong_result_type(self):
        adapter = DocumentBridge(Backend(None))
        with self.assertRaises(TypeError):
            adapter.process(DocumentProcessRequest(self.media))

    def test_document_adapter_rejects_foreign_source_artifact(self):
        adapter = DocumentBridge(Backend(ProcessingResult("succeeded", (artifact("foreign"),))))
        with self.assertRaises(ValueError):
            adapter.process(DocumentProcessRequest(self.media))

    def test_multimodal_adapter_implements_protocol(self):
        expected = MultimodalResponse(
            (artifact("m-1", kind="vision_description"),),
            provider="bridge.test",
            model="test-model",
        )
        backend = Backend(expected)
        adapter = MultimodalBridge(backend)
        self.assertIsInstance(adapter, MultimodalProviderAdapter)
        request = MultimodalRequest((self.media,), prompt="describe")
        self.assertEqual(adapter.analyze(request), expected)
        self.assertEqual(backend.calls[0][0], "multimodal.analyze")

    def test_multimodal_adapter_rejects_wrong_request(self):
        adapter = MultimodalBridge(Backend(None))
        with self.assertRaises(TypeError):
            adapter.analyze(object())

    def test_multimodal_adapter_rejects_wrong_result_type(self):
        adapter = MultimodalBridge(Backend(ProcessingResult("succeeded")))
        with self.assertRaises(TypeError):
            adapter.analyze(MultimodalRequest((self.media,)))

    def test_multimodal_adapter_rejects_artifact_outside_request(self):
        expected = MultimodalResponse(
            (artifact("unrequested", kind="vision_description"),),
            provider="bridge.test",
            model="test-model",
        )
        adapter = MultimodalBridge(Backend(expected))
        with self.assertRaises(ValueError):
            adapter.analyze(MultimodalRequest((self.media,)))

    def test_backend_errors_keep_normalized_adapter_error(self):
        class FailingOCR(OCRProviderAdapter):
            def __init__(self):
                super().__init__(descriptor("ocr.extract"))

            def _invoke(self, operation, request, *, timeout_seconds):
                raise TimeoutError("backend timeout")

        adapter = FailingOCR()
        from selfmemo import ProviderExecutionError
        with self.assertRaises(ProviderExecutionError) as caught:
            adapter.extract(OCRRequest(self.media))
        self.assertEqual(caught.exception.provider_id, "bridge.test")
        self.assertEqual(caught.exception.code, "timeout")
        self.assertEqual(caught.exception.operation, "ocr.extract")


if __name__ == "__main__":
    unittest.main()
