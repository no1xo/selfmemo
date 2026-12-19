import unittest

from selfmemo import (
    ArtifactSegment, DocumentProcessRequest, ExtractedArtifact, FakeDocumentProcessor,
    FakeGenerationProvider, FakeMultimodalProvider, FakeOCRProvider, GenerationConfig,
    GenerationError, GenerationRequest, MediaMetadata, MediaReference, MultimodalRequest,
    OCRRequest, ProcessingResult, Provenance,
)


class MultimodalContractTests(unittest.TestCase):
    def setUp(self):
        self.image = MediaReference(
            "image-1", "file:///tmp/image.png", "image/png",
            checksum_sha256="a" * 64, size_bytes=123,
        )

    def test_media_reference_validation_and_normalization(self):
        self.assertEqual(self.image.checksum_sha256, "a" * 64)
        typed = MediaReference(
            "typed", "file:///tmp/typed.mp4", "video/mp4",
            technical_metadata=MediaMetadata(duration_ms=1500, frame_rate=24.0),
        )
        self.assertEqual(typed.technical_metadata.duration_ms, 1500)
        with self.assertRaises(TypeError):
            MediaReference("bad", "file:///bad", "image/png", technical_metadata={})
        with self.assertRaises(ValueError):
            MediaReference("x", "file:///x", "image/png", checksum_sha256="bad")
        with self.assertRaises(ValueError):
            MediaReference("x", "", "image/png")

    def test_media_metadata_validation(self):
        self.assertEqual(MediaMetadata(width=100, height=200, page_count=2).width, 100)
        with self.assertRaises(ValueError):
            MediaMetadata(frame_rate=0)

    def test_artifact_segment_page_bbox_and_timestamps(self):
        segment = ArtifactSegment(
            "hello", 0, page_number=1, bbox=(1, 2, 30, 40),
            coordinate_space="pixel", start_ms=10, end_ms=20,
        )
        self.assertEqual(segment.bbox, (1.0, 2.0, 30.0, 40.0))
        with self.assertRaises(ValueError):
            ArtifactSegment("bad", 0, bbox=(5, 0, 1, 2), coordinate_space="pixel")
        with self.assertRaises(ValueError):
            ArtifactSegment("bad", 0, start_ms=20, end_ms=10)

    def test_provenance_requires_timezone_and_media_identity(self):
        with self.assertRaises(ValueError):
            Provenance("ocr", "extract", "m", created_at="2026-01-01T00:00:00")
        with self.assertRaises(ValueError):
            ExtractedArtifact("a", "m1", "text", "ocr_text", "x",
                              Provenance("ocr", "extract", "m2"))

    def test_ocr_output_preserves_source_and_engine_provenance(self):
        result = FakeOCRProvider("recognized text").extract(
            OCRRequest(self.image, languages=("eng", "tur"), page_numbers=(1,))
        )
        self.assertEqual(result.status, "succeeded")
        artifact = result.artifacts[0]
        self.assertEqual(artifact.media_id, self.image.id)
        self.assertEqual(artifact.artifact_type, "ocr_text")
        self.assertEqual(artifact.provenance.provider, "fake-ocr")
        self.assertEqual(artifact.provenance.parameters["languages"], ["eng", "tur"])

    def test_document_processing_contract(self):
        pdf = MediaReference("pdf-1", "file:///tmp/a.pdf", "application/pdf")
        result = FakeDocumentProcessor("page one").process(
            DocumentProcessRequest(pdf, options={"layout": True})
        )
        self.assertEqual(result.artifacts[0].modality, "document")
        self.assertEqual(result.artifacts[0].media_id, "pdf-1")

    def test_generation_contract(self):
        provider = FakeGenerationProvider("ready")
        response = provider.generate(GenerationRequest("hello", GenerationConfig(max_tokens=12)))
        self.assertEqual(response.text, "ready")
        self.assertEqual(response.provider, "fake")
        with self.assertRaises(ValueError):
            GenerationConfig(top_p=0)
        with self.assertRaises(ValueError):
            GenerationRequest(" ")

    def test_multimodal_provider_checks_artifact_source(self):
        artifact = ExtractedArtifact(
            "a1", self.image.id, "image", "vision_description", "a chart",
            Provenance("fake", "analyze", self.image.id),
        )
        response = FakeMultimodalProvider((artifact,)).analyze(
            MultimodalRequest((self.image,), prompt="describe")
        )
        self.assertEqual(response.artifacts, (artifact,))
        with self.assertRaises(ValueError):
            FakeMultimodalProvider((artifact,)).analyze(
                MultimodalRequest((MediaReference("other", "file:///other", "image/png"),))
            )

    def test_processing_result_state_invariants(self):
        with self.assertRaises(ValueError):
            ProcessingResult("failed")
        with self.assertRaises(ValueError):
            ProcessingResult("succeeded", error="unexpected")
        self.assertEqual(ProcessingResult("partial", warnings=("one page failed",)).status, "partial")

    def test_ocr_request_validation(self):
        with self.assertRaises(ValueError):
            OCRRequest(self.image, page_numbers=(0,))
        with self.assertRaises(ValueError):
            OCRRequest(self.image, languages=("",))

    def test_generation_error_is_normalized(self):
        error = GenerationError("timeout", provider="local", code="timeout", retryable=True)
        self.assertEqual(error.provider, "local")
        self.assertTrue(error.retryable)


if __name__ == "__main__":
    unittest.main()
