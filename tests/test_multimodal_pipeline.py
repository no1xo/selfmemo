import unittest

from selfmemo import (
    FakeDocumentProcessor,
    FakeOCRProvider,
    MediaPipeline,
    MediaPipelineRequest,
    MediaReference,
    ProcessingResult,
)


class BrokenOCR:
    def extract(self, request):
        raise RuntimeError("engine unavailable")


class WrongSourceOCR:
    def extract(self, request):
        return ProcessingResult("succeeded")


class MediaPipelineTests(unittest.TestCase):
    def setUp(self):
        self.media = MediaReference("source-1", "file:///tmp/source.pdf", "application/pdf")

    def test_runs_document_and_ocr_and_preserves_both_artifacts(self):
        pipeline = MediaPipeline(
            document_processor=FakeDocumentProcessor("parsed"),
            ocr_provider=FakeOCRProvider("recognized"),
        )
        result = pipeline.process(MediaPipelineRequest(
            self.media, document_processing=True, ocr=True,
            languages=("eng",), page_numbers=(1,),
        ))
        self.assertEqual(result.status, "succeeded")
        self.assertEqual([item.artifact_type for item in result.artifacts],
                         ["document_text", "ocr_text"])
        self.assertTrue(all(item.media_id == self.media.id for item in result.artifacts))

    def test_runs_only_explicitly_selected_stage(self):
        result = MediaPipeline(ocr_provider=FakeOCRProvider("text")).process(
            MediaPipelineRequest(self.media, ocr=True)
        )
        self.assertEqual(result.status, "succeeded")
        self.assertEqual(len(result.artifacts), 1)
        self.assertEqual(result.artifacts[0].artifact_type, "ocr_text")

    def test_one_provider_failure_preserves_successful_stage(self):
        pipeline = MediaPipeline(
            document_processor=FakeDocumentProcessor("parsed"),
            ocr_provider=BrokenOCR(),
        )
        result = pipeline.process(MediaPipelineRequest(
            self.media, document_processing=True, ocr=True
        ))
        self.assertEqual(result.status, "partial")
        self.assertEqual(len(result.artifacts), 1)
        self.assertTrue(any("engine unavailable" in warning for warning in result.warnings))

    def test_all_provider_failures_return_failed_result(self):
        pipeline = MediaPipeline(ocr_provider=BrokenOCR())
        result = pipeline.process(MediaPipelineRequest(self.media, ocr=True))
        self.assertEqual(result.status, "failed")
        self.assertIn("engine unavailable", result.error)

    def test_missing_provider_is_configuration_error(self):
        with self.assertRaisesRegex(ValueError, "no OCRProvider"):
            MediaPipeline().process(MediaPipelineRequest(self.media, ocr=True))

    def test_invalid_provider_result_is_reported_as_stage_failure(self):
        result = MediaPipeline(ocr_provider=WrongSourceOCR()).process(
            MediaPipelineRequest(self.media, ocr=True)
        )
        self.assertEqual(result.status, "failed")
        self.assertIn("ProcessingResult", result.error)

    def test_request_requires_at_least_one_stage(self):
        with self.assertRaisesRegex(ValueError, "at least one"):
            MediaPipelineRequest(self.media)

    def test_request_rejects_invalid_page_numbers(self):
        with self.assertRaisesRegex(ValueError, "positive integers"):
            MediaPipelineRequest(self.media, ocr=True, page_numbers=(0,))


if __name__ == "__main__":
    unittest.main()
