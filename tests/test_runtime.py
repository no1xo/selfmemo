import unittest

from selfmemo.media import MediaReference
from selfmemo.runtime import (
    GenerationConfig, GenerationError, GenerationRequest, GenerationResponse,
    MultimodalRequest, MultimodalResponse,
)


class GenerationContractTests(unittest.TestCase):
    def test_config_rejects_non_numeric_and_unrepresentable_sampling_values(self):
        for field in ("temperature", "top_p"):
            with self.subTest(field=field):
                with self.assertRaises(TypeError):
                    GenerationConfig(**{field: "0.5"})
                with self.assertRaises(TypeError):
                    GenerationConfig(**{field: True})
                with self.assertRaises(ValueError):
                    GenerationConfig(**{field: 10 ** 10000})

    def test_config_requires_sequence_stop_and_mapping_extra(self):
        with self.assertRaisesRegex(TypeError, "stop must be a sequence"):
            GenerationConfig(stop="END")
        with self.assertRaisesRegex(TypeError, "extra must be a mapping"):
            GenerationConfig(extra=[("temperature", 0.2)])

    def test_request_requires_config_context_sequence_and_metadata_mapping(self):
        with self.assertRaisesRegex(TypeError, "config must be a GenerationConfig"):
            GenerationRequest("prompt", config={})
        with self.assertRaisesRegex(TypeError, "context must be a sequence"):
            GenerationRequest("prompt", context="not a context tuple")
        with self.assertRaisesRegex(TypeError, "metadata must be a mapping"):
            GenerationRequest("prompt", metadata=[("request_id", "x")])

    def test_request_copies_valid_context_and_metadata(self):
        context = ["retrieved evidence"]
        metadata = {"request_id": "x"}
        request = GenerationRequest("prompt", context=context, metadata=metadata)
        context.append("later mutation")
        metadata["request_id"] = "changed"
        self.assertEqual(request.context, ("retrieved evidence",))
        self.assertEqual(request.metadata, {"request_id": "x"})



class RuntimeResponseContractTests(unittest.TestCase):
    def test_generation_response_validates_provider_usage_and_metadata(self):
        for kwargs in (
            {"provider": 7},
            {"model": None},
            {"finish_reason": 3},
            {"usage": []},
            {"metadata": [("request_id", "x")]},
        ):
            with self.subTest(kwargs=kwargs):
                arguments = {"text": "answer", "provider": "provider", "model": "model", **kwargs}
                with self.assertRaises(TypeError):
                    GenerationResponse(**arguments)

        with self.assertRaises(ValueError):
            GenerationResponse("answer", "provider", "model", usage={"": 1})
        with self.assertRaises(ValueError):
            GenerationResponse("answer", "provider", "model", usage={"total_tokens": True})

    def test_generation_response_copies_valid_mappings(self):
        usage = {"total_tokens": 3}
        metadata = {"request_id": "x"}
        response = GenerationResponse("answer", "provider", "model", usage=usage, metadata=metadata)
        usage["total_tokens"] = 9
        metadata["request_id"] = "changed"
        self.assertEqual(response.usage, {"total_tokens": 3})
        self.assertEqual(response.metadata, {"request_id": "x"})

    def test_generation_error_validates_metadata_fields(self):
        for kwargs in (
            {"provider": 7},
            {"code": 2},
            {"retryable": 1},
        ):
            with self.subTest(kwargs=kwargs):
                arguments = {"provider": "provider", **kwargs}
                with self.assertRaises(TypeError):
                    GenerationError("failed", **arguments)

    def test_multimodal_request_validates_sequences_and_mappings(self):
        media = MediaReference("media-1", "file:///media", "image/png")
        with self.assertRaises(TypeError):
            MultimodalRequest(media="not-a-sequence-of-media")
        with self.assertRaises(TypeError):
            MultimodalRequest(media=(media,), tasks="ocr")
        with self.assertRaises(TypeError):
            MultimodalRequest(media=(media,), options=[("mode", "ocr")])
        request = MultimodalRequest(media=[media], tasks=["ocr"], options={"mode": "ocr"})
        self.assertEqual(request.media, (media,))
        self.assertEqual(request.tasks, ("ocr",))
        self.assertEqual(request.options, {"mode": "ocr"})

    def test_multimodal_response_validates_and_copies_envelope(self):
        with self.assertRaises(TypeError):
            MultimodalResponse((), provider=7, model="model")
        with self.assertRaises(TypeError):
            MultimodalResponse((), provider="provider", model="model", artifacts="bad")
        with self.assertRaises(TypeError):
            MultimodalResponse((), provider="provider", model="model", metadata=[])
        metadata = {"request_id": "x"}
        response = MultimodalResponse([], "provider", "model", metadata=metadata)
        metadata["request_id"] = "changed"
        self.assertEqual(response.artifacts, ())
        self.assertEqual(response.metadata, {"request_id": "x"})


if __name__ == "__main__":
    unittest.main()
