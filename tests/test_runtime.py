import unittest

from selfmemo.runtime import GenerationConfig, GenerationRequest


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


if __name__ == "__main__":
    unittest.main()
