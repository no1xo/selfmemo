import unittest

from selfmemo import ProviderCapability, ProviderDescriptor, ProviderRegistry


class ProviderRegistryTests(unittest.TestCase):
    def setUp(self):
        self.ocr_descriptor = ProviderDescriptor(
            provider_id="local.tesseract",
            display_name="Tesseract OCR",
            version="5.4",
            capabilities=(
                ProviderCapability(
                    "ocr.extract",
                    modalities=("image", "document"),
                    media_types=("image/png", "image/jpeg", "application/pdf"),
                    model_ids=("tesseract-5",),
                ),
            ),
        )
        self.provider = object()
        self.registry = ProviderRegistry()

    def test_register_and_get_provider(self):
        registration = self.registry.register(self.ocr_descriptor, self.provider)
        self.assertIs(self.registry.get("LOCAL.TESSERACT"), registration)
        self.assertIs(registration.provider, self.provider)

    def test_rejects_duplicate_provider_without_replace(self):
        self.registry.register(self.ocr_descriptor, self.provider)
        with self.assertRaisesRegex(ValueError, "already registered"):
            self.registry.register(self.ocr_descriptor, object())

    def test_replace_is_explicit(self):
        self.registry.register(self.ocr_descriptor, self.provider)
        replacement = object()
        result = self.registry.register(self.ocr_descriptor, replacement, replace=True)
        self.assertIs(result.provider, replacement)
        self.assertIs(self.registry.require("local.tesseract").provider, replacement)

    def test_descriptor_normalizes_provider_and_capability_ids(self):
        descriptor = ProviderDescriptor(
            "Example.Provider", "Example", "1",
            (ProviderCapability("OCR.EXTRACT", modalities=("Image",)),),
        )
        self.assertEqual(descriptor.provider_id, "example.provider")
        self.assertEqual(descriptor.capabilities[0].name, "ocr.extract")
        self.assertEqual(descriptor.capabilities[0].modalities, ("image",))

    def test_rejects_invalid_identifiers(self):
        with self.assertRaises(ValueError):
            ProviderCapability("not a capability")
        with self.assertRaises(ValueError):
            ProviderDescriptor("Bad ID", "Bad", "1", (ProviderCapability("ocr.extract"),))

    def test_rejects_empty_or_invalid_capabilities(self):
        with self.assertRaises(ValueError):
            ProviderDescriptor("provider", "Provider", "1", ())
        with self.assertRaises(ValueError):
            ProviderDescriptor("provider", "Provider", "1", ("ocr.extract",))

    def test_rejects_duplicate_capability_names(self):
        with self.assertRaisesRegex(ValueError, "unique"):
            ProviderDescriptor(
                "provider", "Provider", "1",
                (ProviderCapability("ocr.extract"), ProviderCapability("OCR.EXTRACT")),
            )

    def test_rejects_duplicate_media_and_model_entries(self):
        with self.assertRaisesRegex(ValueError, "duplicates"):
            ProviderCapability("ocr.extract", media_types=("image/png", "IMAGE/PNG"))
        with self.assertRaisesRegex(ValueError, "duplicates"):
            ProviderCapability("ocr.extract", model_ids=("model-a", "model-a"))

    def test_find_filters_by_capability_modality_media_and_model(self):
        self.registry.register(self.ocr_descriptor, self.provider)
        self.assertEqual(len(self.registry.find("ocr.extract")), 1)
        self.assertEqual(len(self.registry.find("ocr.extract", modality="IMAGE")), 1)
        self.assertEqual(len(self.registry.find("ocr.extract", modality="audio")), 0)
        self.assertEqual(len(self.registry.find("ocr.extract", media_type="IMAGE/PNG")), 1)
        self.assertEqual(len(self.registry.find(
            "ocr.extract", modality="document", media_type="application/pdf",
            model_id="tesseract-5"
        )), 1)
        self.assertEqual(len(self.registry.find("ocr.extract", media_type="image/gif")), 0)
        self.assertEqual(len(self.registry.find("ocr.extract", model_id="other-model")), 0)
        self.assertEqual(len(self.registry.find("vision.analyze")), 0)

    def test_empty_constraints_are_not_restrictive(self):
        descriptor = ProviderDescriptor(
            "generic", "Generic", "1", (ProviderCapability("vision.analyze"),)
        )
        self.registry.register(descriptor, object())
        self.assertEqual(len(self.registry.find(
            "vision.analyze", modality="image", media_type="image/avif", model_id="any-model"
        )), 1)

    def test_list_is_stably_sorted(self):
        self.registry.register(self.ocr_descriptor, object())
        self.registry.register(
            ProviderDescriptor("cloud.ocr", "Cloud OCR", "2",
                               (ProviderCapability("ocr.extract"),)),
            object(),
        )
        self.assertEqual(
            [item.descriptor.provider_id for item in self.registry.list()],
            ["cloud.ocr", "local.tesseract"],
        )

    def test_unregister_and_missing_provider(self):
        self.registry.register(self.ocr_descriptor, self.provider)
        self.assertTrue(self.registry.unregister("local.tesseract"))
        self.assertFalse(self.registry.unregister("local.tesseract"))
        self.assertIsNone(self.registry.get("local.tesseract"))
        with self.assertRaises(KeyError):
            self.registry.require("local.tesseract")

    def test_registration_rejects_invalid_provider_instance(self):
        with self.assertRaises(ValueError):
            self.registry.register(self.ocr_descriptor, None)

    def test_registry_does_not_invoke_provider(self):
        class ExplodingProvider:
            def __getattr__(self, name):
                raise AssertionError("registry must not inspect or invoke provider")

        provider = ExplodingProvider()
        self.registry.register(self.ocr_descriptor, provider)
        self.assertIs(self.registry.require("local.tesseract").provider, provider)


if __name__ == "__main__":
    unittest.main()
