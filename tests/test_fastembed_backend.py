"""Unit tests for the optional FastEmbed backend without installing FastEmbed."""
import unittest

from selfmemo.fastembed import FastEmbedBackend


class FakeVector:
    def __init__(self, values):
        self.values = values

    def tolist(self):
        return list(self.values)


class FakeModel:
    embedding_size = 3

    def __init__(self, vectors):
        self.vectors = vectors
        self.calls = []

    def embed(self, texts):
        self.calls.append(tuple(texts))
        yield from self.vectors


class FastEmbedBackendTests(unittest.TestCase):
    def test_converts_numpy_like_generator_values_without_normalizing(self):
        model = FakeModel([FakeVector([0.1, -0.2, 0.3]), FakeVector([1, 2, 3])])
        backend = FastEmbedBackend(model=model)
        result = backend.embed(["one", "two"], timeout_seconds=None)
        self.assertEqual(result, ((0.1, -0.2, 0.3), (1, 2, 3)))
        self.assertEqual(model.calls, [("one", "two")])

    def test_exposes_model_embedding_size(self):
        backend = FastEmbedBackend(model=FakeModel([]))
        self.assertEqual(backend.embedding_size, 3)

    def test_default_model_is_multilingual_apache_licensed_candidate(self):
        backend = FastEmbedBackend(model=FakeModel([]))
        self.assertEqual(
            backend.model_name,
            "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",
        )

    def test_rejects_finite_timeout_instead_of_claiming_to_enforce_it(self):
        backend = FastEmbedBackend(model=FakeModel([]))
        with self.assertRaisesRegex(ValueError, "does not support"):
            backend.embed(["text"], timeout_seconds=5.0)

    def test_rejects_invalid_model(self):
        with self.assertRaisesRegex(TypeError, "embed"):
            FastEmbedBackend(model=object())

    def test_rejects_empty_text_batch(self):
        backend = FastEmbedBackend(model=FakeModel([]))
        with self.assertRaises(ValueError):
            backend.embed([], timeout_seconds=None)

    def test_rejects_blank_text(self):
        backend = FastEmbedBackend(model=FakeModel([]))
        with self.assertRaises(ValueError):
            backend.embed(["  "], timeout_seconds=None)

    def test_requires_model_name(self):
        with self.assertRaises(ValueError):
            FastEmbedBackend(model_name=" ", model=FakeModel([]))


if __name__ == "__main__":
    unittest.main()
