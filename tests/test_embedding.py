"""Tests for the strict embedding provider adapter."""
import math
import unittest

from selfmemo.adapter import ProviderExecutionError, ProviderExecutionPolicy
from selfmemo.embedding import EmbeddingProviderAdapter
from selfmemo.models import EmbeddingSpace
from selfmemo.providers import ProviderCapability, ProviderDescriptor


def make_descriptor(*capabilities):
    return ProviderDescriptor(
        provider_id="test-embedding",
        display_name="Test Embedding Provider",
        version="1.0",
        capabilities=tuple(ProviderCapability(name=name) for name in capabilities),
    )


def make_space(dimensions=3):
    return EmbeddingSpace(
        provider="test-embedding",
        model="test-model",
        version="1",
        dimensions=dimensions,
    )


class FakeBackend:
    def __init__(self, result):
        self.result = result
        self.calls = []

    def embed(self, texts, *, timeout_seconds):
        self.calls.append((tuple(texts), timeout_seconds))
        if isinstance(self.result, list) and self.result and isinstance(
            self.result[0], Exception
        ):
            result = self.result.pop(0)
            if isinstance(result, Exception):
                raise result
            return result
        if isinstance(self.result, Exception):
            raise self.result
        return self.result


def make_adapter(result, *, policy=None):
    backend = FakeBackend(result)
    adapter = EmbeddingProviderAdapter(
        make_descriptor("embedding.generate"),
        make_space(),
        backend,
        execution_policy=policy,
    )
    return adapter, backend


class EmbeddingAdapterTests(unittest.TestCase):
    def test_valid_vectors_are_preserved_without_normalization(self):
        vectors = [[0.1, -0.2, 0.3], [1, 2, 3]]
        adapter, backend = make_adapter(vectors)
        self.assertEqual(
            adapter.embed(["first", "second"]),
            ((0.1, -0.2, 0.3), (1, 2, 3)),
        )
        self.assertEqual(backend.calls[0][0], ("first", "second"))

    def test_space_property(self):
        adapter, _ = make_adapter([[1, 2, 3]])
        self.assertEqual(adapter.space, make_space())

    def test_backend_receives_execution_timeout(self):
        adapter, backend = make_adapter(
            [[1, 2, 3]],
            policy=ProviderExecutionPolicy(timeout_seconds=7.5),
        )
        adapter.embed(["text"])
        self.assertEqual(backend.calls, [(("text",), 7.5)])

    def test_wrong_descriptor_type(self):
        with self.assertRaisesRegex(TypeError, "descriptor"):
            EmbeddingProviderAdapter(None, make_space(), FakeBackend([[1, 2, 3]]))

    def test_wrong_space_type(self):
        with self.assertRaisesRegex(TypeError, "space"):
            EmbeddingProviderAdapter(
                make_descriptor("embedding.generate"), None, FakeBackend([[1, 2, 3]])
            )

    def test_backend_must_have_embed_method(self):
        with self.assertRaisesRegex(TypeError, "backend"):
            EmbeddingProviderAdapter(
                make_descriptor("embedding.generate"), make_space(), object()
            )

    def test_missing_capability(self):
        with self.assertRaisesRegex(ValueError, "embedding.generate"):
            EmbeddingProviderAdapter(
                make_descriptor("document.process"),
                make_space(),
                FakeBackend([[1, 2, 3]]),
            )

    def test_text_input_must_be_sequence(self):
        adapter, _ = make_adapter([[1, 2, 3]])
        for value in ("text", b"text", None, 123):
            with self.subTest(value=value):
                with self.assertRaises(TypeError):
                    adapter.embed(value)

    def test_empty_batch_rejected(self):
        adapter, _ = make_adapter([[1, 2, 3]])
        with self.assertRaises(ValueError):
            adapter.embed([])

    def test_empty_or_non_string_text_rejected(self):
        adapter, _ = make_adapter([[1, 2, 3]])
        for texts in ([""], ["   "], [None], [1]):
            with self.subTest(texts=texts):
                with self.assertRaises(ValueError):
                    adapter.embed(texts)

    def test_backend_must_return_sequence(self):
        for result in ("invalid", b"invalid", None, 123):
            with self.subTest(result=result):
                adapter, _ = make_adapter(result)
                with self.assertRaises(TypeError):
                    adapter.embed(["text"])

    def test_batch_count_must_match(self):
        adapter, _ = make_adapter([[1, 2, 3], [4, 5, 6]])
        with self.assertRaisesRegex(ValueError, "different number"):
            adapter.embed(["one"])

    def test_vector_must_be_sequence(self):
        adapter, _ = make_adapter([123])
        with self.assertRaisesRegex(TypeError, "sequence"):
            adapter.embed(["text"])

    def test_vector_dimension_must_match(self):
        adapter, _ = make_adapter([[1, 2]])
        with self.assertRaisesRegex(ValueError, "dimension"):
            adapter.embed(["text"])

    def test_boolean_values_rejected(self):
        adapter, _ = make_adapter([[1, True, 3]])
        with self.assertRaisesRegex(TypeError, "real numbers"):
            adapter.embed(["text"])

    def test_non_numeric_values_rejected(self):
        adapter, _ = make_adapter([[1, "2", 3]])
        with self.assertRaisesRegex(TypeError, "real numbers"):
            adapter.embed(["text"])

    def test_non_finite_values_rejected(self):
        for value in (math.nan, math.inf, -math.inf, 10 ** 10000):
            with self.subTest(value_type=type(value).__name__):
                adapter, _ = make_adapter([[1, value, 3]])
                with self.assertRaisesRegex(ValueError, "finite"):
                    adapter.embed(["text"])

    def test_zero_vector_rejected(self):
        adapter, _ = make_adapter([[0, 0, 0]])
        with self.assertRaisesRegex(ValueError, "zero vectors"):
            adapter.embed(["text"])

    def test_invalid_backend_output_is_not_retried(self):
        adapter, backend = make_adapter(
            [[1, 2]],
            policy=ProviderExecutionPolicy(max_attempts=3),
        )
        with self.assertRaises(ValueError):
            adapter.embed(["text"])
        self.assertEqual(len(backend.calls), 1)

    def test_retryable_backend_error_is_retried(self):
        class RetryBackend:
            def __init__(self):
                self.responses = [ConnectionError("temporary"), [[1, 2, 3]]]
                self.calls = []

            def embed(self, texts, *, timeout_seconds):
                self.calls.append((tuple(texts), timeout_seconds))
                response = self.responses.pop(0)
                if isinstance(response, Exception):
                    raise response
                return response

        backend = RetryBackend()
        adapter = EmbeddingProviderAdapter(
            make_descriptor("embedding.generate"),
            make_space(),
            backend,
            execution_policy=ProviderExecutionPolicy(max_attempts=2),
        )
        self.assertEqual(adapter.embed(["text"]), ((1, 2, 3),))
        self.assertEqual(len(backend.calls), 2)

    def test_backend_failure_uses_base_error_normalization(self):
        adapter, _ = make_adapter(ConnectionError("backend unavailable"))
        with self.assertRaises(ProviderExecutionError) as context:
            adapter.embed(["text"])
        self.assertEqual(context.exception.code, "connection_error")
        self.assertTrue(context.exception.retryable)
        self.assertEqual(context.exception.attempts, 1)


if __name__ == "__main__":
    unittest.main()
