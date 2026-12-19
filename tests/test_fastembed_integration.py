"""Opt-in real-model smoke test; enabled only by the dedicated CI job."""
import math
import os
import unittest

from selfmemo.adapter import ProviderExecutionPolicy
from selfmemo.embedding import EmbeddingProviderAdapter
from selfmemo.fastembed import FastEmbedBackend
from selfmemo.models import EmbeddingSpace
from selfmemo.providers import ProviderCapability, ProviderDescriptor


@unittest.skipUnless(
    os.environ.get("SELFMEMO_FASTEMBED_INTEGRATION") == "1",
    "set SELFMEMO_FASTEMBED_INTEGRATION=1 to download and run the real model",
)
class FastEmbedRealModelIntegrationTests(unittest.TestCase):
    def test_real_cpu_model_generates_valid_vectors(self):
        model_name = "BAAI/bge-small-en-v1.5"
        backend = FastEmbedBackend(model_name=model_name)
        space = EmbeddingSpace(
            provider="fastembed",
            model=model_name,
            version="configured",
            dimensions=backend.embedding_size,
        )
        adapter = EmbeddingProviderAdapter(
            ProviderDescriptor(
                provider_id="fastembed",
                display_name="FastEmbed",
                version="integration",
                capabilities=(ProviderCapability("embedding.generate"),),
            ),
            space,
            backend,
            execution_policy=ProviderExecutionPolicy(timeout_seconds=None),
        )

        vectors = adapter.embed([
            "Selfmemo provides local-first semantic memory.",
            "Semantic retrieval compares text embeddings.",
        ])

        self.assertEqual(len(vectors), 2)
        for vector in vectors:
            self.assertEqual(len(vector), space.dimensions)
            self.assertTrue(all(math.isfinite(value) for value in vector))
            self.assertTrue(any(value != 0 for value in vector))


if __name__ == "__main__":
    unittest.main()
