"""Opt-in real FastEmbed -> RAGEngine -> SQLite end-to-end test."""
import os
import tempfile
import unittest
from pathlib import Path

from selfmemo.web_console import _run_e2e_scenario

from selfmemo import (
    Document,
    EmbeddingProviderAdapter,
    EmbeddingSpace,
    FastEmbedBackend,
    ProviderCapability,
    ProviderDescriptor,
    ProviderExecutionPolicy,
    RAGEngine,
    SQLiteStore,
    SQLiteVectorStore,
)


@unittest.skipUnless(
    os.environ.get("SELFMEMO_FASTEMBED_INTEGRATION") == "1",
    "set SELFMEMO_FASTEMBED_INTEGRATION=1 to download and run the real model",
)
class FastEmbedRAGIntegrationTests(unittest.TestCase):
    def test_real_multilingual_model_indexes_searches_and_persists_vectors(self):
        model_name = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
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

        console_result = _run_e2e_scenario(
            "semantic_embedding_retrieval", embedding_provider=adapter,
        )
        self.assertEqual(console_result["status"], "passed", console_result)

        with tempfile.TemporaryDirectory() as directory:
            vector_db = Path(directory) / "vectors.sqlite3"
            documents = SQLiteStore()
            vectors = SQLiteVectorStore(vector_db)
            rag = RAGEngine(
                documents,
                embedding_provider=adapter,
                vector_store=vectors,
            )

            try:
                botanical = Document(
                    "botanical",
                    "Fotosentez, bitkilerin güneş ışığını kullanarak "
                    "karbondioksit ve sudan glikoz üretmesidir. Bu süreçte "
                    "oksijen açığa çıkar ve klorofil önemli rol oynar.",
                    {"topic": "biyoloji"},
                )
                astronomy = Document(
                    "astronomy",
                    "Güneş sistemi, Güneş ve onun kütle çekimiyle bağlı "
                    "gezegenler, uydular, asteroitler ve kuyruklu yıldızlardan oluşur.",
                    {"topic": "astronomi"},
                )

                report_a = rag.add_document(botanical, chunk_size=1000, overlap=0)
                report_b = rag.add_document(astronomy, chunk_size=1000, overlap=0)
                self.assertEqual(report_a.providers_succeeded, ("local", "vector"))
                self.assertEqual(report_b.providers_succeeded, ("local", "vector"))

                results = rag.search_semantic(
                    "Bitkiler güneş ışığını kullanarak nasıl besin üretir?",
                    limit=2,
                )
                self.assertTrue(results)
                self.assertEqual(results[0].document_id, "botanical")
                self.assertEqual(results[0].source, "sqlite-vector")
                self.assertGreaterEqual(results[0].score, -1.0)
                self.assertLessEqual(results[0].score, 1.0)
            finally:
                vectors.close()
                documents.close()

            # Reopen the on-disk vector database and verify durable retrieval.
            with SQLiteStore() as reopened_documents:
                with SQLiteVectorStore(vector_db) as reopened_vectors:
                    reopened_rag = RAGEngine(
                        reopened_documents,
                        embedding_provider=adapter,
                        vector_store=reopened_vectors,
                    )
                    persisted = reopened_rag.search_semantic(
                        "Bitkiler güneş ışığını kullanarak nasıl besin üretir?",
                        limit=2,
                    )
                    self.assertTrue(persisted)
                    self.assertEqual(persisted[0].document_id, "botanical")

        adapter.close()


if __name__ == "__main__":
    unittest.main()
