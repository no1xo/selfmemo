import tempfile
import unittest
from pathlib import Path

from selfmemo import Document, EmbeddingSpace, RAGEngine, SQLiteStore, SQLiteVectorStore


class FlakyEmbedding:
    space = EmbeddingSpace("test", "outbox-model", "1", 2)

    def __init__(self, failures=0):
        self.failures = failures

    def embed(self, texts):
        if self.failures:
            self.failures -= 1
            raise RuntimeError("temporary embedding outage")
        return [(1.0, 0.0) for _ in texts]


class OutboxTests(unittest.TestCase):
    def setUp(self):
        self.store = SQLiteStore()
        self.vectors = SQLiteVectorStore()
        self.embedding = FlakyEmbedding()
        self.rag = RAGEngine(
            self.store, embedding_provider=self.embedding, vector_store=self.vectors
        )

    def tearDown(self):
        self.vectors.close()
        self.store.close()

    def test_failed_embedding_is_durable_and_reconciled(self):
        self.embedding.failures = 1
        report = self.rag.add_document(Document("retry-doc", "durable searchable content"))

        self.assertEqual(report.providers_succeeded, ("local",))
        self.assertIn("embedding_or_vector", report.provider_errors)
        self.assertEqual(self.rag.vector_sync_status(), {"pending": 1, "attempts": 1})
        self.assertIsNotNone(self.store.get_document("retry-doc"))

        result = self.rag.reconcile_pending()
        self.assertEqual(result, {
            "attempted": 1, "succeeded": 1, "failed": 0, "superseded": 0
        })
        self.assertEqual(self.rag.vector_sync_status(), {"pending": 0, "attempts": 0})
        self.assertEqual(self.rag.search_semantic("content")[0].document_id, "retry-doc")

    def test_outbox_survives_database_reopen(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "documents.db"
            vectors = SQLiteVectorStore()
            embedding = FlakyEmbedding(failures=1)
            with SQLiteStore(path) as store:
                rag = RAGEngine(store, embedding_provider=embedding, vector_store=vectors)
                report = rag.add_document(Document("persistent-outbox", "persist this intent"))
                self.assertIn("embedding_or_vector", report.provider_errors)
                self.assertEqual(rag.vector_sync_status()["pending"], 1)
            with SQLiteStore(path) as reopened:
                self.assertEqual(reopened.vector_sync_status()["pending"], 1)
                item = reopened.pending_vector_sync()[0]
                self.assertEqual(item["document_id"], "persistent-outbox")
                self.assertEqual(item["operation"], "upsert")
                self.assertEqual(item["payload"]["chunks"][0]["text"], "persist this intent")
            vectors.close()

    def test_delete_tombstone_retries_after_vector_failure(self):
        class DeleteFails:
            def __init__(self, delegate):
                self.delegate = delegate

            def upsert_vectors(self, records):
                self.delegate.upsert_vectors(records)

            def search_vectors(self, query_vector, *, space, limit=5):
                return self.delegate.search_vectors(query_vector, space=space, limit=limit)

            def delete_document(self, document_id, *, space=None):
                raise OSError("vector store unavailable")

        rag = RAGEngine(
            self.store,
            embedding_provider=self.embedding,
            vector_store=DeleteFails(self.vectors),
        )
        rag.add_document(Document("delete-retry", "remove this semantic record"))
        self.assertEqual(len(self.vectors.search_vectors(
            (1.0, 0.0), space=self.embedding.space
        )), 1)

        self.assertTrue(rag.delete_document("delete-retry"))
        self.assertIsNone(self.store.get_document("delete-retry"))
        self.assertEqual(rag.vector_sync_status()["pending"], 1)

        rag.vector_store = self.vectors
        result = rag.reconcile_pending()
        self.assertEqual(result["succeeded"], 1)
        self.assertEqual(self.rag.vector_sync_status()["pending"], 0)
        self.assertEqual(self.vectors.search_vectors(
            (1.0, 0.0), space=self.embedding.space
        ), [])

    def test_newer_intent_supersedes_older_pending_upsert(self):
        self.embedding.failures = 2
        self.rag.add_document(Document("coalesce-doc", "first version"))
        self.rag.add_document(Document("coalesce-doc", "second version"))

        pending = self.store.pending_vector_sync()
        self.assertEqual(len(pending), 1)
        self.assertEqual(pending[0]["payload"]["chunks"][0]["text"], "second version")
        self.assertEqual(pending[0]["revision"], 2)
        self.assertEqual(pending[0]["attempts"], 1)

    def test_outbox_rejects_invalid_limits(self):
        with self.assertRaisesRegex(ValueError, "limit"):
            self.store.pending_vector_sync(limit=True)
        with self.assertRaisesRegex(ValueError, "limit"):
            self.rag.reconcile_pending(limit=0)


if __name__ == "__main__":
    unittest.main()
