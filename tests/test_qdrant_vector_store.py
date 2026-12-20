"""Qdrant adapter integration tests (optional qdrant-client dependency)."""
import os
import tempfile
import unittest

try:
    import qdrant_client  # noqa: F401
except ImportError:
    qdrant_client = None

from selfmemo import Document, EmbeddingSpace, RAGEngine, SQLiteStore, VectorRecord
from selfmemo.qdrant_vector_store import QdrantVectorStore


@unittest.skipIf(qdrant_client is None, "install selfmemo[vector-qdrant] to run Qdrant tests")
class QdrantLocalTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.space = EmbeddingSpace("test-provider", "model-a", "v1", 3)
        self.store = QdrantVectorStore.connect_local(
            self.temp.name, collection_prefix="selfmemo_test"
        )

    def tearDown(self):
        self.store.close()
        self.temp.cleanup()

    def record(self, document_id, chunk_id, vector, text=None, metadata=None, space=None):
        return VectorRecord(
            document_id=document_id,
            chunk_id=chunk_id,
            space=space or self.space,
            values=tuple(vector),
            metadata=metadata or {},
            text=text or chunk_id,
        )

    def test_upsert_search_inventory_and_delete(self):
        self.store.upsert_vectors([
            self.record("doc-a", "chunk-a", (1.0, 0.0, 0.0), "alpha", {"lang": "tr"}),
            self.record("doc-b", "chunk-b", (0.0, 1.0, 0.0), "beta"),
        ])
        results = self.store.search_vectors((1.0, 0.0, 0.0), space=self.space, limit=2)
        self.assertEqual(results[0].chunk_id, "chunk-a")
        self.assertEqual(results[0].document_id, "doc-a")
        self.assertEqual(results[0].metadata, {"lang": "tr"})
        rows = self.store.list_vectors(space=self.space)
        self.assertEqual({row["chunk_id"] for row in rows}, {"chunk-a", "chunk-b"})
        self.assertEqual(self.store.delete_document("doc-a", space=self.space), 1)
        self.assertEqual(
            [row.chunk_id for row in self.store.search_vectors(
                (1.0, 0.0, 0.0), space=self.space, limit=5
            )],
            ["chunk-b"],
        )

    def test_embedding_spaces_are_isolated_by_full_identity(self):
        other = EmbeddingSpace("test-provider", "model-b", "v1", 3)
        self.store.upsert_vectors([
            self.record("same-doc", "same-chunk", (1.0, 0.0, 0.0), space=self.space),
            self.record("same-doc", "same-chunk", (0.0, 1.0, 0.0), space=other),
        ])
        self.assertEqual(len(self.store.list_vectors(space=self.space)), 1)
        self.assertEqual(len(self.store.list_vectors(space=other)), 1)
        self.assertAlmostEqual(
            self.store.search_vectors((1.0, 0.0, 0.0), space=self.space)[0].score,
            1.0,
        )
        self.assertAlmostEqual(
            self.store.search_vectors((0.0, 1.0, 0.0), space=other)[0].score,
            1.0,
        )

    def test_upsert_replaces_obsolete_chunks_idempotently(self):
        self.store.upsert_vectors([
            self.record("doc", "old-chunk", (1.0, 0.0, 0.0)),
            self.record("doc", "retained-chunk", (0.0, 1.0, 0.0)),
        ])
        replacement = self.record("doc", "new-chunk", (0.0, 0.0, 1.0))
        self.store.upsert_vectors([replacement])
        self.store.upsert_vectors([replacement])
        self.assertEqual(
            {row["chunk_id"] for row in self.store.list_vectors(space=self.space)},
            {"new-chunk"},
        )

    def test_persistent_local_database_survives_reopen(self):
        path = os.path.join(self.temp.name, "persistent-qdrant")
        store = QdrantVectorStore.connect_local(path, collection_prefix="persist_test")
        store.upsert_vectors([self.record("persisted", "persisted-chunk", (1.0, 0.0, 0.0))])
        store.close()
        reopened = QdrantVectorStore.connect_local(path, collection_prefix="persist_test")
        try:
            self.assertEqual(
                reopened.search_vectors((1.0, 0.0, 0.0), space=self.space)[0].chunk_id,
                "persisted-chunk",
            )
        finally:
            reopened.close()



    def test_vector_search_orders_equal_scores_by_chunk_id(self):
        self.store.upsert_vectors([
            self.record("doc-z", "chunk-z", (1.0, 0.0, 0.0)),
            self.record("doc-b", "chunk-b", (0.0, 1.0, 0.0)),
            self.record("doc-a", "chunk-a", (0.0, -1.0, 0.0)),
        ])
        query = (1.0, 0.0, 0.0)
        single = self.store.search_vectors(query, space=self.space, limit=3)
        self.assertEqual(
            [item.chunk_id for item in single],
            ["chunk-z", "chunk-a", "chunk-b"],
        )
        if hasattr(self.store, "search_vectors_batch"):
            batch = self.store.search_vectors_batch(
                [query], space=self.space, limit=3
            )[0]
            self.assertEqual(
                [item.chunk_id for item in batch],
                ["chunk-z", "chunk-a", "chunk-b"],
            )

    def test_batch_search_matches_single_search_and_uses_batch_endpoint(self):
        self.store.upsert_vectors([
            self.record("doc-a", "chunk-a", (1.0, 0.0, 0.0), "alpha", {"lang": "tr"}),
            self.record("doc-b", "chunk-b", (0.0, 1.0, 0.0), "beta", {"lang": "en"}),
            self.record("doc-c", "chunk-c", (0.7, 0.7, 0.0), "gamma"),
        ])
        client = self.store.client
        original = client.query_batch_points
        calls = []
        def counted_batch(*args, **kwargs):
            calls.append(kwargs.get("requests"))
            return original(*args, **kwargs)
        client.query_batch_points = counted_batch
        queries = [(1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.5, 0.5, 0.0)]
        actual = self.store.search_vectors_batch(queries, space=self.space, limit=2)
        expected = [
            self.store.search_vectors(query, space=self.space, limit=2)
            for query in queries
        ]
        self.assertEqual(len(calls), 1)
        self.assertEqual(len(calls[0]), len(queries))
        for actual_row, expected_row in zip(actual, expected):
            self.assertEqual(
                [item.chunk_id for item in actual_row],
                [item.chunk_id for item in expected_row],
            )
            for left, right in zip(actual_row, expected_row):
                self.assertAlmostEqual(left.score, right.score, places=6)
                self.assertEqual(left.metadata, right.metadata)

    def test_batch_search_empty_collection_and_validation(self):
        self.assertEqual(
            self.store.search_vectors_batch(
                [(1.0, 0.0, 0.0), (0.0, 1.0, 0.0)], space=self.space
            ),
            [[], []],
        )
        self.assertEqual(self.store.search_vectors_batch([], space=self.space), [])
        with self.assertRaises(ValueError):
            self.store.search_vectors_batch([(1.0, 0.0, 0.0)], space=self.space, limit=0)
        with self.assertRaises(ValueError):
            self.store.search_vectors_batch([(0.0, 0.0, 0.0)], space=self.space)
        with self.assertRaises(ValueError):
            self.store.search_vectors_batch([(1.0, 0.0)], space=self.space)

    def test_delete_without_space_is_scoped_to_adapter_prefix(self):
        other = EmbeddingSpace("test-provider", "model-b", "v1", 3)
        self.store.upsert_vectors([
            self.record("doc", "a", (1.0, 0.0, 0.0), space=self.space),
            self.record("doc", "b", (0.0, 1.0, 0.0), space=other),
        ])
        self.assertEqual(self.store.delete_document("doc"), 2)
        self.assertEqual(self.store.list_vectors(space=self.space), [])
        self.assertEqual(self.store.list_vectors(space=other), [])

    def test_invalid_query_vectors_and_limits_are_rejected(self):
        with self.assertRaises(ValueError):
            self.store.search_vectors((0.0, 0.0, 0.0), space=self.space)
        with self.assertRaises(ValueError):
            self.store.search_vectors((1.0, 0.0), space=self.space)
        with self.assertRaises(ValueError):
            self.store.search_vectors((1.0, 0.0, 0.0), space=self.space, limit=0)

    def test_transient_error_classifier_and_retry(self):
        class ConnectError(Exception):
            pass
        class AuthenticationError(Exception):
            status_code = 401
        self.assertTrue(self.store._transient(ConnectError("offline")))
        self.assertFalse(self.store._transient(AuthenticationError("denied")))
        calls = []
        def flaky():
            calls.append(True)
            if len(calls) == 1:
                raise ConnectError("temporary")
            return "ok"
        self.assertEqual(self.store._call(flaky), "ok")
        self.assertEqual(len(calls), 2)

    def test_cloud_and_server_connection_validation(self):
        with self.assertRaisesRegex(ValueError, "https"):
            QdrantVectorStore.connect_cloud("http://localhost:6333", api_key="secret")
        with self.assertRaisesRegex(ValueError, "api_key"):
            QdrantVectorStore.connect_cloud("https://cluster.example.net", api_key=" ")
        with self.assertRaisesRegex(ValueError, "credentials"):
            QdrantVectorStore.connect_server("https://user:pass@example.net")
        with self.assertRaises(ValueError):
            QdrantVectorStore.connect_server("ftp://example.net")

    def test_rag_outbox_reconciliation_and_consistency_audit(self):
        class Embeddings:
            space = EmbeddingSpace("qdrant-test", "tiny", "v1", 3)
            def embed(self, texts):
                return [(1.0, 0.0, 0.0) for _ in texts]

        class FailOnce:
            def __init__(self, backend):
                self.backend = backend
                self.failed = False
            def upsert_vectors(self, records):
                if not self.failed:
                    self.failed = True
                    raise ConnectionError("temporary backend outage")
                self.backend.upsert_vectors(records)
            def search_vectors(self, *args, **kwargs):
                return self.backend.search_vectors(*args, **kwargs)
            def delete_document(self, *args, **kwargs):
                return self.backend.delete_document(*args, **kwargs)
            def list_vectors(self, **kwargs):
                return self.backend.list_vectors(**kwargs)

        documents = SQLiteStore()
        backend = QdrantVectorStore.connect_local(
            os.path.join(self.temp.name, "rag-qdrant"), collection_prefix="rag_test"
        )
        wrapped = FailOnce(backend)
        rag = RAGEngine(documents, embedding_provider=Embeddings(), vector_store=wrapped)
        try:
            report = rag.add_document(Document("rag-doc", "durable qdrant outbox integration"))
            self.assertIn("vector", report.provider_errors)
            self.assertEqual(rag.vector_sync_status()["pending"], 1)
            replay = rag.reconcile_pending()
            self.assertEqual(replay["succeeded"], 1)
            self.assertEqual(rag.vector_sync_status()["pending"], 0)
            self.assertTrue(rag.audit_vector_consistency().is_consistent)
            self.assertEqual(rag.search_semantic("durable")[0].document_id, "rag-doc")
            self.assertTrue(rag.delete_document("rag-doc"))
            self.assertEqual(rag.vector_sync_status()["pending"], 0)
            self.assertEqual(backend.list_vectors(space=Embeddings.space), [])
        finally:
            backend.close()
            documents.close()


@unittest.skipUnless(
    os.environ.get("SELFMEMO_QDRANT_URL"),
    "set SELFMEMO_QDRANT_URL to run the Qdrant server integration test",
)
class QdrantServerIntegrationTests(unittest.TestCase):
    def test_remote_server_upsert_query_delete(self):
        store = QdrantVectorStore.connect_server(
            os.environ["SELFMEMO_QDRANT_URL"],
            api_key=os.environ.get("SELFMEMO_QDRANT_API_KEY"),
            timeout_seconds=5,
            collection_prefix="selfmemo_server_test",
        )
        space = EmbeddingSpace("server-test", "model", "v1", 3)
        document_id = "server-integration-document"
        try:
            store.upsert_vectors([VectorRecord(
                document_id, "server-integration-chunk", space,
                (1.0, 0.0, 0.0), {"integration": True}, "server payload",
            )])
            result = store.search_vectors((1.0, 0.0, 0.0), space=space, limit=1)
            self.assertEqual(result[0].chunk_id, "server-integration-chunk")
            self.assertEqual(result[0].text, "server payload")
            self.assertEqual(store.delete_document(document_id, space=space), 1)
        finally:
            store.close()


if __name__ == "__main__":
    unittest.main()
