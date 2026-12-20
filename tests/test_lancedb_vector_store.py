"""LanceDB adapter integration tests (optional lancedb dependency)."""
import os
import tempfile
import unittest

try:
    import lancedb  # noqa: F401
except ImportError:
    lancedb = None

from selfmemo import Document, EmbeddingSpace, RAGEngine, SQLiteStore, VectorRecord
from selfmemo.lancedb_vector_store import LanceDBVectorStore


@unittest.skipIf(lancedb is None, "install selfmemo[vector-lancedb] on Python 3.11+")
class LanceDBEmbeddedTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.space = EmbeddingSpace("test-provider", "model-a", "v1", 3)
        self.store = LanceDBVectorStore.connect_embedded(
            self.temp.name, table_prefix="selfmemo_test"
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
        self.assertAlmostEqual(results[0].score, 1.0)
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
            self.store.search_vectors((1.0, 0.0, 0.0), space=self.space)[0].score, 1.0
        )
        self.assertAlmostEqual(
            self.store.search_vectors((0.0, 1.0, 0.0), space=other)[0].score, 1.0
        )

    def test_upsert_atomically_replaces_obsolete_chunks(self):
        self.store.upsert_vectors([
            self.record("doc", "old-chunk", (1.0, 0.0, 0.0)),
            self.record("doc", "retained-chunk", (0.0, 1.0, 0.0)),
            self.record("other-doc", "other-chunk", (0.0, 0.0, 1.0)),
        ])
        replacement = self.record("doc", "new-chunk", (0.0, 0.0, 1.0))
        self.store.upsert_vectors([replacement])
        self.store.upsert_vectors([replacement])
        self.assertEqual(
            {row["chunk_id"] for row in self.store.list_vectors(space=self.space)},
            {"new-chunk", "other-chunk"},
        )

    def test_persistent_embedded_database_survives_reopen(self):
        path = os.path.join(self.temp.name, "persistent-lancedb")
        store = LanceDBVectorStore.connect_embedded(path, table_prefix="persist_test")
        store.upsert_vectors([self.record("persisted", "persisted-chunk", (1.0, 0.0, 0.0))])
        store.close()
        reopened = LanceDBVectorStore.connect_embedded(path, table_prefix="persist_test")
        try:
            result = reopened.search_vectors((1.0, 0.0, 0.0), space=self.space)
            self.assertEqual(result[0].chunk_id, "persisted-chunk")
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

    def test_batch_search_matches_single_search_and_preserves_query_order(self):
        self.store.upsert_vectors([
            self.record("doc-a", "chunk-a", (1.0, 0.0, 0.0), "alpha", {"lang": "tr"}),
            self.record("doc-b", "chunk-b", (0.0, 1.0, 0.0), "beta", {"lang": "en"}),
            self.record("doc-c", "chunk-c", (0.7, 0.7, 0.0), "gamma"),
        ])
        queries = [(1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.5, 0.5, 0.0)]
        actual = self.store.search_vectors_batch(queries, space=self.space, limit=2)
        expected = [
            self.store.search_vectors(query, space=self.space, limit=2)
            for query in queries
        ]
        self.assertEqual(len(actual), len(queries))
        for actual_row, expected_row in zip(actual, expected):
            self.assertEqual(
                [item.chunk_id for item in actual_row],
                [item.chunk_id for item in expected_row],
            )
            for left, right in zip(actual_row, expected_row):
                self.assertAlmostEqual(left.score, right.score, places=6)
                self.assertEqual(left.metadata, right.metadata)

    def test_batch_search_empty_table_and_validation(self):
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

    def test_delete_escapes_document_ids_as_sql_literals(self):
        special_id = "x' OR 1=1 --"
        self.store.upsert_vectors([
            self.record(special_id, "special", (1.0, 0.0, 0.0)),
            self.record("unrelated", "unrelated", (0.0, 1.0, 0.0)),
        ])
        self.assertEqual(self.store.delete_document(special_id, space=self.space), 1)
        self.assertEqual(
            {row["document_id"] for row in self.store.list_vectors(space=self.space)},
            {"unrelated"},
        )

    def test_invalid_vectors_limits_and_cloud_configuration(self):
        with self.assertRaises(ValueError):
            self.store.search_vectors((0.0, 0.0, 0.0), space=self.space)
        with self.assertRaises(ValueError):
            self.store.search_vectors((1.0, 0.0), space=self.space)
        with self.assertRaises(ValueError):
            self.store.search_vectors((1.0, 0.0, 0.0), space=self.space, limit=0)
        with self.assertRaises(ValueError):
            LanceDBVectorStore.connect_cloud("https://cloud.example.net", api_key="secret")
        with self.assertRaisesRegex(ValueError, "api_key"):
            LanceDBVectorStore.connect_cloud("db://database", api_key=" ")
        with self.assertRaisesRegex(ValueError, "host_override"):
            LanceDBVectorStore.connect_cloud(
                "db://database", api_key="secret", host_override="http://insecure.example.net"
            )

    def test_rag_outbox_reconciliation_and_consistency_audit(self):
        class Embeddings:
            space = EmbeddingSpace("lancedb-test", "tiny", "v1", 3)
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
        backend = LanceDBVectorStore.connect_embedded(
            os.path.join(self.temp.name, "rag-lancedb"), table_prefix="rag_test"
        )
        wrapped = FailOnce(backend)
        rag = RAGEngine(documents, embedding_provider=Embeddings(), vector_store=wrapped)
        try:
            report = rag.add_document(Document("rag-doc", "durable LanceDB outbox integration"))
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


if __name__ == "__main__":
    unittest.main()
