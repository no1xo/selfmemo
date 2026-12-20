"""Weaviate v4 adapter integration tests against a self-hosted server."""
import hashlib
import os
import unittest

try:
    import weaviate  # noqa: F401
except ImportError:
    weaviate = None

from selfmemo import Document, EmbeddingSpace, RAGEngine, SQLiteStore, VectorRecord
from selfmemo.weaviate_vector_store import WeaviateVectorStore


@unittest.skipIf(weaviate is None, "install selfmemo[vector-weaviate] to run Weaviate tests")
@unittest.skipUnless(
    os.environ.get("SELFMEMO_WEAVIATE_URL"),
    "set SELFMEMO_WEAVIATE_URL to run the Weaviate server integration test",
)
class WeaviateServerTests(unittest.TestCase):
    def setUp(self):
        self.space = EmbeddingSpace("test-provider", "model-a", "v1", 3)
        prefix = "W" + hashlib.sha256(self.id().encode()).hexdigest()[:8]
        self.store = WeaviateVectorStore.connect_server(
            os.environ["SELFMEMO_WEAVIATE_URL"],
            grpc_port=int(os.environ.get("SELFMEMO_WEAVIATE_GRPC_PORT", "50051")),
            timeout_seconds=20,
            collection_prefix=prefix,
        )

    def tearDown(self):
        self.store.close()

    def record(self, document_id, chunk_id, vector, text=None, metadata=None, space=None):
        return VectorRecord(
            document_id=document_id,
            chunk_id=chunk_id,
            space=space or self.space,
            values=tuple(vector),
            metadata=metadata or {},
            text=text or chunk_id,
        )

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

    def test_upsert_replaces_obsolete_chunks_idempotently(self):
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

    def test_delete_without_space_is_scoped_to_adapter_prefix(self):
        other = EmbeddingSpace("test-provider", "model-b", "v1", 3)
        self.store.upsert_vectors([
            self.record("doc", "a", (1.0, 0.0, 0.0), space=self.space),
            self.record("doc", "b", (0.0, 1.0, 0.0), space=other),
        ])
        self.assertEqual(self.store.delete_document("doc"), 2)
        self.assertEqual(self.store.list_vectors(space=self.space), [])
        self.assertEqual(self.store.list_vectors(space=other), [])

    def test_cloud_connection_validation(self):
        with self.assertRaises(ValueError):
            WeaviateVectorStore.connect_cloud("http://cluster.example.net", api_key="secret")
        with self.assertRaisesRegex(ValueError, "api_key"):
            WeaviateVectorStore.connect_cloud("cluster.example.net", api_key=" ")

    def test_rag_outbox_reconciliation_and_consistency_audit(self):
        class Embeddings:
            space = EmbeddingSpace("weaviate-test", "tiny", "v1", 3)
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
        backend = WeaviateVectorStore.connect_server(
            os.environ["SELFMEMO_WEAVIATE_URL"],
            grpc_port=int(os.environ.get("SELFMEMO_WEAVIATE_GRPC_PORT", "50051")),
            timeout_seconds=20,
            collection_prefix="WRag",
        )
        wrapped = FailOnce(backend)
        rag = RAGEngine(documents, embedding_provider=Embeddings(), vector_store=wrapped)
        try:
            report = rag.add_document(Document("rag-doc", "durable Weaviate outbox integration"))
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
