"""Qdrant adapter integration tests (optional qdrant-client dependency)."""
import os
import tempfile
import unittest

try:
    import qdrant_client  # noqa: F401
except ImportError:
    qdrant_client = None

from selfmemo import EmbeddingSpace, VectorRecord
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
        self.assertEqual(
            self.store.search_vectors((1.0, 0.0, 0.0), space=self.space)[0].score,
            1.0,
        )
        self.assertEqual(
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
