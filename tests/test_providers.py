import unittest

from selfmemo import Document, SearchResult, SQLiteStore
from selfmemo.chunking import chunk_document
from selfmemo.external import normalize_external_results
from selfmemo.hybrid import HybridStore


class FailingStore:
    def upsert_document(self, document, chunks):
        raise RuntimeError("remote unavailable")

    def get_document(self, document_id):
        return None

    def delete_document(self, document_id):
        raise RuntimeError("remote unavailable")

    def search(self, query, *, limit=5):
        raise RuntimeError("remote unavailable")


class ExternalProviderTests(unittest.TestCase):
    def test_normalizes_mapping_results(self):
        results = normalize_external_results([{
            "text": "retrieved text",
            "score": "0.91",
            "metadata": {"document_id": "source-a", "topic": "test"},
            "id": "chunk-a",
        }])
        self.assertEqual(len(results), 1)
        self.assertEqual(results[0].document_id, "source-a")
        self.assertEqual(results[0].chunk_id, "chunk-a")
        self.assertAlmostEqual(results[0].score, 0.91)
        self.assertEqual(results[0].source, "external")

    def test_normalizes_haystack_document_shape(self):
        results = normalize_external_results([{
            "document": {
                "id": "haystack-doc",
                "content": "retrieved from haystack",
                "meta": {"source": "manual.pdf"},
            },
            "score": 0.82,
        }])
        self.assertEqual(results[0].document_id, "manual.pdf")
        self.assertEqual(results[0].chunk_id, "haystack-doc")
        self.assertEqual(results[0].text, "retrieved from haystack")


class HybridStoreTests(unittest.TestCase):
    def setUp(self):
        self.local = SQLiteStore()
        self.hybrid = HybridStore(self.local, FailingStore())

    def tearDown(self):
        self.local.close()

    def test_remote_write_failure_preserves_local_success(self):
        document = Document("doc-1", "local data survives remote failure")
        report = self.hybrid.upsert_document(document, chunk_document(document))
        self.assertEqual(report.providers_succeeded, ("local",))
        self.assertIn("remote", report.provider_errors)
        self.assertIsNotNone(self.local.get_document("doc-1"))

    def test_remote_search_failure_falls_back_to_local(self):
        document = Document("doc-1", "fallback retrieval remains available")
        self.local.upsert_document(document, chunk_document(document))
        results = self.hybrid.search("fallback retrieval")
        self.assertEqual(len(results), 1)
        self.assertEqual(results[0].source, "sqlite-fts5")

    def test_hybrid_search_orders_equal_scores_deterministically(self):
        class ResultStore:
            def __init__(self, results):
                self.results = results

            def search(self, query, *, limit=5):
                return list(self.results[:limit])

        local = ResultStore([
            SearchResult("doc-z", "chunk-z", "Z", 0.8),
            SearchResult("doc-b", "chunk-b", "B", 0.8),
        ])
        remote = ResultStore([
            SearchResult("doc-a", "chunk-a", "A", 0.8),
            SearchResult("doc-b", "chunk-b", "B remote", 0.9),
        ])
        results = HybridStore(local, remote).search("query", limit=3)
        self.assertEqual(
            [(item.score, item.chunk_id, item.document_id) for item in results],
            [(0.9, "chunk-b", "doc-b"), (0.8, "chunk-a", "doc-a"),
             (0.8, "chunk-z", "doc-z")],
        )

    def test_hybrid_search_keeps_same_chunk_id_from_distinct_documents(self):
        class ResultStore:
            def __init__(self, results):
                self.results = results

            def search(self, query, *, limit=5):
                return list(self.results[:limit])

        local = ResultStore([
            SearchResult("doc-a", "shared-chunk", "A local", 0.8),
            SearchResult("doc-c", "other-chunk", "C", 0.7),
        ])
        remote = ResultStore([
            SearchResult("doc-b", "shared-chunk", "B remote", 0.9),
            SearchResult("doc-a", "shared-chunk", "A remote", 0.85),
        ])
        results = HybridStore(local, remote).search("query", limit=3)
        self.assertEqual(
            [(item.document_id, item.chunk_id, item.text, item.score) for item in results],
            [
                ("doc-b", "shared-chunk", "B remote", 0.9),
                ("doc-a", "shared-chunk", "A remote", 0.85),
                ("doc-c", "other-chunk", "C", 0.7),
            ],
        )

    def test_remote_delete_failure_is_reported(self):
        document = Document("doc-1", "deletion test")
        self.local.upsert_document(document, chunk_document(document))
        report = self.hybrid.delete_document("doc-1")
        self.assertTrue(report["local"])
        self.assertIn("remote_error", report)
        self.assertIsNone(self.local.get_document("doc-1"))


if __name__ == "__main__":
    unittest.main()
