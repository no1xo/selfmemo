import unittest

from selfmemo import Document, RAGEngine, SQLiteStore


class RAGEngineTests(unittest.TestCase):
    def setUp(self):
        self.store = SQLiteStore()
        self.rag = RAGEngine(self.store)

    def tearDown(self):
        self.store.close()

    def test_add_and_search_document_offline(self):
        report = self.rag.add_document(Document("doc-1", "SQLite provides transactional local storage."))
        self.assertEqual(report.document_id, "doc-1")
        self.assertGreaterEqual(report.chunk_count, 1)
        results = self.rag.search("transactional storage")
        self.assertEqual(len(results), 1)
        self.assertEqual(results[0].document_id, "doc-1")

    def test_upsert_replaces_old_chunks(self):
        self.rag.add_document(Document("doc-1", "oldterm appears here"))
        self.rag.add_document(Document("doc-1", "newterm replaces old content"))
        self.assertEqual(self.rag.search("oldterm"), [])
        self.assertEqual(len(self.rag.search("newterm")), 1)

    def test_delete_removes_document_and_search_index(self):
        self.rag.add_document(Document("doc-1", "unique searchable phrase"))
        self.assertTrue(self.rag.delete_document("doc-1"))
        self.assertIsNone(self.rag.get_document("doc-1"))
        self.assertEqual(self.rag.search("unique searchable"), [])
        self.assertFalse(self.rag.delete_document("doc-1"))

    def test_empty_query_and_invalid_limit(self):
        self.rag.add_document(Document("doc-1", "some content"))
        self.assertEqual(self.rag.search("   "), [])
        with self.assertRaises(ValueError):
            self.rag.search("content", limit=0)

    def test_invalid_document_rejected(self):
        with self.assertRaises(ValueError):
            Document(" ", "content")
        with self.assertRaises(ValueError):
            Document("id", " ")


if __name__ == "__main__":
    unittest.main()
