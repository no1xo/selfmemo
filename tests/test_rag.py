import unittest
from selfmemo import Document, EmbeddingSpace, RAGEngine, SQLiteStore, SQLiteVectorStore

class FakeEmbeddingProvider:
    space = EmbeddingSpace("test", "fake", "1", 2)
    def embed(self, texts):
        return [(1.0, 0.0) if "database" in text.lower() else (0.0, 1.0) for text in texts]

class RAGEngineTests(unittest.TestCase):
    def setUp(self):
        self.store = SQLiteStore()
        self.rag = RAGEngine(self.store)
    def tearDown(self): self.store.close()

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
        with self.assertRaises(ValueError): self.rag.search("content", limit=0)

    def test_invalid_document_rejected(self):
        with self.assertRaises(ValueError): Document(" ", "content")
        with self.assertRaises(ValueError): Document("id", " ")

    def test_semantic_ingest_and_retrieval(self):
        vectors = SQLiteVectorStore()
        try:
            rag = RAGEngine(self.store, embedding_provider=FakeEmbeddingProvider(), vector_store=vectors)
            report = rag.add_document(Document("db", "A database stores structured records."))
            rag.add_document(Document("other", "A garden contains flowers."))
            self.assertEqual(report.providers_succeeded, ("local", "vector"))
            results = rag.search_semantic("database")
            self.assertEqual(results[0].document_id, "db")
            self.assertEqual(results[0].text, "A database stores structured records.")
            self.assertTrue(rag.delete_document("db"))
            remaining = rag.search_semantic("database")
            self.assertNotIn("db", [item.document_id for item in remaining])
        finally: vectors.close()

    def test_semantic_components_must_be_configured_together(self):
        with self.assertRaises(ValueError): RAGEngine(self.store, embedding_provider=FakeEmbeddingProvider())

    def test_semantic_search_requires_configuration(self):
        with self.assertRaises(RuntimeError): self.rag.search_semantic("query")

if __name__ == "__main__": unittest.main()
