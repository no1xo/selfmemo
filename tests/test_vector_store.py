import tempfile
import unittest
from pathlib import Path
from selfmemo import EmbeddingSpace, SQLiteVectorStore, VectorRecord

class SQLiteVectorStoreTests(unittest.TestCase):
    def setUp(self):
        self.store = SQLiteVectorStore()
        self.space = EmbeddingSpace("test", "tiny-model", "1", 3)
    def tearDown(self): self.store.close()

    def test_cosine_search_and_embedding_space_isolation(self):
        other = EmbeddingSpace("test", "other-model", "1", 3)
        self.store.upsert_vectors([
            VectorRecord("doc-a", "chunk-a", self.space, (1, 0, 0), text="alpha text"),
            VectorRecord("doc-b", "chunk-b", self.space, (0, 1, 0), text="beta text"),
            VectorRecord("doc-c", "chunk-c", other, (1, 0, 0)),
        ])
        results = self.store.search_vectors((0.9, 0.1, 0), space=self.space)
        self.assertEqual([item.chunk_id for item in results], ["chunk-a", "chunk-b"])
        self.assertGreater(results[0].score, results[1].score)
        self.assertEqual(results[0].source, "sqlite-vector")
        self.assertEqual(results[0].text, "alpha text")

    def test_top_k_is_exact_and_ties_use_chunk_id_order(self):
        tied = [
            VectorRecord("doc", chunk_id, self.space, (1, 0, 0), text=chunk_id)
            for chunk_id in ("zeta", "alpha", "gamma", "beta", "delta")
        ]
        self.store.upsert_vectors(tied)
        results = self.store.search_vectors((1, 0, 0), space=self.space, limit=3)
        self.assertEqual([item.chunk_id for item in results], ["alpha", "beta", "delta"])
        self.assertTrue(all(item.score == 1.0 for item in results))

    def test_upsert_replaces_vector_and_stale_chunks_in_same_namespace(self):
        self.store.upsert_vectors([
            VectorRecord("doc-a", "old-chunk", self.space, (1, 0, 0)),
        ])
        self.store.upsert_vectors([
            VectorRecord("doc-a", "new-chunk", self.space, (0, 1, 0)),
        ])
        results = self.store.search_vectors((0, 1, 0), space=self.space)
        self.assertEqual([item.chunk_id for item in results], ["new-chunk"])
        self.assertAlmostEqual(results[0].score, 1.0)

    def test_delete_by_document_and_optional_space(self):
        other = EmbeddingSpace("test", "other", "1", 3)
        self.store.upsert_vectors([
            VectorRecord("doc-a", "a", self.space, (1, 0, 0)),
            VectorRecord("doc-a", "b", other, (1, 0, 0)),
        ])
        self.assertEqual(self.store.delete_document("doc-a", space=self.space), 1)
        self.assertEqual(len(self.store.search_vectors((1, 0, 0), space=other)), 1)
        self.assertEqual(self.store.delete_document("doc-a"), 1)

    def test_invalid_dimensions_zero_and_non_finite_vectors(self):
        with self.assertRaises(ValueError): VectorRecord("d", "c", self.space, (1, 0))
        with self.assertRaises(ValueError): VectorRecord("d", "c", self.space, (0, 0, 0))
        with self.assertRaises(ValueError): VectorRecord("d", "c", self.space, (1, float("nan"), 0))
        with self.assertRaises(ValueError): self.store.search_vectors((1, 0), space=self.space)

class VectorPersistenceTests(unittest.TestCase):
    def test_persistence_across_connections(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "vectors.db"
            space = EmbeddingSpace("provider", "model", "v1", 2)
            with SQLiteVectorStore(path) as store:
                store.upsert_vectors([VectorRecord("doc", "chunk", space, (1, 0), text="persisted")])
            with SQLiteVectorStore(path) as reopened:
                results = reopened.search_vectors((1, 0), space=space)
                self.assertEqual(len(results), 1)
                self.assertEqual(results[0].chunk_id, "chunk")
                self.assertEqual(results[0].text, "persisted")

if __name__ == "__main__": unittest.main()
