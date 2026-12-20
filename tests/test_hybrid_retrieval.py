import threading
import unittest

from selfmemo import (
    Document, EmbeddingSpace, RAGEngine, SearchResult, SQLiteStore,
    SQLiteVectorStore,
)


class KeywordEmbedding:
    space = EmbeddingSpace("test", "keyword", "1", 2)

    def embed(self, texts):
        return [
            (1.0, 0.0) if any(term in text.lower() for term in ("database", "sql"))
            else (0.0, 1.0)
            for text in texts
        ]


class RemoteStyleVectorStore:
    """SDK-free contract test double shaped like an optional remote adapter."""
    def __init__(self):
        self.backend = SQLiteVectorStore()

    def upsert_vectors(self, records):
        self.backend.upsert_vectors(records)

    def search_vectors(self, query_vector, *, space, limit=5):
        results = self.backend.search_vectors(query_vector, space=space, limit=limit)
        return [
            SearchResult(item.document_id, item.chunk_id, item.text, item.score,
                         item.metadata, source="remote-vector")
            for item in results
        ]

    def delete_document(self, document_id, *, space=None):
        return self.backend.delete_document(document_id, space=space)

    def close(self):
        self.backend.close()


class BarrierEmbedding:
    space = EmbeddingSpace("test", "barrier", "1", 2)

    def __init__(self, barrier):
        self.barrier = barrier

    def embed(self, texts):
        self.barrier.wait(timeout=3)
        return [(1.0, 0.0) for _ in texts]


class BarrierLexicalStore:
    def __init__(self, barrier):
        self.barrier = barrier

    def search(self, query, *, limit=5):
        self.barrier.wait(timeout=3)
        return [SearchResult("lexical", "lexical-chunk", "lexical evidence", 1.0)]


class ThreadSafeEmptyVectorStore:
    """Thread-safe retrieval double; deliberately avoids SQLite thread affinity."""
    def search_vectors(self, query_vector, *, space, limit=5):
        return []


class HybridRetrievalTests(unittest.TestCase):
    def setUp(self):
        self.store = SQLiteStore()
        self.vectors = RemoteStyleVectorStore()
        self.rag = RAGEngine(
            self.store, embedding_provider=KeywordEmbedding(),
            vector_store=self.vectors,
        )

    def tearDown(self):
        self.vectors.close()
        self.store.close()

    def test_hybrid_search_combines_lexical_and_semantic_evidence(self):
        self.rag.add_document(Document(
            "db-doc", "A database stores structured records using SQL."
        ))
        self.rag.add_document(Document(
            "garden-doc", "A garden contains flowers and green plants."
        ))
        results = self.rag.search_hybrid("database SQL", limit=5)
        self.assertTrue(results)
        self.assertEqual(results[0].document_id, "db-doc")
        self.assertTrue(results[0].source.startswith("hybrid:"))
        self.assertIn("lexical", results[0].source)
        self.assertIn("semantic", results[0].source)

    def test_rrf_deduplicates_chunk_and_combines_rank_contributions(self):
        lexical = [
            SearchResult("a", "chunk-a", "A", 0.99, source="fts"),
            SearchResult("b", "chunk-b", "B", 0.70, source="fts"),
        ]
        semantic = [
            SearchResult("b", "chunk-b", "B", 0.99, source="vector"),
            SearchResult("a", "chunk-a", "A", 0.70, source="vector"),
        ]
        fused = RAGEngine._rrf_fuse(
            lexical, semantic, limit=2, lexical_weight=1.0,
            semantic_weight=1.0, rrf_k=60,
        )
        self.assertEqual({item.chunk_id for item in fused}, {"chunk-a", "chunk-b"})
        self.assertAlmostEqual(fused[0].score, fused[1].score)
        self.assertEqual(fused[0].source, "hybrid:lexical+semantic")

    def test_weighted_rrf_changes_source_priority(self):
        lexical = [
            SearchResult("a", "a", "A", 0.1),
            SearchResult("b", "b", "B", 0.1),
        ]
        semantic = [
            SearchResult("b", "b", "B", 0.99),
            SearchResult("a", "a", "A", 0.01),
        ]
        lexical_first = RAGEngine._rrf_fuse(
            lexical, semantic, limit=2, lexical_weight=4.0,
            semantic_weight=1.0, rrf_k=60,
        )
        semantic_first = RAGEngine._rrf_fuse(
            lexical, semantic, limit=2, lexical_weight=1.0,
            semantic_weight=4.0, rrf_k=60,
        )
        self.assertEqual(lexical_first[0].document_id, "a")
        self.assertEqual(semantic_first[0].document_id, "b")

    def test_invalid_query_weights_and_limits_are_rejected(self):
        self.rag.add_document(Document("doc", "database content"))
        with self.assertRaisesRegex(ValueError, "query"):
            self.rag.search_hybrid("  ")
        with self.assertRaisesRegex(ValueError, "weight"):
            self.rag.search_hybrid("database", lexical_weight=0)
        with self.assertRaisesRegex(ValueError, "candidate_limit"):
            self.rag.search_hybrid("database", limit=5, candidate_limit=4)
        with self.assertRaisesRegex(ValueError, "rrf_k"):
            self.rag.search_hybrid("database", rrf_k=True)

    def test_query_dependent_weight_resolver_is_applied(self):
        self.rag.add_document(Document("db", "database SQL records"))
        self.rag.add_document(Document("garden", "garden flowers plants"))
        calls = []
        def resolver(query):
            calls.append(query)
            return (3.0, 1.0) if "SQL" in query else (1.0, 3.0)
        results = self.rag.search_hybrid("SQL database", weight_resolver=resolver)
        self.assertTrue(results)
        self.assertEqual(calls, ["SQL database"])

    def test_hybrid_requires_semantic_backend(self):
        lexical_only = RAGEngine(self.store)
        with self.assertRaisesRegex(RuntimeError, "requires"):
            lexical_only.search_hybrid("query")

    def test_parallel_hybrid_runs_lexical_and_embedding_branches_concurrently(self):
        barrier = threading.Barrier(2)
        lexical = BarrierLexicalStore(barrier)
        embedding = BarrierEmbedding(barrier)
        vectors = ThreadSafeEmptyVectorStore()
        rag = RAGEngine(lexical, embedding_provider=embedding, vector_store=vectors)
        results = rag.search_hybrid("query", parallel=True)
        self.assertEqual([item.document_id for item in results], ["lexical"])

    def test_parallel_option_requires_boolean(self):
        with self.assertRaisesRegex(TypeError, "parallel"):
            self.rag.search_hybrid("database", parallel=1)


if __name__ == "__main__":
    unittest.main()
