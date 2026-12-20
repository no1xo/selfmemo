import unittest

from selfmemo import (
    Chunk, Document, EmbeddingSpace, RAGEngine, SQLiteStore, SQLiteVectorStore, VectorRecord,
)


class FixedEmbedding:
    space = EmbeddingSpace("test", "audit-model", "1", 2)

    def __init__(self):
        self.failures = 0

    def embed(self, texts):
        if self.failures:
            self.failures -= 1
            raise RuntimeError("injected embedding failure")
        return [(1.0, 0.0) for _ in texts]


class ConsistencyAuditTests(unittest.TestCase):
    def setUp(self):
        self.store = SQLiteStore()
        self.vectors = SQLiteVectorStore()
        self.embedding = FixedEmbedding()
        self.rag = RAGEngine(
            self.store, embedding_provider=self.embedding, vector_store=self.vectors
        )

    def tearDown(self):
        self.vectors.close()
        self.store.close()

    def _add(self, document_id, text):
        report = self.rag.add_document(Document(document_id, text))
        self.assertEqual(report.provider_errors, {})

    def test_clean_index_is_consistent(self):
        self._add("clean", "a clean semantic index")
        report = self.rag.audit_vector_consistency()
        self.assertTrue(report.is_consistent)
        self.assertEqual(report.chunks_checked, 1)
        self.assertEqual(report.vectors_checked, 1)
        self.assertFalse(report.repair_requested)

    def test_dry_run_detects_missing_orphan_stale_and_corrupt_vectors(self):
        self._add("missing-doc", "missing vector payload")
        self._add("stale-doc", "stale vector payload")
        self._add("corrupt-doc", "corrupt vector payload")
        self.vectors.delete_document("missing-doc", space=self.embedding.space)
        self.vectors.upsert_vectors([
            VectorRecord("deleted-doc", "ghost-chunk", self.embedding.space,
                         (0.0, 1.0), text="orphan vector")
        ])
        self.vectors._connection.execute(
            "UPDATE vectors SET text=? WHERE document_id=?",
            ("outdated text", "stale-doc"),
        )
        self.vectors._connection.execute(
            "UPDATE vectors SET vector_json=? WHERE document_id=?",
            ("not-json", "corrupt-doc"),
        )
        self.vectors._connection.commit()

        report = self.rag.audit_vector_consistency()
        self.assertEqual(len(report.missing_vectors), 1)
        self.assertEqual(report.orphan_vectors, ("ghost-chunk",))
        self.assertEqual(len(report.stale_vectors), 1)
        self.assertEqual(len(report.corrupt_vectors), 1)
        self.assertFalse(report.is_consistent)
        self.assertFalse(report.repair_requested)
        # Dry-run must not mutate the underlying index.
        self.assertEqual(len(self.vectors.list_vectors(space=self.embedding.space)), 3)

    def test_repair_reindexes_missing_stale_corrupt_and_removes_orphans(self):
        self._add("missing-doc", "missing vector payload")
        self._add("stale-doc", "stale vector payload")
        self._add("corrupt-doc", "corrupt vector payload")
        self.vectors.delete_document("missing-doc", space=self.embedding.space)
        self.vectors.upsert_vectors([
            VectorRecord("deleted-doc", "ghost-chunk", self.embedding.space,
                         (0.0, 1.0), text="orphan vector")
        ])
        self.vectors._connection.execute(
            "UPDATE vectors SET text=? WHERE document_id=?",
            ("outdated text", "stale-doc"),
        )
        self.vectors._connection.execute(
            "UPDATE vectors SET vector_json=? WHERE document_id=?",
            ("not-json", "corrupt-doc"),
        )
        self.vectors._connection.commit()

        report = self.rag.audit_vector_consistency(repair=True)
        self.assertEqual(set(report.repaired_documents),
                         {"missing-doc", "stale-doc", "corrupt-doc", "deleted-doc"})
        self.assertEqual(report.repair_errors, {})
        self.assertEqual(report.remaining_missing_vectors, ())
        self.assertEqual(report.remaining_orphan_vectors, ())
        self.assertEqual(report.remaining_stale_vectors, ())
        self.assertEqual(report.remaining_corrupt_vectors, ())
        self.assertTrue(report.is_consistent)

    def test_audit_uses_document_and_chunk_composite_identity(self):
        document_a = Document("doc-a", "first document")
        document_b = Document("doc-b", "second document")
        document_c = Document("doc-c", "third document")
        chunks = [
            Chunk("shared-chunk", "doc-a", "first chunk", 0),
            Chunk("shared-chunk", "doc-b", "second chunk", 0),
            Chunk("shared-chunk", "doc-c", "third chunk", 0),
        ]
        # Exercise the provider-neutral audit contract with a corpus that
        # permits document-scoped chunk IDs (SQLiteStore itself enforces
        # globally unique chunk IDs in its local chunk table).
        self.store.list_document_chunks = lambda: chunks
        self.vectors.upsert_vectors([
            VectorRecord(
                "doc-a", "shared-chunk", self.embedding.space,
                (1.0, 0.0), text="first chunk",
            ),
            VectorRecord(
                "orphan-doc", "shared-chunk", self.embedding.space,
                (0.0, 1.0), text="orphan chunk",
            ),
        ])

        report = self.rag.audit_vector_consistency(repair=True)
        self.assertEqual(report.missing_vectors, ("shared-chunk", "shared-chunk"))
        self.assertEqual(report.orphan_vectors, ("shared-chunk",))
        self.assertEqual(
            report.missing_vector_identities,
            (("doc-b", "shared-chunk"), ("doc-c", "shared-chunk")),
        )
        self.assertEqual(report.orphan_vector_identities, (("orphan-doc", "shared-chunk"),))
        self.assertEqual(
            set(report.repaired_documents), {"doc-b", "doc-c", "orphan-doc"}
        )
        self.assertEqual(report.remaining_missing_vectors, ())
        self.assertEqual(report.remaining_orphan_vectors, ())
        self.assertEqual(report.remaining_missing_vector_identities, ())
        self.assertEqual(report.remaining_orphan_vector_identities, ())
        self.assertTrue(report.is_consistent)
        remaining = self.vectors.list_vectors(space=self.embedding.space)
        self.assertEqual(
            {(row["document_id"], row["chunk_id"]) for row in remaining},
            {
                ("doc-a", "shared-chunk"),
                ("doc-b", "shared-chunk"),
                ("doc-c", "shared-chunk"),
            },
        )

    def test_repair_replays_pending_outbox_before_audit(self):
        self.embedding.failures = 1
        report = self.rag.add_document(Document("pending-doc", "pending vector work"))
        self.assertIn("embedding", report.provider_errors)
        self.assertEqual(self.rag.vector_sync_status()["pending"], 1)

        audit = self.rag.audit_vector_consistency(repair=True)
        self.assertEqual(audit.pending_sync, 0)
        self.assertTrue(audit.is_consistent)
        self.assertEqual(audit.remaining_missing_vectors, ())

    def test_failed_repair_is_reported_and_issue_remains(self):
        self._add("unrepairable", "vector needs repair")
        self.vectors.delete_document("unrepairable", space=self.embedding.space)
        self.embedding.failures = 1

        report = self.rag.audit_vector_consistency(repair=True)
        self.assertIn("unrepairable", report.repair_errors)
        self.assertEqual(len(report.remaining_missing_vectors), 1)
        self.assertFalse(report.is_consistent)

    def test_repair_refuses_a_different_embedding_space(self):
        other = EmbeddingSpace("test", "different-model", "1", 2)
        with self.assertRaisesRegex(ValueError, "configured embedding provider"):
            self.rag.audit_vector_consistency(space=other, repair=True)

    def test_invalid_audit_limit_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "limit"):
            self.rag.audit_vector_consistency(limit=True)


if __name__ == "__main__":
    unittest.main()
