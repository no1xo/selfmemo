import unittest

from selfmemo import (Document, EmbeddingSpace, EvaluationDataset, EvaluationQuery, RAGEngine, SQLiteStore, SQLiteVectorStore)


class DeterministicEmbedding:
    def __init__(self, model, dimensions=2, failures=()):
        self.space = EmbeddingSpace("test", model, "1", dimensions)
        self.failures = set(failures)

    def embed(self, texts):
        if any(marker in text for marker in self.failures for text in texts):
            raise RuntimeError("injected target embedding failure")
        if self.space.dimensions == 2:
            return [(1.0, 0.0) for _ in texts]
        return [(0.0, 1.0, 0.0) for _ in texts]


class EmbeddingMigrationTests(unittest.TestCase):
    def setUp(self):
        self.store = SQLiteStore()
        self.vectors = SQLiteVectorStore()
        self.source = DeterministicEmbedding("source-model", 2)
        self.target = DeterministicEmbedding("target-model", 3)
        self.rag = RAGEngine(
            self.store, embedding_provider=self.source, vector_store=self.vectors
        )

    def tearDown(self):
        self.vectors.close()
        self.store.close()

    def _seed(self):
        self.assertFalse(self.rag.add_document(
            Document("doc-a", "alpha document content for migration"),
            chunk_size=12, overlap=2,
        ).provider_errors)
        self.assertFalse(self.rag.add_document(
            Document("doc-b", "beta document content for migration"),
            chunk_size=12, overlap=2,
        ).provider_errors)

    def test_dry_run_is_read_only(self):
        self._seed()
        report = self.rag.migrate_embedding_space(self.target, dry_run=True)
        self.assertTrue(report.dry_run)
        self.assertEqual(report.documents_total, 2)
        self.assertGreater(report.chunks_total, 2)
        self.assertEqual(report.documents_migrated, ())
        self.assertIsNone(report.verification)
        self.assertEqual(self.vectors.list_vectors(space=self.target.space), [])
        self.assertEqual(len(self.vectors.list_vectors(space=self.source.space)),
                         report.chunks_total)

    def test_migration_copies_all_chunks_and_keeps_source_for_rollback(self):
        self._seed()
        report = self.rag.migrate_embedding_space(
            self.target, batch_size=1, dry_run=False
        )
        self.assertTrue(report.successful)
        self.assertEqual(set(report.documents_migrated), {"doc-a", "doc-b"})
        self.assertEqual(report.verification.missing_vectors, ())
        self.assertEqual(report.verification.orphan_vectors, ())
        self.assertEqual(len(self.vectors.list_vectors(space=self.target.space)),
                         report.chunks_total)
        self.assertEqual(len(self.vectors.list_vectors(space=self.source.space)),
                         report.chunks_total)
        self.assertEqual(self.store.get_active_embedding_space(), None)

    def test_source_and_target_spaces_are_benchmarked_on_same_dataset(self):
        self._seed()
        migrated = self.rag.migrate_embedding_space(self.target, dry_run=False)
        self.assertTrue(migrated.successful)
        dataset = EvaluationDataset((
            EvaluationQuery("q-alpha", "alpha query", ("doc-a",)),
            EvaluationQuery("q-beta", "beta query", ("doc-b",)),
        ), name="migration-quality")
        reports = self.rag.compare_embedding_spaces(
            dataset, self.source, self.target, k=2
        )
        self.assertEqual(len(reports), 2)
        self.assertEqual(
            {report.dataset_name for report in reports.values()},
            {"migration-quality"},
        )
        self.assertTrue(all(report.metrics.query_count == 2 for report in reports.values()))

    def test_cutover_is_persisted_and_rollback_is_verified(self):
        self._seed()
        migrated = self.rag.migrate_embedding_space(self.target, dry_run=False)
        self.assertTrue(migrated.successful)

        cutover = self.rag.cutover_embedding_space(self.target)
        self.assertTrue(cutover.is_consistent)
        self.assertEqual(self.store.get_active_embedding_space(), self.target.space)
        self.assertEqual(self.rag.embedding_provider.space, self.target.space)
        with self.assertRaisesRegex(ValueError, "persisted active"):
            RAGEngine(self.store, embedding_provider=self.source, vector_store=self.vectors)

        restarted = RAGEngine(
            self.store, embedding_provider=self.target, vector_store=self.vectors
        )
        self.assertEqual(restarted.search_semantic("query")[0].source, "sqlite-vector")

        rollback = restarted.rollback_embedding_space(self.source)
        self.assertTrue(rollback.is_consistent)
        self.assertEqual(self.store.get_active_embedding_space(), self.source.space)
        self.assertEqual(restarted.embedding_provider.space, self.source.space)

    def test_partial_migration_reports_errors_and_cutover_is_refused(self):
        self._seed()
        failing = DeterministicEmbedding("failing-target", 3, failures={"beta"})
        report = self.rag.migrate_embedding_space(failing, dry_run=False)
        self.assertFalse(report.successful)
        self.assertTrue(report.errors)
        self.assertFalse(report.verification.is_consistent)
        with self.assertRaisesRegex(RuntimeError, "cutover refused"):
            self.rag.cutover_embedding_space(failing)
        self.assertIsNone(self.store.get_active_embedding_space())

    def test_migration_refuses_target_with_pending_outbox(self):
        self._seed()
        self.store.upsert_document_with_outbox(
            Document("pending-target", "pending target namespace"),
            [], self.target.space,
        )
        with self.assertRaisesRegex(RuntimeError, "pending outbox"):
            self.rag.migrate_embedding_space(self.target, dry_run=False)

    def test_invalid_batch_size_and_same_space_are_rejected(self):
        with self.assertRaisesRegex(ValueError, "differ"):
            self.rag.migrate_embedding_space(self.source, dry_run=False)
        with self.assertRaisesRegex(ValueError, "batch_size"):
            self.rag.migrate_embedding_space(self.target, batch_size=True)


if __name__ == "__main__":
    unittest.main()
