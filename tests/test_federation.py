import unittest

from selfmemo import (
    BackendDescriptor, BackendRegistry, Document, EmbeddingSpace, RAGEngine,
    SearchResult, VectorRecord, SQLiteStore, SQLiteVectorStore,
)
from selfmemo.federation import (
    FederatedSearchError, FederatedVectorStore, ReplicaSyncError,
    ReplicatedVectorStore, VectorBackendRouter,
)


SPACE = EmbeddingSpace("test", "tiny", "v1", 2)
QUERY = (1.0, 0.0)
RECORD = VectorRecord("doc", "chunk", SPACE, QUERY, {}, "text")


class FakeVectorStore:
    def __init__(self, results=None, *, fail_search=0, fail_upsert=0, fail_delete=0):
        self.results = list(results or [])
        self.fail_search = fail_search
        self.fail_upsert = fail_upsert
        self.fail_delete = fail_delete
        self.upserts = []
        self.deletes = []
        self.search_calls = 0

    def search_vectors(self, query_vector, *, space, limit=5):
        self.search_calls += 1
        if self.fail_search:
            self.fail_search -= 1
            raise ConnectionError("search unavailable")
        return self.results[:limit]

    def upsert_vectors(self, records):
        if self.fail_upsert:
            self.fail_upsert -= 1
            raise ConnectionError("write unavailable")
        self.upserts.extend(records)

    def delete_document(self, document_id, *, space=None):
        if self.fail_delete:
            self.fail_delete -= 1
            raise ConnectionError("delete unavailable")
        self.deletes.append((document_id, space))
        return 1


def register(registry, backend_id, provider, *, role="independent", priority=100):
    registry.register(
        BackendDescriptor(
            backend_id, "vector", "fake", "local", role=role, priority=priority
        ),
        provider,
    )


class FederatedVectorStoreTests(unittest.TestCase):
    def setUp(self):
        self.registry = BackendRegistry()
        self.a = FakeVectorStore([
            SearchResult("doc-a", "chunk-a", "A", 0.99, source="a"),
            SearchResult("doc-b", "chunk-b", "B", 0.5, source="a"),
        ])
        self.b = FakeVectorStore([
            SearchResult("doc-b", "chunk-b", "B", 0.99, source="b"),
            SearchResult("doc-a", "chunk-a", "A", 0.5, source="b"),
        ])
        register(self.registry, "a", self.a, priority=10)
        register(self.registry, "b", self.b, priority=20)

    def test_federated_rrf_deduplicates_and_combines_n_way_ranks(self):
        federated = FederatedVectorStore(self.registry)
        results, report = federated.search_with_report(QUERY, space=SPACE, limit=5)
        self.assertEqual([item.chunk_id for item in results], ["chunk-a", "chunk-b"])
        self.assertAlmostEqual(results[0].score, results[1].score)
        self.assertEqual(results[0].source, "federated:a,b")
        self.assertEqual(report.successful_backends, ("a", "b"))
        self.assertFalse(report.partial)
        self.assertEqual(report.candidate_counts, (("a", 2), ("b", 2)))

    def test_backend_weights_change_federated_ranking(self):
        self.a.results = [
            SearchResult("a", "a", "A", 0.1),
            SearchResult("b", "b", "B", 0.1),
        ]
        self.b.results = [
            SearchResult("b", "b", "B", 0.9),
            SearchResult("a", "a", "A", 0.9),
        ]
        result = FederatedVectorStore(
            self.registry, backend_weights={"a": 4.0, "b": 1.0}
        ).search_vectors(QUERY, space=SPACE)
        self.assertEqual(result[0].document_id, "a")

    def test_partial_backend_failure_returns_successful_results_and_report(self):
        self.b.fail_search = 1
        results, report = FederatedVectorStore(self.registry).search_with_report(
            QUERY, space=SPACE
        )
        self.assertTrue(results)
        self.assertTrue(report.partial)
        self.assertEqual(report.successful_backends, ("a",))
        self.assertEqual(report.failures[0].backend_id, "b")

    def test_all_backend_failures_raise_with_report(self):
        self.a.fail_search = 1
        self.b.fail_search = 1
        federated = FederatedVectorStore(self.registry)
        with self.assertRaises(FederatedSearchError) as caught:
            federated.search_vectors(QUERY, space=SPACE)
        self.assertEqual(len(caught.exception.report.failures), 2)
        self.assertEqual(federated.last_report, caught.exception.report)

    def test_replica_role_is_excluded_from_federation_by_default(self):
        replica = FakeVectorStore([
            SearchResult("duplicate", "same", "same", 1.0)
        ])
        register(self.registry, "replica", replica, role="replica")
        results = FederatedVectorStore(self.registry).search_vectors(QUERY, space=SPACE)
        self.assertNotIn("replica", [part for item in results for part in item.source.split(":")[-1].split(",")])
        self.assertEqual(replica.search_calls, 0)

    def test_explicit_backend_selection_can_include_replica(self):
        replica = FakeVectorStore([])
        register(self.registry, "replica", replica, role="replica")
        federated = FederatedVectorStore(self.registry, backend_ids=["replica"])
        federated.search_vectors(QUERY, space=SPACE)
        self.assertEqual(replica.search_calls, 1)

    def test_invalid_backend_configuration_and_limits_are_rejected(self):
        with self.assertRaisesRegex(ValueError, "at least one"):
            FederatedVectorStore(BackendRegistry())
        with self.assertRaisesRegex(ValueError, "duplicates"):
            FederatedVectorStore(self.registry, backend_ids=["a", "a"])
        with self.assertRaisesRegex(ValueError, "candidate_limit"):
            FederatedVectorStore(self.registry).search_with_report(
                QUERY, space=SPACE, limit=5, candidate_limit=4
            )
        with self.assertRaisesRegex(ValueError, "positive"):
            FederatedVectorStore(self.registry, rrf_k=0)


class VectorBackendRouterTests(unittest.TestCase):
    def setUp(self):
        self.registry = BackendRegistry()
        self.primary = FakeVectorStore([
            SearchResult("primary", "p", "P", 1.0)
        ])
        self.replica = FakeVectorStore([
            SearchResult("replica", "r", "R", 1.0)
        ])
        register(self.registry, "primary", self.primary, role="primary", priority=1)
        register(self.registry, "replica", self.replica, role="replica", priority=1)

    def test_primary_first_then_replica_read_fallback(self):
        router = VectorBackendRouter(self.registry, failure_threshold=1)
        self.primary.fail_search = 1
        results = router.search_vectors(QUERY, space=SPACE)
        self.assertEqual(results[0].document_id, "replica")
        self.assertTrue(results[0].source.startswith("routed:replica:"))
        self.assertEqual(router.health()[0].state, "open")

    def test_writes_never_fail_over_to_replica(self):
        router = VectorBackendRouter(self.registry, failure_threshold=1)
        self.primary.fail_upsert = 1
        with self.assertRaisesRegex(ConnectionError, "write unavailable"):
            router.upsert_vectors([RECORD])
        self.assertEqual(self.replica.upserts, [])
        self.assertEqual(router.health()[0].state, "open")

    def test_circuit_breaker_cooldown_and_half_open_recovery(self):
        now = [100.0]
        router = VectorBackendRouter(
            self.registry, failure_threshold=1,
            recovery_timeout_seconds=10, clock=lambda: now[0],
        )
        self.primary.fail_search = 1
        router.search_vectors(QUERY, space=SPACE)
        self.assertEqual(self.primary.search_calls, 1)
        router.search_vectors(QUERY, space=SPACE)
        self.assertEqual(self.primary.search_calls, 1)
        now[0] += 10
        self.primary.results = [SearchResult("recovered", "x", "X", 1.0)]
        results = router.search_vectors(QUERY, space=SPACE)
        self.assertEqual(results[0].document_id, "recovered")
        self.assertEqual(router.health()[0].state, "closed")

    def test_router_rejects_invalid_circuit_configuration(self):
        with self.assertRaisesRegex(ValueError, "failure_threshold"):
            VectorBackendRouter(self.registry, failure_threshold=0)
        with self.assertRaisesRegex(ValueError, "recovery_timeout"):
            VectorBackendRouter(self.registry, recovery_timeout_seconds=0)


class ReplicatedVectorStoreTests(unittest.TestCase):
    def setUp(self):
        self.registry = BackendRegistry()
        self.primary = FakeVectorStore()
        self.replica_a = FakeVectorStore()
        self.replica_b = FakeVectorStore()
        register(self.registry, "primary", self.primary, role="primary", priority=1)
        register(self.registry, "replica-a", self.replica_a, role="replica", priority=1)
        register(self.registry, "replica-b", self.replica_b, role="replica", priority=2)
        self.store = ReplicatedVectorStore(self.registry)

    def test_upsert_is_written_to_primary_and_all_replicas(self):
        self.store.upsert_vectors([RECORD])
        self.assertEqual(len(self.primary.upserts), 1)
        self.assertEqual(len(self.replica_a.upserts), 1)
        self.assertEqual(len(self.replica_b.upserts), 1)

    def test_replica_failure_is_reported_after_primary_commit(self):
        self.replica_b.fail_upsert = 1
        with self.assertRaises(ReplicaSyncError) as caught:
            self.store.upsert_vectors([RECORD])
        self.assertEqual(len(self.primary.upserts), 1)
        self.assertEqual(len(self.replica_a.upserts), 1)
        self.assertIn("replica-b", caught.exception.failures)

    def test_replica_failure_is_repaired_by_idempotent_replay(self):
        self.replica_b.fail_upsert = 1
        with self.assertRaises(ReplicaSyncError):
            self.store.upsert_vectors([RECORD])
        self.store.upsert_vectors([RECORD])
        self.assertEqual(len(self.primary.upserts), 2)
        self.assertEqual(len(self.replica_a.upserts), 2)
        self.assertEqual(len(self.replica_b.upserts), 1)

    def test_delete_reaches_primary_and_replicas(self):
        deleted = self.store.delete_document("doc", space=SPACE)
        self.assertEqual(deleted, 1)
        self.assertEqual(len(self.primary.deletes), 1)
        self.assertEqual(len(self.replica_a.deletes), 1)
        self.assertEqual(len(self.replica_b.deletes), 1)

    def test_delete_replica_failure_is_reported(self):
        self.replica_a.fail_delete = 1
        with self.assertRaises(ReplicaSyncError) as caught:
            self.store.delete_document("doc", space=SPACE)
        self.assertIn("replica-a", caught.exception.failures)
        self.assertEqual(len(self.primary.deletes), 1)

    def test_replicated_store_replays_replica_failure_through_sqlite_outbox(self):
        class Embeddings:
            space = SPACE
            def embed(self, texts):
                return [QUERY for _ in texts]

        class FailOnceStore:
            def __init__(self):
                self.backend = SQLiteVectorStore()
                self.failed = False
            def upsert_vectors(self, records):
                if not self.failed:
                    self.failed = True
                    raise ConnectionError("replica temporarily unavailable")
                self.backend.upsert_vectors(records)
            def search_vectors(self, *args, **kwargs):
                return self.backend.search_vectors(*args, **kwargs)
            def delete_document(self, *args, **kwargs):
                return self.backend.delete_document(*args, **kwargs)
            def list_vectors(self, **kwargs):
                return self.backend.list_vectors(**kwargs)
            def close(self):
                self.backend.close()

        documents = SQLiteStore()
        primary = SQLiteVectorStore()
        replica = FailOnceStore()
        registry = BackendRegistry()
        register(registry, "primary", primary, role="primary", priority=1)
        register(registry, "replica", replica, role="replica", priority=1)
        replicated = ReplicatedVectorStore(registry)
        rag = RAGEngine(
            documents, embedding_provider=Embeddings(), vector_store=replicated
        )
        try:
            report = rag.add_document(Document("replicated-doc", "durable replica test"))
            self.assertIn("vector", report.provider_errors)
            self.assertEqual(rag.vector_sync_status()["pending"], 1)
            replay = rag.reconcile_pending()
            self.assertEqual(replay["succeeded"], 1)
            self.assertEqual(rag.vector_sync_status()["pending"], 0)
            self.assertTrue(rag.audit_vector_consistency().is_consistent)
            self.assertEqual(len(primary.list_vectors(space=SPACE)), 1)
            self.assertEqual(len(replica.list_vectors(space=SPACE)), 1)
        finally:
            documents.close()
            primary.close()
            replica.close()


if __name__ == "__main__":
    unittest.main()
