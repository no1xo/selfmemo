import unittest

from selfmemo import (
    BackendDescriptor, BackendRegistry, Document, SearchResult, SQLBackendRouter,
    SQLLease, SQLLeaseCoordinator, FederatedSQLSearch, FederatedSQLSearchError,
)


def register(registry, backend_id, provider, *, role="independent", priority=100):
    registry.register(
        BackendDescriptor(
            backend_id, "sql", "fake-sql", "remote", role=role, priority=priority
        ),
        provider,
    )


class FakeSQLStore:
    def __init__(self, results=None, *, fail_search=0, fail_get=0, fail_write=0):
        self.results = list(results or [])
        self.fail_search = fail_search
        self.fail_get = fail_get
        self.fail_write = fail_write
        self.search_calls = 0
        self.get_calls = 0
        self.writes = []
        self.deletes = []

    def search(self, query, *, limit=5):
        self.search_calls += 1
        if self.fail_search:
            self.fail_search -= 1
            raise ConnectionError("SQL search unavailable")
        return self.results[:limit]

    def get_document(self, document_id):
        self.get_calls += 1
        if self.fail_get:
            self.fail_get -= 1
            raise ConnectionError("SQL read unavailable")
        return Document(document_id, "stored document")

    def upsert_document(self, document, chunks):
        if self.fail_write:
            self.fail_write -= 1
            raise ConnectionError("SQL write unavailable")
        self.writes.append((document, list(chunks)))

    def delete_document(self, document_id):
        if self.fail_write:
            self.fail_write -= 1
            raise ConnectionError("SQL delete unavailable")
        self.deletes.append(document_id)
        return True

    def vector_sync_status(self):
        return {"pending": 3, "attempts": 1}


class FederatedSQLSearchTests(unittest.TestCase):
    def setUp(self):
        self.registry = BackendRegistry()
        self.alpha = FakeSQLStore([
            SearchResult("doc-a", "chunk-a", "A", 1.0, source="postgresql-like"),
            SearchResult("doc-b", "chunk-b", "B", 0.5, source="mysql-like"),
        ])
        self.beta = FakeSQLStore([
            SearchResult("doc-b", "chunk-b", "B", 0.99, source="mysql-like"),
            SearchResult("doc-a", "chunk-a", "A", 0.2, source="postgresql-like"),
        ])
        register(self.registry, "alpha", self.alpha, priority=10)
        register(self.registry, "beta", self.beta, priority=20)

    def test_rrf_fuses_incomparable_sql_scores_and_deduplicates(self):
        search = FederatedSQLSearch(self.registry)
        results, report = search.search_with_report("query", limit=5)
        self.assertEqual([item.chunk_id for item in results], ["chunk-a", "chunk-b"])
        self.assertAlmostEqual(results[0].score, results[1].score)
        self.assertEqual(results[0].source, "federated-sql:alpha,beta")
        self.assertEqual(report.successful_backends, ("alpha", "beta"))
        self.assertFalse(report.partial)

    def test_weighted_rrf_changes_backend_influence(self):
        self.alpha.results = [
            SearchResult("a", "a", "A", 0.1), SearchResult("b", "b", "B", 0.1)
        ]
        self.beta.results = [
            SearchResult("b", "b", "B", 0.9), SearchResult("a", "a", "A", 0.9)
        ]
        results = FederatedSQLSearch(
            self.registry, backend_weights={"alpha": 4.0, "beta": 1.0}
        ).search("query")
        self.assertEqual(results[0].document_id, "a")

    def test_partial_failure_keeps_successful_backend_results(self):
        self.beta.fail_search = 1
        results, report = FederatedSQLSearch(self.registry).search_with_report("query")
        self.assertTrue(results)
        self.assertTrue(report.partial)
        self.assertEqual(report.successful_backends, ("alpha",))
        self.assertEqual(report.failures[0].backend_id, "beta")

    def test_all_backend_failures_raise_report(self):
        self.alpha.fail_search = self.beta.fail_search = 1
        search = FederatedSQLSearch(self.registry)
        with self.assertRaises(FederatedSQLSearchError) as caught:
            search.search("query")
        self.assertEqual(len(caught.exception.report.failures), 2)
        self.assertEqual(search.last_report, caught.exception.report)

    def test_replica_excluded_by_default_and_can_be_explicitly_selected(self):
        replica = FakeSQLStore([SearchResult("r", "r", "R", 1.0)])
        register(self.registry, "replica", replica, role="replica")
        FederatedSQLSearch(self.registry).search("query")
        self.assertEqual(replica.search_calls, 0)
        FederatedSQLSearch(self.registry, backend_ids=["replica"]).search("query")
        self.assertEqual(replica.search_calls, 1)

    def test_configuration_and_query_validation(self):
        with self.assertRaisesRegex(ValueError, "at least one"):
            FederatedSQLSearch(BackendRegistry())
        with self.assertRaisesRegex(ValueError, "duplicates"):
            FederatedSQLSearch(self.registry, backend_ids=["alpha", "alpha"])
        with self.assertRaisesRegex(ValueError, "non-empty"):
            FederatedSQLSearch(self.registry).search("   ")
        with self.assertRaisesRegex(ValueError, "candidate_limit"):
            FederatedSQLSearch(self.registry).search_with_report(
                "query", limit=5, candidate_limit=4
            )


class SQLBackendRouterTests(unittest.TestCase):
    def setUp(self):
        self.registry = BackendRegistry()
        self.primary = FakeSQLStore([SearchResult("p", "p", "P", 1.0)])
        self.replica = FakeSQLStore([SearchResult("r", "r", "R", 1.0)])
        register(self.registry, "primary", self.primary, role="primary", priority=1)
        register(self.registry, "replica", self.replica, role="replica", priority=1)

    def test_primary_read_and_replica_fallback(self):
        router = SQLBackendRouter(self.registry, failure_threshold=1)
        self.primary.fail_search = 1
        result = router.search("query")
        self.assertEqual(result[0].document_id, "r")
        self.assertTrue(result[0].source.startswith("routed:replica:"))
        self.assertEqual(router.health()[0]["state"], "open")

    def test_get_document_falls_back_but_writes_do_not(self):
        router = SQLBackendRouter(self.registry, failure_threshold=1)
        self.primary.fail_get = 1
        self.assertEqual(router.get_document("doc").text, "stored document")
        self.primary.fail_write = 1
        with self.assertRaisesRegex(ConnectionError, "SQL write unavailable"):
            router.upsert_document(Document("doc", "text"), [])
        self.assertEqual(self.replica.writes, [])

    def test_non_transient_query_errors_do_not_fail_over_or_open_circuit(self):
        self.primary.search = lambda query, *, limit=5: (_ for _ in ()).throw(ValueError("bad query"))
        router = SQLBackendRouter(self.registry, failure_threshold=1)
        with self.assertRaisesRegex(ValueError, "bad query"):
            router.search("query")
        self.assertEqual(self.replica.search_calls, 0)
        self.assertEqual(router.health()[0]["state"], "closed")

    def test_invalid_search_arguments_are_rejected_before_backend_calls(self):
        router = SQLBackendRouter(self.registry)
        with self.assertRaises(TypeError):
            router.search(None)
        with self.assertRaises(ValueError):
            router.search("query", limit=True)
        self.assertEqual(self.primary.search_calls, 0)
        self.assertEqual(self.replica.search_calls, 0)

    def test_optional_sql_capabilities_delegate_to_primary(self):
        router = SQLBackendRouter(self.registry)
        self.assertEqual(router.vector_sync_status(), {"pending": 3, "attempts": 1})

    def test_circuit_breaker_cooldown_and_half_open_probe(self):
        now = [50.0]
        router = SQLBackendRouter(
            self.registry, failure_threshold=1, recovery_timeout_seconds=5,
            clock=lambda: now[0],
        )
        self.primary.fail_search = 1
        router.search("query")
        self.assertEqual(self.primary.search_calls, 1)
        router.search("query")
        self.assertEqual(self.primary.search_calls, 1)
        now[0] += 5
        result = router.search("query")
        self.assertEqual(result[0].document_id, "p")
        self.assertEqual(router.health()[0]["state"], "closed")


class SQLLeaseCoordinatorTests(unittest.TestCase):
    class LeaseBackend:
        def __init__(self):
            self.active = None
            self.token = 0
        def acquire_coordination_lease(self, name, owner, *, ttl_seconds):
            if self.active is not None and self.active[0] != owner:
                return None
            if self.active is None:
                self.token += 1
            self.active = (owner, self.token)
            return {"lease_name": name, "owner_id": owner, "fencing_token": self.token}
        def renew_coordination_lease(self, name, owner, token, *, ttl_seconds):
            return self.active == (owner, token)
        def release_coordination_lease(self, name, owner, token):
            if self.active != (owner, token):
                return False
            self.active = None
            return True

    def test_only_one_owner_acquires_and_fencing_token_is_checked(self):
        backend = self.LeaseBackend()
        first = SQLLeaseCoordinator(backend, owner_id="worker-a")
        second = SQLLeaseCoordinator(backend, owner_id="worker-b")
        lease = first.acquire("rag-reconcile", ttl_seconds=15)
        self.assertIsInstance(lease, SQLLease)
        self.assertIsNone(second.acquire("rag-reconcile", ttl_seconds=15))
        self.assertTrue(first.renew(lease, ttl_seconds=15))
        with self.assertRaisesRegex(ValueError, "belong"):
            second.release(lease)
        self.assertTrue(first.release(lease))
        next_lease = second.acquire("rag-reconcile", ttl_seconds=15)
        self.assertGreater(next_lease.fencing_token, lease.fencing_token)

    def test_coordinator_validates_provider_and_lease_owner(self):
        with self.assertRaisesRegex(TypeError, "does not support"):
            SQLLeaseCoordinator(object(), owner_id="worker")
        coordinator = SQLLeaseCoordinator(self.LeaseBackend(), owner_id="worker")
        with self.assertRaisesRegex(ValueError, "belong"):
            coordinator.renew(SQLLease("lease", "other", 1))


if __name__ == "__main__":
    unittest.main()
