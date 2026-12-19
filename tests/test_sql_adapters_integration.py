"""Live SQL adapter integration tests, enabled by the CI service job."""
import os
import unittest
import uuid
from concurrent.futures import ThreadPoolExecutor

from selfmemo import (BackendDescriptor, BackendRegistry, Chunk, Document, EmbeddingSpace, FederatedSQLSearch, MariaDBStore, MySQLStore, PostgreSQLStore, SQLLeaseCoordinator, SQLReplicationEngine)


ENABLED = os.environ.get("SELFMEMO_SQL_INTEGRATION") == "1"


@unittest.skipUnless(ENABLED, "requires the dedicated PostgreSQL/MySQL/MariaDB CI services")
class LiveSQLAdapterIntegrationTests(unittest.TestCase):
    def _exercise(self, store, peer):
        try:
            doc_id = "integration-sql-adapter"
            store.upsert_document(
                Document(doc_id, "database adapter transactional persistence"),
                [Chunk(doc_id + "-chunk", doc_id, "database adapter transactional persistence", 0,
                       {"integration": True})],
            )
            self.assertEqual(store.get_document(doc_id).text,
                             "database adapter transactional persistence")
            results = store.search("database transactional")
            self.assertEqual([result.document_id for result in results], [doc_id])
            self.assertEqual(results[0].score, 1.0)
            native = store.search_native("transactional persistence", limit=5)
            self.assertEqual([result.document_id for result in native], [doc_id])
            store.upsert_document(
                Document(doc_id, "replacement content"),
                [Chunk(doc_id + "-replacement", doc_id, "replacement content", 0)],
            )
            self.assertEqual(store.search("transactional"), [])
            self.assertEqual([r.chunk_id for r in store.search("replacement")],
                             [doc_id + "-replacement"])
            self.assertTrue(store.delete_document(doc_id))
            self.assertIsNone(store.get_document(doc_id))

            # Multiple pooled leases can execute independent reads concurrently.
            store.upsert_document(
                Document(doc_id, "parallel pooled reads"),
                [Chunk(doc_id + "-parallel", doc_id, "parallel pooled reads", 0)],
            )
            with ThreadPoolExecutor(max_workers=4) as executor:
                results = list(executor.map(lambda _: store.get_document(doc_id), range(12)))
            self.assertTrue(all(item is not None and item.text == "parallel pooled reads"
                                for item in results))

            # Document mutations and outbox intents share one SQL transaction.
            space = EmbeddingSpace("integration", "test-model", "v1", 3)
            item_id, revision = store.upsert_document_with_outbox(
                Document(doc_id, "durable outbox write"),
                [Chunk(doc_id + "-outbox", doc_id, "durable outbox write", 0)],
                space,
            )
            pending = store.pending_vector_sync(space=space)
            self.assertEqual(len(pending), 1)
            self.assertEqual((pending[0]["id"], pending[0]["revision"]), (item_id, revision))
            self.assertTrue(store.fail_vector_sync(item_id, revision, "transient vector failure"))
            self.assertEqual(store.vector_sync_status()["attempts"], 1)
            self.assertTrue(store.complete_vector_sync(item_id, revision))
            self.assertEqual(store.vector_sync_status()["pending"], 0)

            store.set_active_embedding_space(space)
            self.assertEqual(store.get_active_embedding_space(), space)
            deleted, tombstone_id, tombstone_revision = store.delete_document_with_outbox(doc_id, space)
            self.assertTrue(deleted)
            tombstones = store.pending_vector_sync(space=space)
            self.assertEqual(len(tombstones), 1)
            self.assertEqual(tombstones[0]["operation"], "delete")
            self.assertEqual((tombstones[0]["id"], tombstones[0]["revision"]),
                             (tombstone_id, tombstone_revision))
            self.assertTrue(store.complete_vector_sync(tombstone_id, tombstone_revision))
            # Separate provider instances contend through the shared database row.
            lease_name = "integration-" + uuid.uuid4().hex
            first = SQLLeaseCoordinator(store, owner_id="worker-a")
            second = SQLLeaseCoordinator(peer, owner_id="worker-b")
            with ThreadPoolExecutor(max_workers=2) as executor:
                leases = list(executor.map(
                    lambda coordinator: coordinator.acquire(lease_name, ttl_seconds=20),
                    (first, second),
                ))
            winners = [(coordinator, lease) for coordinator, lease in zip((first, second), leases)
                       if lease is not None]
            self.assertEqual(len(winners), 1)
            winner, lease = winners[0]
            loser = second if winner is first else first
            self.assertIsNone(loser.acquire(lease_name, ttl_seconds=20))
            self.assertTrue(winner.renew(lease, ttl_seconds=20))
            self.assertTrue(winner.release(lease))
            successor = loser.acquire(lease_name, ttl_seconds=20)
            self.assertIsNotNone(successor)
            self.assertGreater(successor.fencing_token, lease.fencing_token)
            self.assertTrue(loser.release(successor))
        finally:
            peer.close()
            store.close()

    def test_federated_search_across_postgresql_mysql_and_mariadb(self):
        stores = {
            "postgres": PostgreSQLStore.connect_postgresql(
                host="127.0.0.1", port=5432, database="selfmemo_test",
                user="postgres", password="selfmemo-test-password", timeout_seconds=10,
                connect_kwargs={"ssl_context": False},
            ),
            "mysql": MySQLStore.connect_mysql(
                host="127.0.0.1", port=3306, database="selfmemo_test",
                user="selfmemo", password="selfmemo-test-password", timeout_seconds=10,
            ),
            "mariadb": MariaDBStore.connect_mysql(
                host="127.0.0.1", port=3307, database="selfmemo_test",
                user="selfmemo", password="selfmemo-test-password", timeout_seconds=10,
                dialect="mariadb",
            ),
        }
        registry = BackendRegistry()
        suffix = uuid.uuid4().hex
        documents = {}
        try:
            for priority, (backend_id, store) in enumerate(stores.items(), start=1):
                registry.register(
                    BackendDescriptor(
                        backend_id, "sql", backend_id, "remote",
                        role="independent", priority=priority,
                    ),
                    store,
                )
                doc_id = "federated-" + backend_id + "-" + suffix
                documents[backend_id] = doc_id
                text = "federated lexical retrieval across SQL engines"
                store.upsert_document(
                    Document(doc_id, text, {"backend": backend_id}),
                    [Chunk(doc_id + "-chunk", doc_id, text, 0)],
                )
            results, report = FederatedSQLSearch(registry).search_with_report(
                "federated lexical", limit=10
            )
            self.assertEqual(set(report.successful_backends), set(stores))
            self.assertFalse(report.partial)
            self.assertEqual({item.document_id for item in results}, set(documents.values()))
            self.assertEqual(len(results), 3)
            native_results = FederatedSQLSearch(
                registry, search_method="search_native"
            ).search("federated lexical", limit=10)
            self.assertEqual({item.document_id for item in native_results}, set(documents.values()))
            self.assertEqual(len(native_results), 3)
        finally:
            for backend_id, store in stores.items():
                doc_id = documents.get(backend_id)
                if doc_id:
                    store.delete_document(doc_id)
                store.close()

    def test_durable_sql_replication_and_native_fulltext(self):
        primary = PostgreSQLStore.connect_postgresql(
            host="127.0.0.1", port=5432, database="selfmemo_test",
            user="postgres", password="selfmemo-test-password", timeout_seconds=10,
            connect_kwargs={"ssl_context": False},
        )
        replica = MySQLStore.connect_mysql(
            host="127.0.0.1", port=3306, database="selfmemo_test",
            user="selfmemo", password="selfmemo-test-password", timeout_seconds=10,
        )
        registry = BackendRegistry()
        registry.register(BackendDescriptor(
            "primary-pg", "sql", "postgresql", "remote", role="primary", priority=1,
        ), primary)
        registry.register(BackendDescriptor(
            "replica-mysql", "sql", "mysql", "remote", role="replica", priority=2,
        ), replica)
        engine = SQLReplicationEngine(registry)
        doc_id = "replication-" + uuid.uuid4().hex
        document = Document(doc_id, "transactional durable replication architecture")
        chunks = [Chunk(doc_id + "-chunk", doc_id,
                        "transactional durable replication architecture", 0)]
        try:
            queued = engine.upsert(document, chunks)
            self.assertEqual([item[0] for item in queued], ["replica-mysql"])
            first_revision = queued[0][2]
            revised = Document(doc_id, "transactional durable replication architecture revised")
            revised_chunks = [Chunk(doc_id + "-chunk", doc_id,
                                    "transactional durable replication architecture revised", 0)]
            latest = engine.upsert(revised, revised_chunks)
            pending = primary.pending_replication()
            self.assertEqual(len(pending), 1)
            self.assertGreater(pending[0]["revision"], first_revision)
            self.assertEqual(pending[0]["operation"], "upsert")
            report = engine.reconcile_pending()
            self.assertEqual((report.scanned, report.replicated, report.failed), (1, 1, 0))
            self.assertEqual(replica.get_document(doc_id), revised)
            self.assertEqual([item.document_id for item in replica.search_native(
                "transactional replication")], [doc_id])
            deleted, _ = engine.delete(doc_id)
            self.assertTrue(deleted)
            report = engine.reconcile_pending()
            self.assertEqual(report.replicated, 1)
            self.assertIsNone(replica.get_document(doc_id))
            self.assertEqual(primary.pending_replication(), [])
        finally:
            primary.delete_document(doc_id)
            replica.delete_document(doc_id)
            primary.close()
            replica.close()

    def test_postgresql_live_round_trip(self):
        store = PostgreSQLStore.connect_postgresql(
            host="127.0.0.1", port=5432, database="selfmemo_test",
            user="postgres", password="selfmemo-test-password",
            timeout_seconds=10, connect_kwargs={"ssl_context": False},
        )
        peer = PostgreSQLStore.connect_postgresql(
            host="127.0.0.1", port=5432, database="selfmemo_test",
            user="postgres", password="selfmemo-test-password", timeout_seconds=10,
            connect_kwargs={"ssl_context": False},
        )
        self._exercise(store, peer)

    def test_mysql_live_round_trip(self):
        store = MySQLStore.connect_mysql(
            host="127.0.0.1", port=3306, database="selfmemo_test",
            user="selfmemo", password="selfmemo-test-password",
            timeout_seconds=10,
        )
        peer = MySQLStore.connect_mysql(
            host="127.0.0.1", port=3306, database="selfmemo_test",
            user="selfmemo", password="selfmemo-test-password", timeout_seconds=10,
        )
        self._exercise(store, peer)

    def test_mariadb_live_round_trip(self):
        store = MariaDBStore.connect_mysql(
            host="127.0.0.1", port=3307, database="selfmemo_test",
            user="selfmemo", password="selfmemo-test-password",
            timeout_seconds=10, dialect="mariadb",
        )
        peer = MariaDBStore.connect_mysql(
            host="127.0.0.1", port=3307, database="selfmemo_test",
            user="selfmemo", password="selfmemo-test-password", timeout_seconds=10,
            dialect="mariadb",
        )
        self._exercise(store, peer)


if __name__ == "__main__":
    unittest.main()
