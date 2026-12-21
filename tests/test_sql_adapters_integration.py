"""Live SQL adapter integration tests, enabled by the CI service job."""
import os
import time
import unittest
import uuid
from concurrent.futures import ThreadPoolExecutor
from threading import Event, Thread

from selfmemo import (BackendDescriptor, BackendRegistry, Chunk, Document, EmbeddingSpace, FederatedSQLSearch, MariaDBStore, MySQLStore, PostgreSQLStore, SQLLeaseCoordinator, SQLReplicationEngine, StaleReplicationTokenError)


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
            old_worker_id = "vector-worker-old-" + uuid.uuid4().hex
            new_worker_id = "vector-worker-new-" + uuid.uuid4().hex
            with ThreadPoolExecutor(max_workers=2) as executor:
                concurrent_claims = list(executor.map(
                    lambda args: args[0].claim_vector_sync(
                        worker_id=args[1], limit=10, lease_seconds=30, space=space),
                    ((store, old_worker_id), (peer, new_worker_id)),
                ))
            winners = [(provider, worker_id, rows[0])
                       for (provider, worker_id), rows in zip(
                           ((store, old_worker_id), (peer, new_worker_id)), concurrent_claims)
                       if rows]
            self.assertEqual(len(winners), 1)
            winner_store, winner_id, old_claim = winners[0]
            loser_store = peer if winner_store is store else store
            loser_id = new_worker_id if winner_id == old_worker_id else old_worker_id
            self.assertEqual(old_claim["id"], item_id)
            self.assertEqual(loser_store.claim_vector_sync(
                worker_id=loser_id, limit=10, lease_seconds=30, space=space), [])
            self.assertTrue(winner_store.renew_vector_sync_claim(
                item_id, revision, worker_id=old_claim["claim_owner"],
                fencing_token=old_claim["claim_token"], lease_seconds=30))
            self.assertFalse(loser_store.complete_claimed_vector_sync(
                item_id, revision, worker_id=loser_id,
                fencing_token=old_claim["claim_token"]))
            self.assertTrue(winner_store.fail_claimed_vector_sync(
                item_id, revision, "transient vector failure", worker_id=old_claim["claim_owner"],
                fencing_token=old_claim["claim_token"]))
            self.assertEqual(store.vector_sync_status()["attempts"], 1)
            retry_claim = loser_store.claim_vector_sync(
                worker_id=loser_id, limit=10, lease_seconds=0.1, space=space)
            self.assertEqual(len(retry_claim), 1)
            self.assertGreater(retry_claim[0]["claim_token"], old_claim["claim_token"])
            time.sleep(0.2)
            successor_claim = winner_store.claim_vector_sync(
                worker_id=winner_id, limit=10, lease_seconds=30, space=space)
            self.assertEqual(len(successor_claim), 1)
            self.assertGreater(successor_claim[0]["claim_token"], retry_claim[0]["claim_token"])
            self.assertFalse(loser_store.complete_claimed_vector_sync(
                item_id, revision, worker_id=retry_claim[0]["claim_owner"],
                fencing_token=retry_claim[0]["claim_token"]))
            self.assertTrue(winner_store.complete_claimed_vector_sync(
                item_id, revision, worker_id=successor_claim[0]["claim_owner"],
                fencing_token=successor_claim[0]["claim_token"]))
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
            # The primary change journal must retain every concurrent mutation.
            journal_start = store.replication_journal_high_watermark()
            journal_ids = ["journal-" + uuid.uuid4().hex + "-" + str(index) for index in range(12)]
            def write_journal_document(doc_id):
                store.upsert_document(Document(doc_id, "concurrent journal write"), [])
            with ThreadPoolExecutor(max_workers=6) as executor:
                list(executor.map(write_journal_document, journal_ids))
            journal_events = peer.read_replication_journal(after_sequence=journal_start, limit=100)
            selected = [event for event in journal_events if event["document_id"] in set(journal_ids)]
            self.assertEqual(len(selected), len(journal_ids))
            sequences = [event["sequence"] for event in selected]
            self.assertEqual(sequences, sorted(sequences))
            self.assertEqual(len(set(sequences)), len(journal_ids))
            self.assertTrue(all(event["operation"] == "upsert" for event in selected))
            for doc_id in journal_ids:
                store.delete_document(doc_id)

            # Hold the first clock-row reservation open while a second writer
            # reaches journal allocation. The second sequence cannot overtake it.
            ordered_start = store.replication_journal_high_watermark()
            first_reserved, second_ready, release_first = Event(), Event(), Event()
            reserved_sequences, thread_errors = [], []
            def first_writer():
                try:
                    with store._transaction() as connection:
                        first_doc = Document("ordered-first-" + uuid.uuid4().hex, "first")
                        store._write_document(connection, first_doc, [])
                        reserved_sequences.append(store._record_replication_change(
                            connection, first_doc.id,
                            "upsert", {"document": {"id": first_doc.id, "text": "first",
                                                     "metadata": {}}, "chunks": []}))
                        first_reserved.set()
                        if not release_first.wait(10):
                            raise TimeoutError("test did not release first journal writer")
                except Exception as exc:
                    thread_errors.append(exc)
            def second_writer():
                try:
                    with store._transaction() as connection:
                        second_doc = Document("ordered-second-" + uuid.uuid4().hex, "second")
                        store._write_document(connection, second_doc, [])
                        second_ready.set()
                        reserved_sequences.append(store._record_replication_change(
                            connection, second_doc.id,
                            "upsert", {"document": {"id": second_doc.id, "text": "second",
                                                     "metadata": {}}, "chunks": []}))
                except Exception as exc:
                    thread_errors.append(exc)
            first_thread = Thread(target=first_writer)
            second_thread = Thread(target=second_writer)
            first_thread.start()
            self.assertTrue(first_reserved.wait(5))
            second_thread.start()
            self.assertTrue(second_ready.wait(5))
            release_first.set()
            first_thread.join(10)
            second_thread.join(10)
            self.assertFalse(first_thread.is_alive())
            self.assertFalse(second_thread.is_alive())
            self.assertEqual(thread_errors, [])
            self.assertEqual(len(reserved_sequences), 2)
            self.assertEqual(reserved_sequences, sorted(reserved_sequences))
            self.assertEqual(
                [item["sequence"] for item in peer.read_replication_journal_headers(
                    after_sequence=ordered_start, limit=10)],
                reserved_sequences,
            )

            # A rolled-back mutation must also roll back its clock increment and
            # journal append; the next committed event must reuse the next value.
            rollback_start = store.replication_journal_high_watermark()
            rolled_back_id = "journal-rollback-" + uuid.uuid4().hex
            with self.assertRaisesRegex(RuntimeError, "intentional journal rollback"):
                with store._transaction() as connection:
                    rolled_back_doc = Document(rolled_back_id, "must not persist")
                    store._write_document(connection, rolled_back_doc, [])
                    store._record_replication_change(
                        connection, rolled_back_id, "upsert",
                        {"document": {"id": rolled_back_id, "text": "must not persist",
                                      "metadata": {}}, "chunks": []})
                    raise RuntimeError("intentional journal rollback")
            self.assertEqual(store.replication_journal_high_watermark(), rollback_start)
            self.assertIsNone(store.get_document(rolled_back_id))
            committed_id = "journal-after-rollback-" + uuid.uuid4().hex
            store.upsert_document(Document(committed_id, "committed after rollback"), [])
            after_rollback = peer.read_replication_journal_headers(
                after_sequence=rollback_start, limit=10)
            self.assertEqual(len(after_rollback), 1)
            self.assertEqual(after_rollback[0]["document_id"], committed_id)
            self.assertEqual(after_rollback[0]["sequence"], rollback_start + 1)

            # Durable bootstrap metadata and staging use native SQL on each dialect.
            bootstrap_run_id = "bootstrap-" + uuid.uuid4().hex
            bootstrap_target = "bootstrap-target-" + uuid.uuid4().hex
            bootstrap = store.create_replication_bootstrap_run(bootstrap_run_id, bootstrap_target)
            self.assertEqual(bootstrap["journal_cursor"], bootstrap["start_sequence"])
            staged_doc = Document("staged-" + uuid.uuid4().hex, "staged baseline")
            staged_chunk = Chunk(staged_doc.id + "-chunk", staged_doc.id, "staged baseline", 0)
            store.stage_bootstrap_document_page(
                bootstrap_run_id, [staged_doc], staged_doc.id, complete=True)
            store.stage_bootstrap_chunk_page(
                bootstrap_run_id, [staged_chunk], staged_chunk.id, complete=True)
            self.assertTrue(store.record_bootstrap_fencing_token(bootstrap_run_id, 7))
            persisted = peer.get_replication_bootstrap_run(bootstrap_run_id)
            self.assertEqual(persisted["fencing_token"], 7)
            self.assertEqual(store.list_bootstrap_documents_page(bootstrap_run_id), [staged_doc])
            self.assertEqual(store.list_bootstrap_chunks_page(bootstrap_run_id), [staged_chunk])
            target_group = "bootstrap-target-group-" + uuid.uuid4().hex
            self.assertTrue(peer.advance_replication_fence(target_group, 9))
            peer.stage_replication_bootstrap_documents_fenced(
                target_group, 9, bootstrap_run_id, [staged_doc])
            peer.stage_replication_bootstrap_chunks_fenced(
                target_group, 9, bootstrap_run_id, [staged_chunk])
            self.assertTrue(peer.finalize_replication_bootstrap_document_fenced(
                target_group, 9, bootstrap_run_id, staged_doc.id))
            self.assertEqual(peer.get_document(staged_doc.id), staged_doc)
            self.assertTrue(peer.begin_replication_bootstrap_document_fenced(
                target_group, 9, bootstrap_run_id, staged_doc.id, "delete", {}))
            self.assertTrue(store.fail_replication_bootstrap_run(bootstrap_run_id))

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

            # Expire the database row deterministically, without sleeping, then
            # prove that the previous owner cannot renew or release its successor.
            expired_owner = SQLLeaseCoordinator(store, owner_id="worker-expired")
            replacement_owner = SQLLeaseCoordinator(peer, owner_id="worker-replacement")
            expired_lease = expired_owner.acquire(lease_name, ttl_seconds=20)
            self.assertIsNotNone(expired_lease)
            expiry_sql = (
                "UPDATE selfmemo_coordination_leases "
                + ("SET lease_until=clock_timestamp() - INTERVAL '1 second' "
                   if store.dialect == "postgresql"
                   else "SET lease_until=DATE_SUB(CURRENT_TIMESTAMP(6), INTERVAL 1 SECOND) ")
                + "WHERE lease_name=%s"
            )
            with store._transaction() as connection:
                store._execute(connection, expiry_sql, (lease_name,))

            replacement_lease = replacement_owner.acquire(lease_name, ttl_seconds=20)
            self.assertIsNotNone(replacement_lease)
            self.assertGreater(
                replacement_lease.fencing_token, expired_lease.fencing_token
            )
            self.assertFalse(expired_owner.renew(expired_lease, ttl_seconds=20))
            self.assertFalse(expired_owner.release(expired_lease))
            self.assertTrue(replacement_owner.renew(replacement_lease, ttl_seconds=20))
            # Stale-owner operations must not shorten or otherwise invalidate
            # the current owner's active lease.
            self.assertFalse(expired_owner.release(expired_lease))
            self.assertTrue(replacement_owner.renew(replacement_lease, ttl_seconds=20))
            self.assertTrue(replacement_owner.release(replacement_lease))

            # Two workers racing for the expired row must produce exactly one
            # successor and one monotonic fencing-token increment.
            contenders = (
                SQLLeaseCoordinator(store, owner_id="worker-race-a"),
                SQLLeaseCoordinator(peer, owner_id="worker-race-b"),
            )
            with ThreadPoolExecutor(max_workers=2) as executor:
                raced_leases = list(executor.map(
                    lambda coordinator: coordinator.acquire(lease_name, ttl_seconds=20),
                    contenders,
                ))
            raced_winners = [
                (coordinator, raced_lease)
                for coordinator, raced_lease in zip(contenders, raced_leases)
                if raced_lease is not None
            ]
            self.assertEqual(len(raced_winners), 1)
            race_winner, race_lease = raced_winners[0]
            self.assertEqual(
                race_lease.fencing_token, replacement_lease.fencing_token + 1
            )
            self.assertTrue(race_winner.release(race_lease))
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


    def test_parallel_sql_replication_across_mysql_and_mariadb(self):
        primary = PostgreSQLStore.connect_postgresql(
            host="127.0.0.1", port=5432, database="selfmemo_test",
            user="postgres", password="selfmemo-test-password", timeout_seconds=10,
            connect_kwargs={"ssl_context": False},
        )
        mysql = MySQLStore.connect_mysql(
            host="127.0.0.1", port=3306, database="selfmemo_test",
            user="selfmemo", password="selfmemo-test-password", timeout_seconds=10,
        )
        mariadb = MariaDBStore.connect_mysql(
            host="127.0.0.1", port=3307, database="selfmemo_test",
            user="selfmemo", password="selfmemo-test-password", timeout_seconds=10,
            dialect="mariadb",
        )
        registry = BackendRegistry()
        registry.register(BackendDescriptor(
            "primary-pg-parallel", "sql", "postgresql", "remote",
            role="primary", priority=1,
        ), primary)
        registry.register(BackendDescriptor(
            "replica-mysql-parallel", "sql", "mysql", "remote",
            role="replica", priority=2,
        ), mysql)
        registry.register(BackendDescriptor(
            "replica-mariadb-parallel", "sql", "mariadb", "remote",
            role="replica", priority=3,
        ), mariadb)
        engine = SQLReplicationEngine(registry, worker_id="live-parallel-" + uuid.uuid4().hex)
        document_ids = ["parallel-live-" + uuid.uuid4().hex for _ in range(4)]
        try:
            for index, document_id in enumerate(document_ids):
                engine.upsert(
                    Document(document_id, f"parallel SQL replication payload {index}"),
                    [Chunk(document_id + "-chunk", document_id,
                           f"parallel SQL replication payload {index}", 0)],
                    target_backend_ids=("replica-mysql-parallel", "replica-mariadb-parallel"),
                )
            report = engine.reconcile_pending(
                limit=len(document_ids) * 2, parallel_targets=True,
                max_target_workers=2, batch_size=8,
            )
            self.assertEqual(
                (report.scanned, report.replicated, report.failed, report.lease_skipped),
                (len(document_ids) * 2, len(document_ids) * 2, 0, 0),
            )
            for document_id in document_ids:
                self.assertIsNotNone(mysql.get_document(document_id))
                self.assertIsNotNone(mariadb.get_document(document_id))
            self.assertEqual(primary.pending_replication(limit=100), [])
        finally:
            for document_id in document_ids:
                primary.delete_document(document_id)
                mysql.delete_document(document_id)
                mariadb.delete_document(document_id)
            primary.close()
            mysql.close()
            mariadb.close()


    def test_sql_replication_batch_is_atomic_on_mysql_and_mariadb(self):
        stores = (
            ("mysql", MySQLStore.connect_mysql(
                host="127.0.0.1", port=3306, database="selfmemo_test",
                user="selfmemo", password="selfmemo-test-password", timeout_seconds=10,
            )),
            ("mariadb", MariaDBStore.connect_mysql(
                host="127.0.0.1", port=3307, database="selfmemo_test",
                user="selfmemo", password="selfmemo-test-password", timeout_seconds=10,
                dialect="mariadb",
            )),
        )
        try:
            for dialect, store in stores:
                suffix = uuid.uuid4().hex
                existing_id = f"batch-existing-{suffix}"
                first_id = f"batch-first-{suffix}"
                second_id = f"batch-second-{suffix}"
                collision_chunk_id = f"batch-collision-{suffix}"
                store.upsert_document(
                    Document(existing_id, "pre-existing document"),
                    [Chunk(collision_chunk_id, existing_id, "existing chunk", 0)],
                )
                group = f"batch-atomic-{dialect}-{suffix}"
                self.assertTrue(store.advance_replication_fence(group, 1))

                first_payload = {
                    "document": {"id": first_id, "text": "first batch document", "metadata": {}},
                    "chunks": [{
                        "id": first_id + "-chunk", "document_id": first_id,
                        "text": "first chunk", "ordinal": 0, "metadata": {},
                    }],
                }
                second_payload = {
                    "document": {"id": second_id, "text": "second batch document", "metadata": {}},
                    "chunks": [{
                        "id": collision_chunk_id, "document_id": second_id,
                        "text": "colliding chunk", "ordinal": 0, "metadata": {},
                    }],
                }
                with self.assertRaises(Exception):
                    store.apply_replication_fenced_batch(group, 1, [
                        (first_id, "upsert", first_payload),
                        (second_id, "upsert", second_payload),
                    ])
                self.assertIsNone(store.get_document(first_id))
                self.assertIsNone(store.get_document(second_id))
                self.assertEqual(store.get_document(existing_id).text, "pre-existing document")
                store.delete_document(existing_id)
        finally:
            for _, store in stores:
                store.close()

    def test_durable_sql_replication_and_native_fulltext(self):
        primary = PostgreSQLStore.connect_postgresql(
            host="127.0.0.1", port=5432, database="selfmemo_test",
            user="postgres", password="selfmemo-test-password", timeout_seconds=10,
            connect_kwargs={"ssl_context": False},
        )
        primary_peer = PostgreSQLStore.connect_postgresql(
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
        engine = SQLReplicationEngine(registry, worker_id="integration-worker")
        doc_id = "replication-" + uuid.uuid4().hex
        orphan_id = "orphan-" + doc_id
        document = Document(doc_id, "transactional durable replication architecture")
        chunks = [Chunk(doc_id + "-chunk", doc_id,
                        "transactional durable replication architecture", 0)]
        bootstrap_documents = []
        concurrent_document = None
        try:
            queued = engine.upsert(document, chunks)
            self.assertEqual([item[0] for item in queued], ["replica-mysql"])
            first_revision = queued[0][2]
            revised = Document(doc_id, "transactional durable replication architecture revised")
            revised_chunks = [Chunk(doc_id + "-chunk", doc_id,
                                    "transactional durable replication architecture revised", 0)]
            engine.upsert(revised, revised_chunks)
            pending = primary.pending_replication()
            self.assertEqual(len(pending), 1)
            self.assertGreater(pending[0]["revision"], first_revision)
            self.assertEqual(pending[0]["operation"], "upsert")
            status = engine.status()
            self.assertEqual(status[0].pending_count, 1)
            self.assertGreaterEqual(status[0].oldest_pending_age_seconds, 0.0)

            # A second process connected to the same primary cannot reconcile
            # while the first process owns the target lease.
            blocker = SQLLeaseCoordinator(primary_peer, owner_id="integration-blocker")
            held = blocker.acquire(engine._lease_name("replica-mysql"), ttl_seconds=30)
            self.assertIsNotNone(held)
            blocked = SQLReplicationEngine(
                registry, worker_id="integration-contender"
            ).reconcile_pending()
            self.assertEqual((blocked.replicated, blocked.lease_skipped), (0, 1))
            self.assertTrue(blocker.release(held))

            report = engine.reconcile_pending()
            self.assertEqual((report.scanned, report.replicated, report.failed, report.lease_skipped),
                             (1, 1, 0, 0))
            self.assertEqual(replica.get_document(doc_id), revised)
            self.assertEqual([item.document_id for item in replica.search_native(
                "transactional replication")], [doc_id])
            self.assertEqual(engine.status(), ())

            # Audit detects replica drift and repairs it through the primary's
            # durable outbox rather than mutating the replica inline.
            replica.upsert_document(Document(doc_id, "manually corrupted replica"), [])
            replica.upsert_document(Document(orphan_id, "replica-only document"), [])
            drift = engine.audit_replica_consistency()
            self.assertEqual(drift.targets[0].mismatched_document_ids, (doc_id,))
            self.assertEqual(drift.targets[0].orphan_document_ids, (orphan_id,))
            planned = engine.audit_replica_consistency(repair=True)
            self.assertEqual((planned.queued_upserts, planned.queued_deletes), (1, 1))
            self.assertEqual(replica.get_document(doc_id).text, "manually corrupted replica")
            repair_report = engine.reconcile_pending()
            self.assertEqual((repair_report.replicated, repair_report.failed), (2, 0))
            verified = engine.audit_replica_consistency()
            self.assertTrue(verified.consistent)
            self.assertEqual(replica.get_document(doc_id), revised)
            self.assertIsNone(replica.get_document(orphan_id))

            # The replica atomically rejects a worker after a higher token has
            # been accepted, even if the old worker resumes later.
            group = engine._replication_group("replica-mysql")
            old_worker = SQLLeaseCoordinator(primary_peer, owner_id="integration-old")
            old_lease = old_worker.acquire(engine._lease_name("replica-mysql"), ttl_seconds=30)
            self.assertIsNotNone(old_lease)
            self.assertTrue(replica.advance_replication_fence(group, old_lease.fencing_token))
            self.assertTrue(old_worker.release(old_lease))
            new_worker = SQLLeaseCoordinator(primary_peer, owner_id="integration-new")
            new_lease = new_worker.acquire(engine._lease_name("replica-mysql"), ttl_seconds=30)
            self.assertIsNotNone(new_lease)
            self.assertGreater(new_lease.fencing_token, old_lease.fencing_token)
            self.assertTrue(replica.advance_replication_fence(group, new_lease.fencing_token))
            self.assertTrue(new_worker.release(new_lease))
            with self.assertRaises(StaleReplicationTokenError):
                replica.apply_replication_fenced(
                    group, old_lease.fencing_token, "stale-" + doc_id, "delete", {},
                )

            # Full resumable bootstrap into a different SQL engine. The
            # target-only orphan must disappear and all baseline rows converge.
            bootstrap_documents = [
                Document("bootstrap-a-" + doc_id, "bootstrap first document", {"v": 1}),
                Document("bootstrap-b-" + doc_id, "bootstrap second document", {"v": 2}),
                Document("Bootstrap-c-" + doc_id, "mixed-case keyset document", {"v": 3}),
            ]
            for index, bootstrap_document in enumerate(bootstrap_documents):
                engine.upsert(
                    bootstrap_document,
                    [Chunk(bootstrap_document.id + "-chunk", bootstrap_document.id,
                           bootstrap_document.text, index)],
                )
            replica.upsert_document(Document(orphan_id, "bootstrap orphan"), [])
            concurrent_document = Document(
                "bootstrap-concurrent-" + doc_id, "write during bootstrap", {"v": 3})
            concurrent_chunk = Chunk(
                concurrent_document.id + "-chunk", concurrent_document.id,
                concurrent_document.text, 0)
            bootstrap_run_id = "bootstrap-" + uuid.uuid4().hex
            original_advance_cursor = primary.advance_replication_bootstrap_replica_cursor
            failed_once = {"done": False}
            def fail_after_target_document_commit(run_id, phase, expected_cursor, next_cursor):
                if phase == "target-documents" and not failed_once["done"]:
                    failed_once["done"] = True
                    raise RuntimeError("simulated crash after target page commit")
                return original_advance_cursor(run_id, phase, expected_cursor, next_cursor)
            primary.advance_replication_bootstrap_replica_cursor = fail_after_target_document_commit
            try:
                with self.assertRaisesRegex(RuntimeError, "simulated crash"):
                    engine.bootstrap_replica(
                        "replica-mysql", bootstrap_run_id, batch_size=1)
            finally:
                primary.advance_replication_bootstrap_replica_cursor = original_advance_cursor
            blocked_outbox = engine.reconcile_pending()
            self.assertEqual(blocked_outbox.replicated, 0)
            self.assertGreater(blocked_outbox.lease_skipped, 0)
            self.assertIsNone(replica.get_document(bootstrap_documents[0].id))

            original_stage_chunks = replica.stage_replication_bootstrap_chunks_fenced
            injected = {"done": False}
            def stage_chunks_and_write(group, token, run_id, chunks):
                result = original_stage_chunks(group, token, run_id, chunks)
                if not injected["done"]:
                    injected["done"] = True
                    engine.upsert(concurrent_document, [concurrent_chunk])
                return result
            original_apply_event = primary.apply_bootstrap_journal_event
            failed_ack = {"done": False}
            def fail_after_replica_event_commit(run_id, event):
                if not failed_ack["done"]:
                    failed_ack["done"] = True
                    raise RuntimeError("simulated crash after replica event commit")
                return original_apply_event(run_id, event)
            primary.apply_bootstrap_journal_event = fail_after_replica_event_commit
            replica.stage_replication_bootstrap_chunks_fenced = stage_chunks_and_write
            try:
                with self.assertRaisesRegex(RuntimeError, "replica event commit"):
                    engine.bootstrap_replica(
                        "replica-mysql", bootstrap_run_id, batch_size=1)
            finally:
                replica.stage_replication_bootstrap_chunks_fenced = original_stage_chunks
                primary.apply_bootstrap_journal_event = original_apply_event
            self.assertTrue(injected["done"])
            self.assertTrue(failed_ack["done"])
            bootstrap_report = engine.bootstrap_replica(
                "replica-mysql", bootstrap_run_id, batch_size=1)
            self.assertEqual(bootstrap_report.status, "complete")
            self.assertTrue(bootstrap_report.consistent)
            self.assertEqual(replica.get_document(bootstrap_documents[0].id), bootstrap_documents[0])
            self.assertEqual(replica.get_document(bootstrap_documents[1].id), bootstrap_documents[1])
            self.assertEqual(replica.get_document(bootstrap_documents[2].id), bootstrap_documents[2])
            self.assertEqual(replica.get_document(concurrent_document.id), concurrent_document)
            self.assertIsNone(replica.get_document(orphan_id))
            # Outbox deliveries that accumulated during bootstrap are safe to replay.
            bootstrap_replay = engine.reconcile_pending()
            self.assertEqual(bootstrap_replay.failed, 0)

            deleted, _ = engine.delete(doc_id)
            self.assertTrue(deleted)
            report = engine.reconcile_pending()
            self.assertEqual(report.replicated, 1)
            self.assertIsNone(replica.get_document(doc_id))
            self.assertEqual(primary.pending_replication(), [])
        finally:
            primary.delete_document(doc_id)
            replica.delete_document(doc_id)
            replica.delete_document(orphan_id)
            for bootstrap_document in bootstrap_documents:
                primary.delete_document(bootstrap_document.id)
                replica.delete_document(bootstrap_document.id)
            if concurrent_document is not None:
                primary.delete_document(concurrent_document.id)
                replica.delete_document(concurrent_document.id)
            primary_peer.close()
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
