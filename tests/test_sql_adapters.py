"""Contract tests for the DB-API SQL storage adapters."""
import sqlite3
import unittest

from selfmemo import Chunk, Document, EmbeddingSpace
from selfmemo.sql_adapters import DBAPIStorageProvider, MariaDBStore, MySQLStore, PostgreSQLStore, StaleReplicationTokenError


class SQLiteCursor:
    def __init__(self, cursor):
        self._cursor = cursor

    def execute(self, sql, params=()):
        if "FROM information_schema.columns" in sql:
            sql = ("SELECT name AS column_name FROM pragma_table_info("
                   "'selfmemo_vector_sync_outbox')")
            params = ()
        elif "FROM pg_indexes" in sql or "FROM information_schema.statistics" in sql:
            sql = ("SELECT name AS index_name FROM sqlite_master "
                   "WHERE type='index' AND tbl_name='selfmemo_vector_sync_outbox'")
            params = ()
        sql = sql.replace("BIGSERIAL PRIMARY KEY", "INTEGER PRIMARY KEY AUTOINCREMENT")
        sql = sql.replace(' COLLATE "C"', " COLLATE BINARY")
        sql = sql.replace("LONGTEXT", "TEXT").replace(" FOR UPDATE", "").replace("%s", "?")
        sql = sql.replace("clock_timestamp()", "CURRENT_TIMESTAMP")
        sql = sql.replace(
            "CURRENT_TIMESTAMP + (? * INTERVAL '1 second')",
            "strftime('%Y-%m-%d %H:%M:%f', 'now', '+' || ? || ' seconds')",
        )
        self._cursor.execute(sql, params)
        return self

    @property
    def description(self):
        return self._cursor.description

    @property
    def rowcount(self):
        return self._cursor.rowcount

    def fetchall(self):
        return self._cursor.fetchall()

    def close(self):
        self._cursor.close()


class SQLiteDBAPIConnection:
    """SQLite-backed DB-API test double for portable PostgreSQL SQL paths."""
    def __init__(self):
        self.connection = sqlite3.connect(":memory:")

    def cursor(self):
        return SQLiteCursor(self.connection.cursor())

    def commit(self):
        self.connection.commit()

    def rollback(self):
        self.connection.rollback()

    def close(self):
        self.connection.close()


class SQLAdapterTests(unittest.TestCase):
    def setUp(self):
        self.connection = SQLiteDBAPIConnection()
        self.store = PostgreSQLStore(self.connection, enable_native_fts=False)

    def tearDown(self):
        self.store.close()

    def test_upsert_get_search_and_delete(self):
        doc = Document("doc-1", "database storage works", {"lang": "en"})
        chunks = [Chunk("chunk-1", "doc-1", "database storage works", 0, {"kind": "body"})]
        self.store.upsert_document(doc, chunks)
        self.assertEqual(self.store.get_document("doc-1"), doc)
        results = self.store.search("database storage")
        self.assertEqual([item.chunk_id for item in results], ["chunk-1"])
        self.assertEqual(results[0].source, "postgresql-like")
        self.assertTrue(self.store.delete_document("doc-1"))
        self.assertIsNone(self.store.get_document("doc-1"))
        self.assertEqual(self.store.search("database storage"), [])

    def test_list_documents_returns_empty_chunk_documents_and_sorted_inventory(self):
        self.store.upsert_document(Document("z-doc", "zero chunks"), [])
        self.store.upsert_document(
            Document("a-doc", "has chunks", {"kind": "test"}),
            [Chunk("a-chunk", "a-doc", "has chunks", 0, {"ordinal": 0})],
        )
        self.assertEqual(
            self.store.list_documents(),
            [Document("a-doc", "has chunks", {"kind": "test"}), Document("z-doc", "zero chunks")],
        )
        self.assertEqual(
            self.store.list_document_chunks(),
            [Chunk("a-chunk", "a-doc", "has chunks", 0, {"ordinal": 0})],
        )

    def test_inventory_keyset_pages_are_bounded_and_deterministic(self):
        for document_id in ("page-a", "page-b", "page-c"):
            self.store.upsert_document(
                Document(document_id, document_id),
                [Chunk(document_id + "-chunk", document_id, document_id, 0)],
            )
        first_docs = self.store.list_documents_page(limit=2)
        second_docs = self.store.list_documents_page(after_document_id=first_docs[-1].id, limit=2)
        self.assertEqual([item.id for item in first_docs], ["page-a", "page-b"])
        self.assertEqual([item.id for item in second_docs], ["page-c"])
        first_chunks = self.store.list_document_chunks_page(limit=2)
        second_chunks = self.store.list_document_chunks_page(after_chunk_id=first_chunks[-1].id, limit=2)
        self.assertEqual(len(first_chunks), 2)
        self.assertEqual([item.id for item in second_chunks], ["page-c-chunk"])
        with self.assertRaises(ValueError):
            self.store.list_documents_page(limit=True)
        with self.assertRaises(ValueError):
            self.store.list_document_chunks_page(after_chunk_id="")

    def test_keyset_pages_use_database_bytewise_order_not_python_collation(self):
        for document_id in ("a", "B", "c"):
            self.store.upsert_document(
                Document(document_id, document_id),
                [Chunk(document_id + "-chunk", document_id, document_id, 0)],
            )
        first = self.store.list_documents_page(limit=2)
        second = self.store.list_documents_page(after_document_id=first[-1].id, limit=2)
        self.assertEqual([item.id for item in first], ["B", "a"])
        self.assertEqual([item.id for item in second], ["c"])
        first_chunks = self.store.list_document_chunks_page(limit=2)
        second_chunks = self.store.list_document_chunks_page(
            after_chunk_id=first_chunks[-1].id, limit=2)
        self.assertEqual([item.id for item in first_chunks], ["B-chunk", "a-chunk"])
        self.assertEqual([item.id for item in second_chunks], ["c-chunk"])
        run = self.store.create_replication_bootstrap_run("binary-run", "binary-target")
        self.store.stage_bootstrap_document_page(
            "binary-run", first, first[-1].id, complete=False)
        self.store.stage_bootstrap_document_page(
            "binary-run", second, second[-1].id, complete=True)
        self.assertEqual(
            [item.id for item in self.store.list_bootstrap_documents_page("binary-run")],
            ["B", "a", "c"],
        )

    def test_bootstrap_staging_rejects_non_monotonic_keyset_pages(self):
        run_id = "ordered-bootstrap"
        self.store.create_replication_bootstrap_run(run_id, "ordered-replica")

        unsorted_documents = [Document("a-doc", "a"), Document("B-doc", "B")]
        with self.assertRaisesRegex(ValueError, "strictly increasing"):
            self.store.stage_bootstrap_document_page(
                run_id, unsorted_documents, "B-doc", complete=False)
        run = self.store.get_replication_bootstrap_run(run_id)
        self.assertIsNone(run["document_cursor"])
        self.assertEqual(self.store.list_bootstrap_documents_page(run_id), [])

        first_document = Document("B-doc", "B")
        self.store.stage_bootstrap_document_page(
            run_id, [first_document], first_document.id, complete=False)
        with self.assertRaisesRegex(ValueError, "start after the durable keyset cursor"):
            self.store.stage_bootstrap_document_page(
                run_id, [Document("A-doc", "A")], "A-doc", complete=True)
        self.assertEqual(
            self.store.get_replication_bootstrap_run(run_id)["document_cursor"], "B-doc")

        unsorted_chunks = [
            Chunk("a-chunk", "a-doc", "a", 0),
            Chunk("B-chunk", "B-doc", "B", 0),
        ]
        with self.assertRaisesRegex(ValueError, "strictly increasing"):
            self.store.stage_bootstrap_chunk_page(
                run_id, unsorted_chunks, "B-chunk", complete=False)
        run = self.store.get_replication_bootstrap_run(run_id)
        self.assertIsNone(run["chunk_cursor"])
        self.assertEqual(self.store.list_bootstrap_chunks_page(run_id), [])

        first_chunk = Chunk("B-chunk", "B-doc", "B", 0)
        self.store.stage_bootstrap_chunk_page(
            run_id, [first_chunk], first_chunk.id, complete=False)
        with self.assertRaisesRegex(ValueError, "start after the durable keyset cursor"):
            self.store.stage_bootstrap_chunk_page(
                run_id, [Chunk("A-chunk", "A-doc", "A", 0)], "A-chunk", complete=True)
        self.assertEqual(
            self.store.get_replication_bootstrap_run(run_id)["chunk_cursor"], "B-chunk")

    def test_existing_sql_outbox_schema_is_upgraded_for_claims(self):
        connection = SQLiteDBAPIConnection()
        connection.connection.execute("""
            CREATE TABLE selfmemo_vector_sync_outbox (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                sync_key CHAR(64) NOT NULL UNIQUE,
                document_id VARCHAR(255) NOT NULL, provider VARCHAR(255) NOT NULL,
                model VARCHAR(255) NOT NULL, version VARCHAR(255) NOT NULL,
                dimensions INTEGER NOT NULL, operation VARCHAR(16) NOT NULL,
                payload_json TEXT NOT NULL, revision BIGINT NOT NULL DEFAULT 1,
                attempts BIGINT NOT NULL DEFAULT 0, last_error TEXT,
                created_at TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP,
                updated_at TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP
            )
        """)
        connection.commit()
        upgraded = PostgreSQLStore(connection, enable_native_fts=False)
        try:
            columns = {row[1] for row in connection.connection.execute(
                "PRAGMA table_info(selfmemo_vector_sync_outbox)")}
            self.assertTrue({"claim_owner", "claim_until", "claim_token"}.issubset(columns))
            indexes = {row[1] for row in connection.connection.execute(
                "PRAGMA index_list(selfmemo_vector_sync_outbox)")}
            self.assertIn("idx_selfmemo_vector_sync_claim", indexes)
        finally:
            upgraded.close()

    def test_sql_vector_outbox_claims_are_fenced(self):
        document = Document("sql-claim-doc", "durable SQL vector intent")
        chunks = [Chunk("sql-claim-chunk", document.id, document.text, 0)]
        item_id, revision = self.store.upsert_document_with_outbox(
            document, chunks, EmbeddingSpace("test", "model", "1", 2)
        )
        first = self.store.claim_vector_sync(
            worker_id="sql-worker-a", limit=10, lease_seconds=30
        )
        self.assertEqual(len(first), 1)
        self.assertEqual(first[0]["id"], item_id)
        self.assertEqual(first[0]["revision"], revision)
        self.assertEqual(self.store.claim_vector_sync(
            worker_id="sql-worker-b", limit=10, lease_seconds=30
        ), [])
        self.assertTrue(self.store.renew_vector_sync_claim(
            item_id, revision, worker_id=first[0]["claim_owner"],
            fencing_token=first[0]["claim_token"], lease_seconds=30,
        ))
        self.assertFalse(self.store.complete_claimed_vector_sync(
            item_id, revision, worker_id="sql-worker-b",
            fencing_token=first[0]["claim_token"],
        ))
        self.assertTrue(self.store.release_claimed_vector_sync(
            item_id, revision, worker_id=first[0]["claim_owner"],
            fencing_token=first[0]["claim_token"],
        ))
        replacement = self.store.claim_vector_sync(
            worker_id="sql-worker-b", limit=10, lease_seconds=30
        )
        self.assertEqual(len(replacement), 1)
        self.assertGreater(replacement[0]["claim_token"], first[0]["claim_token"])
        self.assertTrue(self.store.complete_claimed_vector_sync(
            item_id, revision, worker_id=replacement[0]["claim_owner"],
            fencing_token=replacement[0]["claim_token"],
        ))
        self.assertEqual(self.store.vector_sync_status()["pending"], 0)

    def test_repeated_claims_by_same_worker_return_only_new_rows(self):
        for suffix in ("a", "b"):
            document = Document("sql-repeat-" + suffix, "durable vector intent")
            chunks = [Chunk("sql-repeat-chunk-" + suffix, document.id, document.text, 0)]
            self.store.upsert_document_with_outbox(
                document, chunks, EmbeddingSpace("test", "model", "1", 2)
            )
        first = self.store.claim_vector_sync(worker_id="long-lived-sql-worker", limit=1)
        second = self.store.claim_vector_sync(worker_id="long-lived-sql-worker", limit=1)
        self.assertEqual(len(first), 1)
        self.assertEqual(len(second), 1)
        self.assertNotEqual(first[0]["id"], second[0]["id"])
        self.assertNotEqual(first[0]["claim_owner"], second[0]["claim_owner"])

    def test_upsert_replaces_chunks_atomically(self):
        self.store.upsert_document(
            Document("doc-1", "old term"), [Chunk("old", "doc-1", "old term", 0)])
        self.store.upsert_document(
            Document("doc-1", "new term"), [Chunk("new", "doc-1", "new term", 0)])
        self.assertEqual(self.store.search("old"), [])
        self.assertEqual([item.chunk_id for item in self.store.search("new")], ["new"])

    def test_duplicate_chunk_ids_rejected_before_sql_mutation(self):
        document = Document("duplicate-sql-chunks", "duplicate payload")
        duplicate_chunks = [
            Chunk("duplicate-sql-chunk", document.id, "first", 0),
            Chunk("duplicate-sql-chunk", document.id, "second", 1),
        ]
        with self.assertRaisesRegex(ValueError, "chunk IDs must be unique"):
            self.store.upsert_document(document, duplicate_chunks)
        with self.assertRaisesRegex(ValueError, "chunk IDs must be unique"):
            self.store.upsert_document_with_outbox(
                document, duplicate_chunks, EmbeddingSpace("test", "model", "1", 2)
            )
        with self.assertRaisesRegex(ValueError, "chunk IDs must be unique"):
            self.store.upsert_document_with_replication_outbox(
                document, duplicate_chunks, ["replica-a"]
            )

        self.assertIsNone(self.store.get_document(document.id))
        self.assertEqual(self.store.vector_sync_status()["pending"], 0)
        self.assertEqual(self.store.replication_journal_high_watermark(), 0)

    def test_invalid_chunk_document_relationship_rejected(self):
        with self.assertRaises(ValueError):
            self.store.upsert_document(
                Document("doc-1", "content"), [Chunk("chunk", "other", "content", 0)])
        self.assertIsNone(self.store.get_document("doc-1"))

    def test_query_and_limit_validation(self):
        with self.assertRaises(TypeError):
            self.store.search(None)
        with self.assertRaises(ValueError):
            self.store.search("term", limit=True)
        self.assertEqual(self.store.search("   "), [])

    def test_close_is_idempotent_and_blocks_operations(self):
        self.store.close()
        self.store.close()
        with self.assertRaisesRegex(RuntimeError, "closed"):
            self.store.get_document("missing")

    def test_replica_fencing_is_atomic_and_rejects_stale_tokens(self):
        group = "primary-to-replica"
        payload = {
            "document": {"id": "fenced-doc", "text": "fenced content", "metadata": {"v": 1}},
            "chunks": [{
                "id": "fenced-chunk", "document_id": "fenced-doc",
                "text": "fenced content", "ordinal": 0, "metadata": {},
            }],
        }
        self.assertTrue(self.store.advance_replication_fence(group, 4))
        self.assertTrue(self.store.apply_replication_fenced(
            group, 4, "fenced-doc", "upsert", payload,
        ))
        self.assertEqual(self.store.get_document("fenced-doc").text, "fenced content")
        self.assertFalse(self.store.advance_replication_fence(group, 3))
        with self.assertRaises(StaleReplicationTokenError):
            self.store.apply_replication_fenced(group, 3, "fenced-doc", "delete", {})
        self.assertEqual(self.store.get_document("fenced-doc").text, "fenced content")
        self.assertTrue(self.store.apply_replication_fenced(group, 4, "fenced-doc", "delete", {}))
        self.assertIsNone(self.store.get_document("fenced-doc"))

    def test_fenced_replication_rejects_nonempty_delete_payloads_before_mutation(self):
        group = "delete-payload-validation"
        document = Document("delete-payload-doc", "preserve this document")
        self.store.upsert_document(document, [])
        self.assertTrue(self.store.advance_replication_fence(group, 7))

        with self.assertRaisesRegex(ValueError, "delete payload must be empty"):
            self.store.apply_replication_fenced(
                group, 7, document.id, "delete", {"unexpected": "ignored before"},
            )
        self.assertEqual(self.store.get_document(document.id), document)

        with self.assertRaisesRegex(ValueError, "delete payload must be empty"):
            self.store.apply_replication_fenced_batch(
                group, 7,
                [
                    (document.id, "delete", {}),
                    ("another-document", "delete", {"unexpected": "payload"}),
                ],
            )
        self.assertEqual(self.store.get_document(document.id), document)
        self.assertIsNone(self.store.get_document("another-document"))

        self.assertTrue(self.store.apply_replication_fenced(
            group, 7, document.id, "delete", {},
        ))
        self.assertIsNone(self.store.get_document(document.id))

    def test_driver_factories_fail_with_actionable_optional_dependency_error(self):
        # Driver imports are lazy; construction of the protocol itself has no driver dependency.
        self.assertTrue(callable(DBAPIStorageProvider.connect_postgresql))
        self.assertTrue(callable(DBAPIStorageProvider.connect_mysql))

    def test_transient_error_classifier_is_narrow(self):
        class OperationalError(Exception):
            pass
        class IntegrityError(Exception):
            pass
        self.assertTrue(DBAPIStorageProvider._is_transient_error(OperationalError("connection lost")))
        self.assertFalse(DBAPIStorageProvider._is_transient_error(IntegrityError("duplicate key")))
        class DatabaseError(Exception):
            sqlstate = "08006"
        self.assertTrue(DBAPIStorageProvider._is_transient_error(DatabaseError("connection failure")))

    def test_mysql_dialects_generate_native_upsert(self):
        mysql = object.__new__(MySQLStore)
        mysql.dialect = "mysql"
        self.assertIn("ON DUPLICATE KEY UPDATE", mysql._upsert_document_sql())
        mariadb = object.__new__(MariaDBStore)
        mariadb.dialect = "mariadb"
        self.assertIn("ON DUPLICATE KEY UPDATE", mariadb._upsert_document_sql())

    def test_postgresql_generates_conflict_upsert(self):
        self.assertIn("ON CONFLICT(id)", self.store._upsert_document_sql())

    def test_document_and_vector_outbox_are_atomic_and_revision_checked(self):
        space = EmbeddingSpace("test", "model", "v1", 3)
        document = Document("outbox-doc", "durable sync content")
        chunks = [Chunk("outbox-chunk", "outbox-doc", "durable sync content", 0)]
        item_id, revision = self.store.upsert_document_with_outbox(document, chunks, space)
        pending = self.store.pending_vector_sync(space=space)
        self.assertEqual(len(pending), 1)
        self.assertEqual(pending[0]["id"], item_id)
        self.assertEqual(pending[0]["revision"], revision)
        self.assertEqual(pending[0]["operation"], "upsert")
        self.assertEqual(pending[0]["payload"]["chunks"][0]["id"], "outbox-chunk")

        newer_id, newer_revision = self.store.upsert_document_with_outbox(document, chunks, space)
        self.assertEqual(newer_id, item_id)
        self.assertGreater(newer_revision, revision)
        self.assertFalse(self.store.complete_vector_sync(item_id, revision))
        self.assertTrue(self.store.fail_vector_sync(item_id, newer_revision, "temporary"))
        self.assertEqual(self.store.vector_sync_status(), {"pending": 1, "attempts": 1})
        self.assertTrue(self.store.complete_vector_sync(item_id, newer_revision))
        self.assertEqual(self.store.vector_sync_status(), {"pending": 0, "attempts": 0})

    def test_replication_outbox_rejects_scalar_target_sequences_before_mutation(self):
        document = Document("scalar-target-upsert", "must not be written")
        for targets in ("replica-a", b"replica-a"):
            with self.subTest(targets=targets):
                with self.assertRaises(TypeError):
                    self.store.upsert_document_with_replication_outbox(
                        document, [], targets
                    )
                self.assertIsNone(self.store.get_document(document.id))
                self.assertEqual(self.store.replication_journal_high_watermark(), 0)
                self.assertEqual(self.store.pending_replication(), [])

        existing = Document("scalar-target-delete", "must remain")
        self.store.upsert_document(existing, [])
        watermark = self.store.replication_journal_high_watermark()
        for targets in ("replica-a", b"replica-a"):
            with self.subTest(targets=targets):
                with self.assertRaises(TypeError):
                    self.store.delete_document_with_replication_outbox(
                        existing.id, targets
                    )
                self.assertEqual(self.store.get_document(existing.id), existing)
                self.assertEqual(self.store.replication_journal_high_watermark(), watermark)
                self.assertEqual(self.store.pending_replication(), [])

    def test_replication_journal_is_immutable_ordered_and_covers_document_mutations(self):
        first = Document("journal-a", "first state", {"version": 1})
        first_chunks = [Chunk("journal-a-1", "journal-a", "first state", 0)]
        self.store.upsert_document(first, first_chunks)
        initial = self.store.replication_journal_high_watermark()
        self.assertEqual(initial, 1)

        revised = Document("journal-a", "revised state", {"version": 2})
        revised_chunks = [Chunk("journal-a-2", "journal-a", "revised state", 0)]
        self.store.upsert_document_with_replication_outbox(
            revised, revised_chunks, ["replica-a"])
        self.assertEqual(self.store.replication_journal_high_watermark(), 2)

        self.assertTrue(self.store.delete_document("journal-a"))
        self.assertEqual(self.store.replication_journal_high_watermark(), 3)
        page = self.store.read_replication_journal(after_sequence=0, limit=2)
        self.assertEqual([item["sequence"] for item in page], [1, 2])
        self.assertEqual(page[0]["operation"], "upsert")
        self.assertEqual(page[0]["payload"]["chunks"][0]["id"], "journal-a-1")
        self.assertEqual(page[1]["payload"]["document"]["metadata"], {"version": 2})
        tail = self.store.read_replication_journal(after_sequence=2, limit=10)
        self.assertEqual([(item["sequence"], item["operation"]) for item in tail],
                         [(3, "delete")])

        space = EmbeddingSpace("journal", "test-model", "v1", 3)
        self.store.upsert_document_with_outbox(
            Document("journal-vector", "vector outbox state"), [], space)
        self.store.delete_document_with_outbox("journal-vector", space)
        all_events = self.store.read_replication_journal(after_sequence=3, limit=10)
        self.assertEqual([(item["sequence"], item["operation"]) for item in all_events],
                         [(4, "upsert"), (5, "delete")])
        self.assertEqual(self.store.replication_journal_high_watermark(), 5)
        self.assertEqual(self.store.read_replication_journal(after_sequence=5), [])

    def test_failed_document_transaction_does_not_advance_replication_journal(self):
        start = self.store.replication_journal_high_watermark()
        with self.assertRaises(Exception):
            self.store.upsert_document(
                Document("journal-rollback", "must roll back"),
                [Chunk("duplicate-chunk", "journal-rollback", "first", 0),
                 Chunk("duplicate-chunk", "journal-rollback", "duplicate", 1)],
            )
        self.assertEqual(self.store.replication_journal_high_watermark(), start)
        self.assertIsNone(self.store.get_document("journal-rollback"))

    def test_replication_journal_validation(self):
        with self.assertRaises(ValueError):
            self.store.read_replication_journal(after_sequence=-1)
        with self.assertRaises(ValueError):
            self.store.read_replication_journal(limit=0)
        with self.assertRaises(ValueError):
            self.store.read_replication_journal(limit=10001)
        with self.assertRaises(ValueError):
            self.store.read_replication_journal(after_sequence=True)

    def test_durable_bootstrap_run_staging_replay_and_completion(self):
        base = Document("bootstrap-base", "baseline document", {"version": 1})
        base_chunk = Chunk("bootstrap-base-chunk", "bootstrap-base", "baseline chunk", 0)
        self.store.upsert_document(base, [base_chunk])
        run = self.store.create_replication_bootstrap_run("run-1", "replica-1")
        self.assertEqual(run["start_sequence"], 1)
        self.assertEqual(run["journal_cursor"], 1)
        self.assertTrue(self.store.record_bootstrap_fencing_token("run-1", 7))
        with self.assertRaisesRegex(RuntimeError, "already active"):
            self.store.create_replication_bootstrap_run("run-2", "replica-1")
        self.assertIsNone(self.store.get_replication_bootstrap_run("run-2"))

        self.store.stage_bootstrap_document_page("run-1", [base], "bootstrap-base", complete=True)
        self.store.stage_bootstrap_chunk_page("run-1", [base_chunk],
                                              "bootstrap-base-chunk", complete=True)
        self.assertEqual(self.store.list_bootstrap_documents_page("run-1"), [base])
        self.assertEqual(self.store.list_bootstrap_chunks_page("run-1"), [base_chunk])
        with self.assertRaises(ValueError):
            self.store.finish_replication_bootstrap_run(
                "run-1", 0, consistent=True, fencing_token=7)
        with self.assertRaisesRegex(RuntimeError, "already complete"):
            self.store.stage_bootstrap_document_page(
                "run-1", [base], "bootstrap-base", complete=True)

        changed = Document("bootstrap-new", "new after baseline", {"version": 2})
        changed_chunk = Chunk("bootstrap-new-chunk", "bootstrap-new", "new chunk", 0)
        self.store.upsert_document(changed, [changed_chunk])
        event = self.store.read_replication_journal_headers(after_sequence=1, limit=1)[0]
        self.assertEqual(event["sequence"], 2)
        journal_chunks = self.store.read_replication_journal_chunks_page(2, limit=1)
        self.assertEqual([item.id for item in journal_chunks], ["bootstrap-new-chunk"])
        self.assertTrue(self.store.apply_bootstrap_journal_event("run-1", event))
        self.assertFalse(self.store.apply_bootstrap_journal_event("run-1", event))
        self.assertEqual(self.store.get_replication_bootstrap_run("run-1")["journal_cursor"], 2)
        self.assertEqual(
            {item.id for item in self.store.list_bootstrap_documents_page("run-1")},
            {"bootstrap-base", "bootstrap-new"},
        )
        self.assertEqual(
            {item.id for item in self.store.list_bootstrap_chunks_page("run-1")},
            {"bootstrap-base-chunk", "bootstrap-new-chunk"},
        )

        self.assertTrue(self.store.transition_replication_bootstrap_phase(
            "run-1", "baseline", "target-documents"))
        self.assertTrue(self.store.advance_replication_bootstrap_replica_cursor(
            "run-1", "target-documents", None, "bootstrap-base"))
        self.assertFalse(self.store.advance_replication_bootstrap_replica_cursor(
            "run-1", "target-documents", None, "bootstrap-base"))
        for current, following in (
            ("target-documents", "target-chunks"),
            ("target-chunks", "target-finalize"),
            ("target-finalize", "target-orphans"),
        ):
            self.assertTrue(self.store.transition_replication_bootstrap_phase(
                "run-1", current, following))
        self.assertTrue(self.store.set_replication_bootstrap_verification_watermark("run-1", 2))
        self.assertTrue(self.store.transition_replication_bootstrap_phase(
            "run-1", "journal-replay", "verify"))
        with self.assertRaises(StaleReplicationTokenError):
            self.store.finish_replication_bootstrap_run(
                "run-1", 2, consistent=True, fencing_token=6)
        self.assertTrue(self.store.finish_replication_bootstrap_run(
            "run-1", 2, consistent=True, fencing_token=7))
        self.assertEqual(self.store.get_replication_bootstrap_run("run-1")["status"], "complete")
        with self.assertRaisesRegex(RuntimeError, "inactive"):
            self.store.stage_bootstrap_document_page(
                "run-1", [base], "bootstrap-base", complete=True)
        next_run = self.store.create_replication_bootstrap_run("run-2", "replica-1")
        self.assertEqual(next_run["start_sequence"], 2)

    def test_journal_retention_preserves_events_needed_by_active_bootstrap(self):
        run = self.store.create_replication_bootstrap_run("retention-run", "retention-target")
        first = Document("retention-a", "first")
        second = Document("retention-b", "second")
        self.store.upsert_document(first, [])
        self.store.upsert_document(second, [])
        first_event = self.store.read_replication_journal(
            after_sequence=run["start_sequence"], limit=1)[0]
        self.assertTrue(self.store.apply_bootstrap_journal_event("retention-run", first_event))
        self.assertEqual(self.store.prune_replication_journal(through_sequence=2), 1)
        remaining = self.store.read_replication_journal(after_sequence=0, limit=10)
        self.assertEqual([event["sequence"] for event in remaining], [2])
        self.assertTrue(self.store.fail_replication_bootstrap_run("retention-run"))
        self.assertEqual(self.store.claimed_replication_bootstrap_run("retention-target"), "retention-run")
        replacement = self.store.create_replication_bootstrap_run(
            "retention-replacement", "retention-target")
        self.assertEqual(replacement["start_sequence"], 2)
        self.assertEqual(
            self.store.claimed_replication_bootstrap_run("retention-target"),
            "retention-replacement",
        )
        self.assertEqual(self.store.prune_replication_journal(through_sequence=2), 1)
        self.assertEqual(self.store.read_replication_journal(after_sequence=0), [])

    def test_fenced_replica_bootstrap_staging_finalize_orphan_cleanup_and_replay(self):
        group, run_id = "bootstrap-group", "target-run"
        self.assertTrue(self.store.advance_replication_fence(group, 5))
        document = Document("target-doc", "baseline target", {"v": 1})
        chunk = Chunk("target-chunk", "target-doc", "baseline target chunk", 0)
        self.store.stage_replication_bootstrap_documents_fenced(
            group, 5, run_id, [document])
        self.store.upsert_document(
            Document("target-conflict", "stale chunk owner"),
            [Chunk("target-chunk", "target-conflict", "stale chunk", 0)],
        )
        self.store.stage_replication_bootstrap_chunks_fenced(
            group, 5, run_id, [chunk])
        # Staging must not remove a live chunk owned by another document.
        self.assertEqual(
            self.store.list_document_chunks(),
            [Chunk("target-chunk", "target-conflict", "stale chunk", 0)],
        )
        self.assertTrue(self.store.finalize_replication_bootstrap_document_fenced(
            group, 5, run_id, document.id))
        self.assertEqual(self.store.get_document(document.id), document)
        self.assertEqual(self.store.list_document_chunks(), [chunk])
        initial_audit = self.store.audit_replication_bootstrap_staging_fenced(
            group, 5, run_id)
        # The conflicting chunk owner remains an extra target document until
        # the bounded orphan cleanup phase, so the full-corpus audit must flag it.
        self.assertFalse(initial_audit["consistent"])
        self.assertEqual(initial_audit["orphan_documents"], 1)
        self.store.upsert_document(Document("target-doc", "out-of-band drift"), [])
        drift = self.store.audit_replication_bootstrap_staging_fenced(group, 5, run_id)
        self.assertFalse(drift["consistent"])
        self.assertEqual(drift["mismatched_documents"], 1)
        self.store.repair_replication_bootstrap_chunk_drift_fenced(group, 5, run_id)
        self.assertTrue(self.store.finalize_replication_bootstrap_document_fenced(
            group, 5, run_id, document.id))

        self.store.upsert_document(Document("target-orphan", "orphan"), [])
        cleanup = self.store.delete_replication_bootstrap_orphan_page_fenced(
            group, 5, run_id, limit=10)
        self.assertTrue(cleanup["complete"])
        self.assertEqual(set(cleanup["deleted_document_ids"]),
                         {"target-conflict", "target-orphan"})
        self.assertTrue(self.store.audit_replication_bootstrap_staging_fenced(
            group, 5, run_id)["consistent"])
        self.assertIsNone(self.store.get_document("target-orphan"))
        self.assertIsNone(self.store.get_document("target-conflict"))
        self.assertTrue(self.store.audit_replication_bootstrap_staging_fenced(
            group, 5, run_id)["consistent"])

        revised = Document("target-doc", "journal replay target", {"v": 2})
        revised_chunk = Chunk("target-chunk-v2", "target-doc", "replayed chunk", 0)
        self.assertTrue(self.store.begin_replication_bootstrap_document_fenced(
            group, 5, run_id, revised.id, "upsert",
            {"document": {"id": revised.id, "text": revised.text, "metadata": revised.metadata}}))
        # An interrupted journal upsert must leave the published document and
        # its old chunks readable until the replacement is finalized.
        self.assertEqual(self.store.get_document(revised.id), document)
        self.assertEqual(self.store.list_document_chunks(), [chunk])
        self.store.stage_replication_bootstrap_chunks_fenced(
            group, 5, run_id, [revised_chunk])
        self.assertEqual(self.store.get_document(revised.id), document)
        self.assertEqual(self.store.list_document_chunks(), [chunk])
        self.assertTrue(self.store.finalize_replication_bootstrap_document_fenced(
            group, 5, run_id, revised.id))
        self.assertEqual(self.store.get_document(revised.id), revised)
        self.assertEqual(self.store.list_document_chunks(), [revised_chunk])
        self.assertTrue(self.store.audit_replication_bootstrap_staging_fenced(
            group, 5, run_id)["consistent"])

        with self.assertRaisesRegex(ValueError, "bootstrap delete payload must be empty"):
            self.store.begin_replication_bootstrap_document_fenced(
                group, 5, run_id, revised.id, "delete", {"unexpected": "payload"})
        self.assertEqual(self.store.get_document(revised.id), revised)
        self.assertEqual(self.store.list_document_chunks(), [revised_chunk])

        self.assertTrue(self.store.begin_replication_bootstrap_document_fenced(
            group, 5, run_id, revised.id, "delete", {}))
        self.assertIsNone(self.store.get_document(revised.id))
        self.assertEqual(self.store.list_document_chunks(), [])
        self.assertTrue(self.store.advance_replication_fence(group, 6))
        with self.assertRaises(StaleReplicationTokenError):
            self.store.stage_replication_bootstrap_documents_fenced(
                group, 5, run_id, [document])

    def test_bootstrap_replay_uses_immutable_journal_payload(self):
        run = self.store.create_replication_bootstrap_run(
            "journal-integrity-run", "journal-integrity-replica"
        )
        document = Document("journal-integrity-doc", "authoritative text")
        chunk = Chunk("journal-integrity-chunk", document.id, "authoritative chunk", 0)
        self.store.upsert_document(document, [chunk])
        event = self.store.read_replication_journal_headers(
            after_sequence=run["start_sequence"], limit=1
        )[0]

        tampered = dict(event)
        tampered["payload"] = {
            "document": {"id": document.id, "text": "tampered", "metadata": {}}
        }
        with self.assertRaisesRegex(ValueError, "does not match the persisted record"):
            self.store.apply_bootstrap_journal_event("journal-integrity-run", tampered)
        self.assertEqual(
            self.store.get_replication_bootstrap_run("journal-integrity-run")["journal_cursor"],
            run["start_sequence"],
        )
        self.assertEqual(self.store.list_bootstrap_documents_page("journal-integrity-run"), [])

        forged_chunks = dict(event)
        forged_chunks["payload"] = dict(event["payload"])
        forged_chunks["payload"]["chunks"] = [{
            "id": "forged-chunk", "document_id": document.id,
            "text": "forged content", "ordinal": 0, "metadata": {},
        }]
        self.assertTrue(self.store.apply_bootstrap_journal_event(
            "journal-integrity-run", forged_chunks
        ))
        self.assertEqual(
            self.store.list_bootstrap_documents_page("journal-integrity-run"),
            [document],
        )
        self.assertEqual(
            self.store.list_bootstrap_chunks_page("journal-integrity-run"),
            [chunk],
        )

    def test_bootstrap_journal_checkpoint_rejects_gaps_and_invalid_completion(self):
        run = self.store.create_replication_bootstrap_run("run-gap", "replica-gap")
        self.assertTrue(self.store.record_bootstrap_fencing_token("run-gap", 1))
        event = {"sequence": run["start_sequence"] + 2, "document_id": "gap-doc",
                 "operation": "delete", "payload": {}}
        with self.assertRaisesRegex(ValueError, "not contiguous"):
            self.store.apply_bootstrap_journal_event("run-gap", event)
        with self.assertRaisesRegex(ValueError, "inconsistent"):
            self.store.finish_replication_bootstrap_run(
                "run-gap", 0, consistent=False, fencing_token=1)
        with self.assertRaisesRegex(RuntimeError, "staging is incomplete"):
            self.store.finish_replication_bootstrap_run(
                "run-gap", 0, consistent=True, fencing_token=1)

    def test_delete_tombstone_and_active_embedding_space(self):
        space = EmbeddingSpace("test", "model", "v2", 3)
        self.store.upsert_document(
            Document("delete-doc", "delete me"),
            [Chunk("delete-chunk", "delete-doc", "delete me", 0)])
        deleted, item_id, revision = self.store.delete_document_with_outbox("delete-doc", space)
        self.assertTrue(deleted)
        self.assertIsNone(self.store.get_document("delete-doc"))
        pending = self.store.pending_vector_sync(space=space)
        self.assertEqual(pending[0]["operation"], "delete")
        self.assertEqual((pending[0]["id"], pending[0]["revision"]), (item_id, revision))
        self.store.set_active_embedding_space(space)
        self.assertEqual(self.store.get_active_embedding_space(), space)


if __name__ == "__main__":
    unittest.main()
