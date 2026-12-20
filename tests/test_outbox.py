import sqlite3
import tempfile
import time
import unittest
from pathlib import Path

from selfmemo import Document, EmbeddingSpace, RAGEngine, SQLiteStore, SQLiteVectorStore


class FlakyEmbedding:
    space = EmbeddingSpace("test", "outbox-model", "1", 2)

    def __init__(self, failures=0):
        self.failures = failures
        self.calls = []

    def embed(self, texts):
        self.calls.append(tuple(texts))
        if self.failures:
            self.failures -= 1
            raise RuntimeError("temporary embedding outage")
        return [(1.0, 0.0) for _ in texts]


class RecordingVectorStore:
    def __init__(self, delegate, *, fail_upsert=False, fail_delete=False):
        self.delegate = delegate
        self.fail_upsert = fail_upsert
        self.fail_delete = fail_delete
        self.events = []

    def upsert_vectors(self, records):
        document_ids = tuple(dict.fromkeys(record.document_id for record in records))
        self.events.append(("upsert", document_ids))
        if self.fail_upsert:
            raise OSError("temporary vector upsert outage")
        self.delegate.upsert_vectors(records)

    def search_vectors(self, *args, **kwargs):
        return self.delegate.search_vectors(*args, **kwargs)

    def delete_document(self, document_id, *, space=None):
        self.events.append(("delete", document_id))
        if self.fail_delete:
            raise OSError("temporary vector delete outage")
        return self.delegate.delete_document(document_id, space=space)


class OutboxTests(unittest.TestCase):
    def setUp(self):
        self.store = SQLiteStore()
        self.vectors = SQLiteVectorStore()
        self.embedding = FlakyEmbedding()
        self.rag = RAGEngine(
            self.store, embedding_provider=self.embedding, vector_store=self.vectors
        )

    def tearDown(self):
        self.vectors.close()
        self.store.close()

    def test_reconciliation_rejects_partial_claim_contract(self):
        self.store.renew_vector_sync_claim = None
        with self.assertRaisesRegex(RuntimeError, "incomplete vector outbox claim contract"):
            self.rag.reconcile_pending()

    def test_failed_embedding_is_durable_and_reconciled(self):
        self.embedding.failures = 1
        report = self.rag.add_document(Document("retry-doc", "durable searchable content"))

        self.assertEqual(report.providers_succeeded, ("local",))
        self.assertIn("embedding", report.provider_errors)
        self.assertEqual(self.rag.vector_sync_status(), {"pending": 1, "attempts": 1})
        self.assertIsNotNone(self.store.get_document("retry-doc"))

        result = self.rag.reconcile_pending()
        self.assertEqual(result, {
            "attempted": 1, "succeeded": 1, "failed": 0, "superseded": 0
        })
        self.assertEqual(self.rag.vector_sync_status(), {"pending": 0, "attempts": 0})
        self.assertEqual(self.rag.search_semantic("content")[0].document_id, "retry-doc")

    def test_outbox_survives_database_reopen(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "documents.db"
            vectors = SQLiteVectorStore()
            embedding = FlakyEmbedding(failures=1)
            with SQLiteStore(path) as store:
                rag = RAGEngine(store, embedding_provider=embedding, vector_store=vectors)
                report = rag.add_document(Document("persistent-outbox", "persist this intent"))
                self.assertIn("embedding", report.provider_errors)
                self.assertEqual(rag.vector_sync_status()["pending"], 1)
            with SQLiteStore(path) as reopened:
                self.assertEqual(reopened.vector_sync_status()["pending"], 1)
                item = reopened.pending_vector_sync()[0]
                self.assertEqual(item["document_id"], "persistent-outbox")
                self.assertEqual(item["operation"], "upsert")
                self.assertEqual(item["payload"]["chunks"][0]["text"], "persist this intent")
            vectors.close()

    def test_existing_sqlite_outbox_schema_is_upgraded_for_claims(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "legacy-outbox.db"
            connection = sqlite3.connect(path)
            connection.execute("""
                CREATE TABLE vector_sync_outbox (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    document_id TEXT NOT NULL, provider TEXT NOT NULL, model TEXT NOT NULL,
                    version TEXT NOT NULL, dimensions INTEGER NOT NULL,
                    operation TEXT NOT NULL, payload_json TEXT NOT NULL,
                    revision INTEGER NOT NULL DEFAULT 1, attempts INTEGER NOT NULL DEFAULT 0,
                    last_error TEXT, created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
                    updated_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
                    UNIQUE(document_id, provider, model, version, dimensions)
                )
            """)
            connection.close()
            with SQLiteStore(path) as upgraded:
                columns = {row["name"] for row in upgraded._connection.execute(
                    "PRAGMA table_info(vector_sync_outbox)")}
                self.assertTrue({"claim_owner", "claim_until", "claim_token"}.issubset(columns))
                indexes = {row["name"] for row in upgraded._connection.execute(
                    "PRAGMA index_list(vector_sync_outbox)")}
                self.assertIn("idx_vector_sync_outbox_claim", indexes)

    def test_claims_are_exclusive_and_expired_worker_is_fenced(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "claimed-outbox.db"
            with SQLiteStore(path) as first:
                embedding = FlakyEmbedding(failures=1)
                vectors = SQLiteVectorStore()
                rag = RAGEngine(first, embedding_provider=embedding, vector_store=vectors)
                rag.add_document(Document("claimed-doc", "claim this durable intent"))
                with SQLiteStore(path) as second:
                    old = first.claim_vector_sync(
                        worker_id="worker-old", limit=1, lease_seconds=30.0
                    )
                    self.assertEqual(len(old), 1)
                    self.assertEqual(second.claim_vector_sync(
                        worker_id="worker-new", limit=1, lease_seconds=30.0
                    ), [])

                    # Expire the lease deterministically through SQLite's own
                    # clock instead of relying on a sub-100ms wall-clock sleep.
                    with second._connection:
                        second._connection.execute(
                            "UPDATE vector_sync_outbox SET claim_until=julianday('now') - 1 WHERE id=?",
                            (old[0]["id"],),
                        )
                    replacement = second.claim_vector_sync(
                        worker_id="worker-new", limit=1, lease_seconds=30.0
                    )
                    self.assertEqual(len(replacement), 1)
                    self.assertGreater(replacement[0]["claim_token"], old[0]["claim_token"])
                    self.assertFalse(first.complete_claimed_vector_sync(
                        old[0]["id"], old[0]["revision"], worker_id=old[0]["claim_owner"],
                        fencing_token=old[0]["claim_token"],
                    ))
                    self.assertTrue(second.complete_claimed_vector_sync(
                        replacement[0]["id"], replacement[0]["revision"],
                        worker_id=replacement[0]["claim_owner"], fencing_token=replacement[0]["claim_token"],
                    ))
                    self.assertEqual(second.vector_sync_status()["pending"], 0)
                vectors.close()

    def test_concurrent_sqlite_workers_claim_disjoint_rows(self):
        from concurrent.futures import ThreadPoolExecutor
        from threading import Barrier

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "concurrent-claims.db"
            with SQLiteStore(path) as seed:
                embedding = FlakyEmbedding(failures=40)
                vectors = SQLiteVectorStore()
                rag = RAGEngine(seed, embedding_provider=embedding, vector_store=vectors)
                for index in range(40):
                    rag.add_document(Document(f"concurrent-{index:02d}", "pending vector intent"))
                self.assertEqual(seed.vector_sync_status()["pending"], 40)

            workers = 8
            barrier = Barrier(workers)

            def claim(worker_index):
                with SQLiteStore(path) as store:
                    barrier.wait(timeout=5)
                    return store.claim_vector_sync(
                        worker_id=f"parallel-worker-{worker_index}",
                        limit=5,
                        lease_seconds=60,
                    )

            with ThreadPoolExecutor(max_workers=workers) as executor:
                claimed_pages = list(executor.map(claim, range(workers)))

            claimed_ids = [item["id"] for page in claimed_pages for item in page]
            self.assertEqual([len(page) for page in claimed_pages], [5] * workers)
            self.assertEqual(len(claimed_ids), 40)
            self.assertEqual(len(set(claimed_ids)), 40)
            self.assertEqual(len({
                item["claim_owner"] for page in claimed_pages for item in page
            }), workers)
            vectors.close()

    def test_repeated_claims_by_same_worker_return_only_new_rows(self):
        self.embedding.failures = 2
        self.rag.add_document(Document("same-worker-a", "first pending intent"))
        self.rag.add_document(Document("same-worker-b", "second pending intent"))
        first = self.store.claim_vector_sync(worker_id="long-lived-worker", limit=1)
        second = self.store.claim_vector_sync(worker_id="long-lived-worker", limit=1)
        self.assertEqual(len(first), 1)
        self.assertEqual(len(second), 1)
        self.assertNotEqual(first[0]["id"], second[0]["id"])
        self.assertNotEqual(first[0]["claim_owner"], second[0]["claim_owner"])

    def test_new_document_revision_invalidates_previous_claim(self):
        self.embedding.failures = 1
        self.rag.add_document(Document("revision-claim", "first revision"))
        old = self.store.claim_vector_sync(worker_id="revision-worker", limit=1)[0]
        self.embedding.failures = 1
        self.rag.add_document(Document("revision-claim", "second revision"))

        self.assertFalse(self.store.complete_claimed_vector_sync(
            old["id"], old["revision"], worker_id=old["claim_owner"],
            fencing_token=old["claim_token"],
        ))
        current = self.store.claim_vector_sync(worker_id="replacement-worker", limit=1)[0]
        self.assertEqual(current["revision"], old["revision"] + 1)
        self.assertGreater(current["claim_token"], old["claim_token"])

    def test_claim_renewal_extends_lease(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "renewed-outbox.db"
            with SQLiteStore(path) as first:
                embedding = FlakyEmbedding(failures=1)
                vectors = SQLiteVectorStore()
                rag = RAGEngine(first, embedding_provider=embedding, vector_store=vectors)
                rag.add_document(Document("renewed-doc", "keep this claim alive"))
                with SQLiteStore(path) as second:
                    claim = first.claim_vector_sync(
                        worker_id="worker-renew", limit=1, lease_seconds=0.5
                    )[0]
                    time.sleep(0.1)
                    self.assertTrue(first.renew_vector_sync_claim(
                        claim["id"], claim["revision"], worker_id=claim["claim_owner"],
                        fencing_token=claim["claim_token"], lease_seconds=1.0,
                    ))
                    time.sleep(0.6)
                    self.assertEqual(second.claim_vector_sync(
                        worker_id="worker-contender", limit=1, lease_seconds=1.0
                    ), [])
                vectors.close()

    def test_delete_tombstone_retries_after_vector_failure(self):
        class DeleteFails:
            def __init__(self, delegate):
                self.delegate = delegate

            def upsert_vectors(self, records):
                self.delegate.upsert_vectors(records)

            def search_vectors(self, query_vector, *, space, limit=5):
                return self.delegate.search_vectors(query_vector, space=space, limit=limit)

            def delete_document(self, document_id, *, space=None):
                raise OSError("vector store unavailable")

        rag = RAGEngine(
            self.store,
            embedding_provider=self.embedding,
            vector_store=DeleteFails(self.vectors),
        )
        rag.add_document(Document("delete-retry", "remove this semantic record"))
        self.assertEqual(len(self.vectors.search_vectors(
            (1.0, 0.0), space=self.embedding.space
        )), 1)

        self.assertTrue(rag.delete_document("delete-retry"))
        self.assertIsNone(self.store.get_document("delete-retry"))
        self.assertEqual(rag.vector_sync_status()["pending"], 1)

        rag.vector_store = self.vectors
        result = rag.reconcile_pending()
        self.assertEqual(result["succeeded"], 1)
        self.assertEqual(self.rag.vector_sync_status()["pending"], 0)
        self.assertEqual(self.vectors.search_vectors(
            (1.0, 0.0), space=self.embedding.space
        ), [])

    def test_newer_intent_supersedes_older_pending_upsert(self):
        self.embedding.failures = 2
        self.rag.add_document(Document("coalesce-doc", "first version"))
        self.rag.add_document(Document("coalesce-doc", "second version"))

        pending = self.store.pending_vector_sync()
        self.assertEqual(len(pending), 1)
        self.assertEqual(pending[0]["payload"]["chunks"][0]["text"], "second version")
        self.assertEqual(pending[0]["revision"], 2)
        self.assertEqual(pending[0]["attempts"], 1)

    def test_adjacent_upserts_share_embedding_and_vector_batch(self):
        for document_id in ("batch-a", "batch-b", "batch-c"):
            self.embedding.failures = 1
            self.rag.add_document(Document(document_id, f"content for {document_id}"))
        self.embedding.calls.clear()
        recording = RecordingVectorStore(self.vectors)
        self.rag.vector_store = recording

        result = self.rag.reconcile_pending(batch_size=2)

        self.assertEqual(result, {
            "attempted": 3, "succeeded": 3, "failed": 0, "superseded": 0
        })
        self.assertEqual(len(self.embedding.calls), 2)
        self.assertEqual([len(call) for call in self.embedding.calls], [2, 1])
        self.assertEqual(recording.events, [
            ("upsert", ("batch-a", "batch-b")),
            ("upsert", ("batch-c",)),
        ])
        self.assertEqual(self.rag.vector_sync_status()["pending"], 0)

    def test_delete_is_an_ordering_barrier_between_upsert_batches(self):
        self.rag.add_document(Document("barrier-b", "existing document"))
        self.embedding.failures = 1
        self.rag.add_document(Document("barrier-a", "first pending document"))
        self.rag.vector_store = RecordingVectorStore(
            self.vectors, fail_delete=True
        )
        self.rag.delete_document("barrier-b")
        self.embedding.failures = 1
        self.rag.add_document(Document("barrier-c", "last pending document"))

        recording = RecordingVectorStore(self.vectors)
        self.rag.vector_store = recording
        result = self.rag.reconcile_pending(batch_size=10)

        self.assertEqual(result["succeeded"], 3)
        self.assertEqual(result["failed"], 0)
        self.assertEqual(recording.events, [
            ("upsert", ("barrier-a",)),
            ("delete", "barrier-b"),
            ("upsert", ("barrier-c",)),
        ])

    def test_failed_bulk_upsert_keeps_every_batch_member_pending(self):
        for document_id in ("failed-batch-a", "failed-batch-b"):
            self.embedding.failures = 1
            self.rag.add_document(Document(document_id, "retry this document"))
        self.rag.vector_store = RecordingVectorStore(self.vectors, fail_upsert=True)

        result = self.rag.reconcile_pending(batch_size=2)

        self.assertEqual(result["attempted"], 2)
        self.assertEqual(result["failed"], 2)
        self.assertEqual(result["succeeded"], 0)
        self.assertEqual(self.rag.vector_sync_status()["pending"], 2)

    def test_outbox_rejects_invalid_limits(self):
        with self.assertRaisesRegex(ValueError, "limit"):
            self.store.pending_vector_sync(limit=True)
        with self.assertRaisesRegex(ValueError, "limit"):
            self.rag.reconcile_pending(limit=0)
        with self.assertRaisesRegex(ValueError, "batch_size"):
            self.rag.reconcile_pending(batch_size=0)
        with self.assertRaisesRegex(ValueError, "batch_size"):
            self.rag.reconcile_pending(batch_size=True)
        with self.assertRaisesRegex(ValueError, "claim_page_size"):
            self.rag.reconcile_pending(claim_page_size=0)
        with self.assertRaisesRegex(ValueError, "claim_page_size"):
            self.rag.reconcile_pending(claim_page_size=True)
        with self.assertRaisesRegex(ValueError, "lease_seconds"):
            self.rag.reconcile_pending(lease_seconds=0)


    def test_reconciliation_claims_and_processes_bounded_pages(self):
        for index in range(5):
            self.embedding.failures = 1
            self.rag.add_document(Document(f"paged-{index}", f"pending document {index}"))
        original_claim = self.store.claim_vector_sync
        page_limits = []

        def recording_claim(**kwargs):
            page_limits.append(kwargs["limit"])
            return original_claim(**kwargs)

        self.store.claim_vector_sync = recording_claim
        result = self.rag.reconcile_pending(limit=5, batch_size=2, claim_page_size=2)

        self.assertEqual(page_limits, [2, 2, 1])
        self.assertEqual(result, {
            "attempted": 5, "succeeded": 5, "failed": 0, "superseded": 0
        })
        self.assertEqual(self.store.vector_sync_status()["pending"], 0)

    def test_failed_page_stops_before_reclaiming_same_failed_intents(self):
        for index in range(5):
            self.embedding.failures = 1
            self.rag.add_document(Document(f"paged-failure-{index}", f"pending document {index}"))
        original_claim = self.store.claim_vector_sync
        page_limits = []

        def recording_claim(**kwargs):
            page_limits.append(kwargs["limit"])
            return original_claim(**kwargs)

        self.store.claim_vector_sync = recording_claim
        self.rag.vector_store = RecordingVectorStore(self.vectors, fail_upsert=True)

        result = self.rag.reconcile_pending(limit=5, batch_size=2, claim_page_size=2)

        self.assertEqual(page_limits, [2])
        self.assertEqual(result, {
            "attempted": 2, "succeeded": 0, "failed": 2, "superseded": 0
        })
        self.assertEqual(self.store.vector_sync_status()["pending"], 5)


if __name__ == "__main__":
    unittest.main()
