import threading
import time
import unittest

from selfmemo import (
    BackendDescriptor, BackendRegistry, Chunk, Document,
    SQLLeaseCoordinator, SQLReplicationEngine, StaleReplicationTokenError,
)


class MemorySQL:
    def __init__(self):
        self.documents = {}
        self.dangling_chunks = []
        self.outbox = []
        self.next_id = 1
        self._lock = threading.RLock()
        self._leases = {}
        self._fences = {}

    def upsert_document(self, document, chunks):
        with self._lock:
            self.documents[document.id] = (document, list(chunks))

    def get_document(self, document_id):
        with self._lock:
            item = self.documents.get(document_id)
            return None if item is None else item[0]

    def list_documents(self):
        with self._lock:
            return [self.documents[key][0] for key in sorted(self.documents)]

    def list_document_chunks(self):
        with self._lock:
            return self.dangling_chunks + [
                chunk
                for key in sorted(self.documents)
                for chunk in self.documents[key][1]
            ]

    def delete_document(self, document_id):
        with self._lock:
            self.dangling_chunks = [
                chunk for chunk in self.dangling_chunks if chunk.document_id != document_id
            ]
            return self.documents.pop(document_id, None) is not None

    def search(self, query, *, limit=5):
        return []

    def upsert_document_with_replication_outbox(self, document, chunks, target_backend_ids):
        with self._lock:
            self.upsert_document(document, chunks)
            result = []
            for target in target_backend_ids:
                item = {"id": self.next_id, "target_backend_id": target, "document_id": document.id,
                        "operation": "upsert", "revision": 1, "attempts": 0, "last_error": None,
                        "created": time.monotonic(), "payload": {
                            "document": {"id": document.id, "text": document.text, "metadata": document.metadata},
                            "chunks": [{"id": c.id, "document_id": c.document_id, "text": c.text,
                                        "ordinal": c.ordinal, "metadata": c.metadata} for c in chunks]}}
                self.next_id += 1
                self.outbox.append(item)
                result.append((target, item["id"], item["revision"]))
            return result

    def delete_document_with_replication_outbox(self, document_id, target_backend_ids):
        with self._lock:
            deleted = self.delete_document(document_id)
            result = []
            for target in target_backend_ids:
                item = {"id": self.next_id, "target_backend_id": target, "document_id": document_id,
                        "operation": "delete", "revision": 1, "attempts": 0, "last_error": None,
                        "created": time.monotonic(), "payload": {}}
                self.next_id += 1
                self.outbox.append(item)
                result.append((target, item["id"], item["revision"]))
            return deleted, result

    def pending_replication(self, *, limit=100, target_backend_id=None):
        with self._lock:
            items = [item for item in self.outbox
                     if target_backend_id is None or item["target_backend_id"] == target_backend_id]
            return [dict(item) for item in items[:limit]]

    def complete_replication(self, item_id, revision):
        with self._lock:
            for item in list(self.outbox):
                if item["id"] == item_id and item["revision"] == revision:
                    self.outbox.remove(item)
                    return True
            return False

    def complete_replication_batch(self, items):
        with self._lock:
            completed = 0
            for item_id, revision in items:
                for item in list(self.outbox):
                    if item["id"] == item_id and item["revision"] == revision:
                        self.outbox.remove(item)
                        completed += 1
                        break
            return completed

    def fail_replication(self, item_id, revision, error):
        with self._lock:
            for item in self.outbox:
                if item["id"] == item_id and item["revision"] == revision:
                    item["attempts"] += 1
                    item["last_error"] = error
                    return True
            return False

    def acquire_coordination_lease(self, lease_name, owner_id, *, ttl_seconds):
        with self._lock:
            now = time.monotonic()
            current = self._leases.get(lease_name, {"owner_id": "", "token": 0, "until": 0})
            if current["until"] > now and current["owner_id"] != owner_id:
                return None
            token = current["token"] + (1 if current["until"] <= now else 0)
            self._leases[lease_name] = {
                "owner_id": owner_id, "token": token, "until": now + ttl_seconds,
            }
            return {"lease_name": lease_name, "owner_id": owner_id, "fencing_token": token}

    def renew_coordination_lease(self, lease_name, owner_id, fencing_token, *, ttl_seconds):
        with self._lock:
            current = self._leases.get(lease_name)
            if (current is None or current["owner_id"] != owner_id
                    or current["token"] != fencing_token or current["until"] <= time.monotonic()):
                return False
            current["until"] = time.monotonic() + ttl_seconds
            return True

    def release_coordination_lease(self, lease_name, owner_id, fencing_token):
        with self._lock:
            current = self._leases.get(lease_name)
            if current is None or current["owner_id"] != owner_id or current["token"] != fencing_token:
                return False
            current["until"] = 0
            return True

    def advance_replication_fence(self, replication_group, fencing_token):
        with self._lock:
            current = self._fences.get(replication_group, 0)
            if fencing_token < current:
                return False
            self._fences[replication_group] = max(current, fencing_token)
            return True

    def apply_replication_fenced(self, replication_group, fencing_token, document_id, operation, payload):
        with self._lock:
            current = self._fences.get(replication_group, 0)
            if fencing_token < current:
                raise StaleReplicationTokenError(
                    f"stale fencing token {fencing_token}; replica has accepted token {current}"
                )
            self._fences[replication_group] = max(current, fencing_token)
            if operation == "delete":
                self.delete_document(document_id)
            elif operation == "upsert":
                raw = payload["document"]
                document = Document(raw["id"], raw["text"], raw.get("metadata", {}))
                chunks = [Chunk(
                    item["id"], item["document_id"], item["text"], item["ordinal"],
                    item.get("metadata", {}),
                ) for item in payload["chunks"]]
                self.upsert_document(document, chunks)
            else:
                raise ValueError("unsupported operation")
            return True

    def apply_replication_fenced_batch(self, replication_group, fencing_token, mutations):
        with self._lock:
            current = self._fences.get(replication_group, 0)
            if fencing_token < current:
                raise StaleReplicationTokenError(
                    f"stale fencing token {fencing_token}; replica has accepted token {current}"
                )
            prepared = []
            for document_id, operation, payload in mutations:
                if operation == "delete":
                    prepared.append((document_id, operation, None, []))
                elif operation == "upsert":
                    raw = payload["document"]
                    if raw["id"] != document_id:
                        raise ValueError("document ID mismatch")
                    document = Document(raw["id"], raw["text"], raw.get("metadata", {}))
                    chunks = [Chunk(
                        item["id"], item["document_id"], item["text"], item["ordinal"],
                        item.get("metadata", {}),
                    ) for item in payload["chunks"]]
                    prepared.append((document_id, operation, document, chunks))
                else:
                    raise ValueError("unsupported operation")
            self._fences[replication_group] = max(current, fencing_token)
            for document_id, operation, document, chunks in prepared:
                if operation == "delete":
                    self.delete_document(document_id)
                else:
                    self.upsert_document(document, chunks)
            return True

    def replication_status(self):
        with self._lock:
            output = []
            for target in sorted({item["target_backend_id"] for item in self.outbox}):
                items = [item for item in self.outbox if item["target_backend_id"] == target]
                output.append({
                    "target_backend_id": target,
                    "pending_count": len(items),
                    "failed_count": sum(item["last_error"] is not None for item in items),
                    "max_attempts": max(item["attempts"] for item in items),
                    "oldest_pending_age_seconds": max(0.0, time.monotonic() - min(
                        item["created"] for item in items
                    )),
                })
            return output


class SQLReplicationTests(unittest.TestCase):
    def setUp(self):
        self.registry = BackendRegistry()
        self.primary = MemorySQL()
        self.replica = MemorySQL()
        self.registry.register(BackendDescriptor(
            "primary", "sql", "postgresql", "remote", role="primary", priority=1,
        ), self.primary)
        self.registry.register(BackendDescriptor(
            "replica", "sql", "mysql", "remote", role="replica", priority=2,
        ), self.replica)
        self.engine = SQLReplicationEngine(self.registry, worker_id="test-worker")

    def test_fenced_upsert_delete_and_replication_lag_status(self):
        document = Document("doc-1", "durable replication content", {"source": "test"})
        chunks = [Chunk("chunk-1", "doc-1", "durable replication content", 0, {"kind": "body"})]
        queued = self.engine.upsert(document, chunks)
        self.assertEqual([item[0] for item in queued], ["replica"])
        status = self.engine.status()
        self.assertEqual(status[0].pending_count, 1)
        self.assertGreaterEqual(status[0].oldest_pending_age_seconds, 0.0)

        report = self.engine.reconcile_pending()
        self.assertEqual((report.scanned, report.replicated, report.failed, report.lease_skipped),
                         (1, 1, 0, 0))
        self.assertEqual(self.replica.get_document("doc-1"), document)
        self.assertEqual(self.primary.outbox, [])
        self.assertEqual(self.engine.status(), ())

        deleted, queued = self.engine.delete("doc-1")
        self.assertTrue(deleted)
        self.assertEqual(len(queued), 1)
        report = self.engine.reconcile_pending()
        self.assertEqual(report.replicated, 1)
        self.assertIsNone(self.replica.get_document("doc-1"))

    def test_replica_audit_rejects_duplicate_document_scoped_chunk_identities(self):
        document = Document("duplicate-chunks", "same document")
        chunk = Chunk("reused-id", document.id, "same chunk", 0)

        self.primary.upsert_document(document, [chunk, chunk])
        with self.assertRaisesRegex(ValueError, "duplicate chunk identity"):
            self.engine.audit_replica_consistency()

        self.primary.upsert_document(document, [chunk])
        self.replica.upsert_document(document, [chunk, chunk])
        with self.assertRaisesRegex(ValueError, "duplicate chunk identity"):
            self.engine.audit_replica_consistency()

    def test_replica_audit_allows_same_chunk_id_in_different_documents(self):
        for document_id in ("document-a", "document-b"):
            document = Document(document_id, f"content for {document_id}")
            chunk = Chunk("shared-chunk-id", document_id, f"chunk for {document_id}", 0)
            self.primary.upsert_document(document, [chunk])
            self.replica.upsert_document(document, [chunk])

        report = self.engine.audit_replica_consistency()
        self.assertTrue(report.consistent)

    def test_replica_audit_dry_run_detects_missing_orphan_and_mismatched_documents(self):
        self.primary.upsert_document(
            Document("missing", "primary-only"),
            [Chunk("missing-chunk", "missing", "primary-only", 0)],
        )
        self.primary.upsert_document(Document("mismatch", "primary version"), [])
        self.replica.upsert_document(Document("orphan", "replica-only"), [])
        self.replica.upsert_document(Document("mismatch", "replica version"), [])

        report = self.engine.audit_replica_consistency()
        status = report.targets[0]
        self.assertFalse(report.repair_requested)
        self.assertFalse(report.consistent)
        self.assertEqual(status.missing_document_ids, ("missing",))
        self.assertEqual(status.orphan_document_ids, ("orphan",))
        self.assertEqual(status.mismatched_document_ids, ("mismatch",))
        self.assertEqual(status.checked_documents, 3)
        self.assertEqual(self.primary.outbox, [])
        self.assertEqual(self.replica.get_document("orphan").text, "replica-only")

    def test_replica_audit_repair_cleans_primary_dangling_chunks(self):
        self.primary.dangling_chunks.append(
            Chunk("primary-dangling", "deleted-primary-doc", "stale primary chunk", 0)
        )

        report = self.engine.audit_replica_consistency()
        self.assertFalse(report.consistent)
        self.assertEqual(
            report.targets[0].primary_dangling_chunk_document_ids,
            ("deleted-primary-doc",),
        )
        self.assertEqual(self.primary.outbox, [])

        planned = self.engine.audit_replica_consistency(repair=True)
        self.assertEqual(planned.queued_deletes, 1)
        self.assertEqual(self.primary.dangling_chunks, [])
        self.assertEqual(self.primary.outbox[0]["document_id"], "deleted-primary-doc")
        self.assertEqual(self.primary.outbox[0]["operation"], "delete")

        replay = self.engine.reconcile_pending()
        self.assertEqual((replay.replicated, replay.failed), (1, 0))
        self.assertTrue(self.engine.audit_replica_consistency().consistent)

    def test_replica_audit_detects_and_repairs_dangling_replica_chunks(self):
        self.replica.dangling_chunks.append(
            Chunk("dangling", "deleted-doc", "stale orphan chunk", 0)
        )
        report = self.engine.audit_replica_consistency()
        self.assertEqual(
            report.targets[0].replica_dangling_chunk_document_ids, ("deleted-doc",)
        )
        self.assertFalse(report.consistent)

        planned = self.engine.audit_replica_consistency(repair=True)
        self.assertEqual(planned.queued_deletes, 1)
        self.engine.reconcile_pending()
        self.assertTrue(self.engine.audit_replica_consistency().consistent)
        self.assertEqual(self.replica.list_document_chunks(), [])

    def test_replica_audit_repair_queues_durable_intents_then_verifies(self):
        self.primary.upsert_document(
            Document("missing", "primary authoritative"),
            [Chunk("missing-chunk", "missing", "primary authoritative", 0)],
        )
        self.primary.upsert_document(Document("mismatch", "primary corrected"), [])
        self.replica.upsert_document(Document("orphan", "must be deleted"), [])
        self.replica.upsert_document(Document("mismatch", "stale replica"), [])

        planned = self.engine.audit_replica_consistency(repair=True)
        status = planned.targets[0]
        self.assertEqual((planned.queued_upserts, planned.queued_deletes), (2, 1))
        self.assertEqual(status.queued_upserts, 2)
        self.assertEqual(status.queued_deletes, 1)
        # Audit repair only persists intents; it does not mutate replicas inline.
        self.assertEqual(self.replica.get_document("mismatch").text, "stale replica")
        self.assertEqual(len(self.primary.outbox), 3)

        replay = self.engine.reconcile_pending()
        self.assertEqual((replay.replicated, replay.failed), (3, 0))
        verified = self.engine.audit_replica_consistency()
        self.assertTrue(verified.consistent)
        self.assertEqual(verified.targets[0].missing_document_ids, ())
        self.assertEqual(verified.targets[0].orphan_document_ids, ())
        self.assertEqual(verified.targets[0].mismatched_document_ids, ())

    def test_replica_failure_is_retained_for_retry_and_reported(self):
        class FailingReplica(MemorySQL):
            def apply_replication_fenced(self, *args, **kwargs):
                raise ConnectionError("replica unavailable")
        failing = FailingReplica()
        self.registry.unregister("sql", "replica")
        self.registry.register(BackendDescriptor(
            "replica", "sql", "mysql", "remote", role="replica", priority=2,
        ), failing)
        self.engine = SQLReplicationEngine(self.registry)
        self.engine.upsert(Document("doc-2", "retry me"), [])
        report = self.engine.reconcile_pending()
        self.assertEqual(report.failed, 1)
        self.assertEqual(len(self.primary.outbox), 1)
        self.assertIn("ConnectionError", self.primary.outbox[0]["last_error"])
        status = self.engine.status()[0]
        self.assertEqual((status.pending_count, status.failed_count, status.max_attempts), (1, 1, 1))

    def test_replica_target_identifiers_are_validated_before_registry_lookup(self):
        for targets in ([None], [""], ["   "], [[]], [1]):
            with self.subTest(targets=targets):
                with self.assertRaisesRegex(ValueError, "target_backend_ids must contain non-empty strings"):
                    self.engine.upsert(
                        Document("invalid-target", "must not mutate"), [],
                        target_backend_ids=targets,
                    )
        self.assertEqual(self.primary.outbox, [])
        self.assertIsNone(self.primary.get_document("invalid-target"))

    def test_replica_target_identifiers_are_canonicalized_before_persisting(self):
        queued = self.engine.upsert(
            Document("canonical-target", "canonical identity"), [],
            target_backend_ids=[" REPLICA "],
        )
        self.assertEqual([item[0] for item in queued], ["replica"])
        report = self.engine.reconcile_pending()
        self.assertEqual((report.replicated, report.failed), (1, 0))
        self.assertEqual(self.replica.get_document("canonical-target").text, "canonical identity")
        self.assertEqual(self.primary.outbox, [])

    def test_replica_target_aliases_cannot_bypass_duplicate_detection(self):
        with self.assertRaisesRegex(ValueError, "duplicate backend identities"):
            self.engine.upsert(
                Document("duplicate-target-alias", "must not mutate"), [],
                target_backend_ids=["replica", " REPLICA "],
            )
        self.assertEqual(self.primary.outbox, [])
        self.assertIsNone(self.primary.get_document("duplicate-target-alias"))

    def test_bootstrap_replica_canonicalizes_target_identity(self):
        primary_methods = (
            "create_replication_bootstrap_run", "get_replication_bootstrap_run",
            "claimed_replication_bootstrap_run", "list_documents_page",
            "list_document_chunks_page", "stage_bootstrap_document_page",
            "stage_bootstrap_chunk_page", "list_bootstrap_documents_page",
            "list_bootstrap_chunks_page", "record_bootstrap_fencing_token",
            "transition_replication_bootstrap_phase",
            "advance_replication_bootstrap_replica_cursor",
            "set_replication_bootstrap_verification_watermark",
            "replication_journal_high_watermark", "read_replication_journal_headers",
            "read_replication_journal_chunks_page", "apply_bootstrap_journal_event",
            "finish_replication_bootstrap_run",
        )
        target_methods = (
            "advance_replication_fence", "stage_replication_bootstrap_documents_fenced",
            "stage_replication_bootstrap_chunks_fenced",
            "finalize_replication_bootstrap_document_fenced",
            "delete_replication_bootstrap_orphan_page_fenced",
            "begin_replication_bootstrap_document_fenced",
            "audit_replication_bootstrap_staging_fenced",
            "clear_replication_bootstrap_target_staging_fenced",
            "repair_replication_bootstrap_chunk_drift_fenced",
            "list_replication_bootstrap_target_documents_page",
            "list_replication_bootstrap_target_chunks_page",
        )
        for name in primary_methods:
            setattr(self.primary, name, lambda *args, **kwargs: None)
        for name in target_methods:
            setattr(self.replica, name, lambda *args, **kwargs: None)
        self.primary.get_replication_bootstrap_run = lambda run_id: {
            "target_backend_id": "replica", "status": "complete",
            "phase": "complete", "verification_watermark": 7,
        }

        report = self.engine.bootstrap_replica(" REPLICA ", "completed-bootstrap")

        self.assertEqual(report.target_backend_id, "replica")
        self.assertEqual(
            (report.status, report.phase, report.verification_watermark, report.consistent),
            ("complete", "complete", 7, True),
        )

    def test_primary_cannot_be_selected_as_replica(self):
        with self.assertRaisesRegex(ValueError, "not a distinct SQL replica"):
            self.engine.upsert(Document("doc-3", "invalid"), [], target_backend_ids=["primary"])

    def test_stale_worker_token_is_rejected_after_newer_fence_is_accepted(self):
        group = self.engine._replication_group("replica")
        self.assertTrue(self.replica.advance_replication_fence(group, 8))
        with self.assertRaisesRegex(StaleReplicationTokenError, "stale fencing token"):
            self.replica.apply_replication_fenced(
                group, 7, "stale-doc", "upsert",
                {"document": {"id": "stale-doc", "text": "stale write", "metadata": {}}, "chunks": []},
            )
        self.assertIsNone(self.replica.get_document("stale-doc"))

    def test_active_worker_lease_skips_then_retry_reconciles(self):
        self.engine.upsert(Document("doc-4", "lease contention"), [])
        blocker = SQLLeaseCoordinator(self.primary, owner_id="blocker")
        lease = blocker.acquire(self.engine._lease_name("replica"), ttl_seconds=30)
        self.assertIsNotNone(lease)
        skipped = self.engine.reconcile_pending()
        self.assertEqual((skipped.replicated, skipped.lease_skipped), (0, 1))
        self.assertEqual(len(self.primary.outbox), 1)
        self.assertTrue(blocker.release(lease))

        retried = self.engine.reconcile_pending()
        self.assertEqual((retried.replicated, retried.lease_skipped), (1, 0))
        self.assertEqual(self.replica.get_document("doc-4").text, "lease contention")

    def test_same_engine_concurrent_calls_use_distinct_lease_owners(self):
        self.engine.upsert(Document("doc-5", "parallel worker lease"), [])
        apply_started = threading.Event()
        allow_apply = threading.Event()
        original_apply = self.replica.apply_replication_fenced

        def blocked_apply(*args, **kwargs):
            apply_started.set()
            if not allow_apply.wait(3):
                raise TimeoutError("test did not release the first worker")
            return original_apply(*args, **kwargs)

        self.replica.apply_replication_fenced = blocked_apply
        reports = []
        errors = []

        def run():
            try:
                reports.append(self.engine.reconcile_pending())
            except Exception as exc:
                errors.append(exc)

        first = threading.Thread(target=run)
        first.start()
        self.assertTrue(apply_started.wait(2))
        second = threading.Thread(target=run)
        second.start()
        second.join(2)
        allow_apply.set()
        first.join(2)

        self.assertFalse(errors)
        self.assertFalse(first.is_alive())
        self.assertFalse(second.is_alive())
        self.assertEqual(sum(report.replicated for report in reports), 1)
        self.assertEqual(sum(report.lease_skipped for report in reports), 1)
        self.assertEqual(self.primary.outbox, [])


    def test_parallel_reconciliation_runs_distinct_targets_concurrently_and_preserves_order(self):
        second = MemorySQL()
        self.registry.register(BackendDescriptor(
            "replica-2", "sql", "mysql", "remote", role="replica", priority=3,
        ), second)
        barrier = threading.Barrier(2)
        operation_order = {"replica": [], "replica-2": []}
        for target_id, provider in (("replica", self.replica), ("replica-2", second)):
            original_apply = provider.apply_replication_fenced

            def synchronized_apply(group, token, document_id, operation, payload,
                                   *, _target=target_id, _apply=original_apply):
                if not operation_order[_target]:
                    barrier.wait(timeout=3)
                operation_order[_target].append(operation)
                return _apply(group, token, document_id, operation, payload)

            provider.apply_replication_fenced = synchronized_apply

        document = Document("parallel-order", "version one")
        self.engine.upsert(document, [], target_backend_ids=("replica", "replica-2"))
        self.engine.delete("parallel-order", target_backend_ids=("replica", "replica-2"))
        report = self.engine.reconcile_pending(
            parallel_targets=True, max_target_workers=2,
        )

        self.assertEqual((report.scanned, report.replicated, report.failed), (4, 4, 0))
        self.assertEqual(operation_order["replica"], ["upsert", "delete"])
        self.assertEqual(operation_order["replica-2"], ["upsert", "delete"])
        self.assertIsNone(self.replica.get_document("parallel-order"))
        self.assertIsNone(second.get_document("parallel-order"))
        self.assertEqual(self.primary.outbox, [])

    def test_parallel_reconciliation_options_are_validated(self):
        with self.assertRaisesRegex(TypeError, "parallel_targets"):
            self.engine.reconcile_pending(parallel_targets=1)
        for workers in (True, 0, 33, 1.5):
            with self.subTest(workers=workers):
                with self.assertRaisesRegex(ValueError, "max_target_workers"):
                    self.engine.reconcile_pending(max_target_workers=workers)



    def test_batched_reconciliation_preserves_event_order_and_acknowledges_as_a_group(self):
        document = Document("batch-order", "before delete")
        self.engine.upsert(document, [], target_backend_ids=("replica",))
        self.engine.delete("batch-order", target_backend_ids=("replica",))

        report = self.engine.reconcile_pending(batch_size=8)

        self.assertEqual((report.scanned, report.replicated, report.failed), (2, 2, 0))
        self.assertIsNone(self.replica.get_document("batch-order"))
        self.assertEqual(self.primary.outbox, [])

    def test_failed_batch_falls_back_to_ordered_items_and_isolates_poison_event(self):
        class PoisonBatchReplica(MemorySQL):
            def apply_replication_fenced_batch(self, group, token, mutations):
                if any(item[0] == "poison-doc" for item in mutations):
                    raise ValueError("poison event")
                return super().apply_replication_fenced_batch(group, token, mutations)

            def apply_replication_fenced(self, group, token, document_id, operation, payload):
                if document_id == "poison-doc":
                    raise ValueError("poison event")
                return super().apply_replication_fenced(
                    group, token, document_id, operation, payload
                )

        poison_replica = PoisonBatchReplica()
        self.registry.unregister("sql", "replica")
        self.registry.register(BackendDescriptor(
            "replica", "sql", "mysql", "remote", role="replica", priority=2,
        ), poison_replica)
        self.engine = SQLReplicationEngine(self.registry, worker_id="poison-batch-test")
        for document_id in ("good-before", "poison-doc", "good-after"):
            self.engine.upsert(Document(document_id, document_id), [])

        report = self.engine.reconcile_pending(batch_size=3)

        self.assertEqual((report.scanned, report.replicated, report.failed), (3, 2, 1))
        self.assertEqual(len(self.primary.outbox), 1)
        self.assertEqual(self.primary.outbox[0]["document_id"], "poison-doc")
        self.assertIsNotNone(poison_replica.get_document("good-before"))
        self.assertIsNone(poison_replica.get_document("poison-doc"))
        self.assertIsNotNone(poison_replica.get_document("good-after"))


    def test_batch_size_falls_back_for_legacy_providers_without_batch_methods(self):
        primary = MemorySQL()
        replica = MemorySQL()
        primary.complete_replication_batch = None
        replica.apply_replication_fenced_batch = None
        registry = BackendRegistry()
        registry.register(BackendDescriptor(
            "legacy-primary", "sql", "postgresql", "remote", role="primary", priority=1,
        ), primary)
        registry.register(BackendDescriptor(
            "legacy-replica", "sql", "mysql", "remote", role="replica", priority=2,
        ), replica)
        engine = SQLReplicationEngine(registry, worker_id="legacy-batch-fallback")
        engine.upsert(Document("legacy-batch-doc", "sequential fallback"), [])

        report = engine.reconcile_pending(batch_size=16)

        self.assertEqual((report.replicated, report.failed), (1, 0))
        self.assertEqual(primary.outbox, [])
        self.assertEqual(replica.get_document("legacy-batch-doc").text, "sequential fallback")

    def test_batch_size_is_bounded_and_incomplete_batch_contract_is_rejected(self):
        for value in (True, 0, 257, 1.5):
            with self.subTest(value=value):
                with self.assertRaisesRegex(ValueError, "batch_size"):
                    self.engine.reconcile_pending(batch_size=value)
        self.engine.upsert(Document("incomplete-batch-contract", "queued"), [])
        self.replica.apply_replication_fenced_batch = None
        with self.assertRaisesRegex(TypeError, "incomplete batch contract"):
            self.engine.reconcile_pending(batch_size=2)



    def test_reconcile_refreshes_outbox_after_lease_to_avoid_stale_replay(self):
        self.engine.upsert(Document("lease-refresh", "old version"), [])
        original_pending = self.primary.pending_replication
        stale_snapshot_ready = threading.Event()
        release_stale_worker = threading.Event()

        def delayed_pending(*, limit=100, target_backend_id=None):
            snapshot = original_pending(limit=limit, target_backend_id=target_backend_id)
            if target_backend_id is None and not stale_snapshot_ready.is_set():
                stale_snapshot_ready.set()
                if not release_stale_worker.wait(3):
                    raise TimeoutError("test did not release the stale worker")
            return snapshot

        self.primary.pending_replication = delayed_pending
        stale_reports = []
        stale_errors = []

        def run_stale_worker():
            try:
                stale_reports.append(self.engine.reconcile_pending())
            except Exception as exc:
                stale_errors.append(exc)

        stale_worker = threading.Thread(target=run_stale_worker)
        stale_worker.start()
        self.assertTrue(stale_snapshot_ready.wait(2))

        # A second worker drains the old event, then a newer revision. The
        # first worker still holds its pre-lease snapshot of only the old event.
        fresh_engine = SQLReplicationEngine(self.registry, worker_id="fresh-worker")
        fresh_old = fresh_engine.reconcile_pending()
        self.assertEqual((fresh_old.replicated, fresh_old.failed), (1, 0))
        fresh_engine.upsert(Document("lease-refresh", "new version"), [])
        fresh_new = fresh_engine.reconcile_pending()
        self.assertEqual((fresh_new.replicated, fresh_new.failed), (1, 0))
        self.assertEqual(self.replica.get_document("lease-refresh").text, "new version")

        release_stale_worker.set()
        stale_worker.join(3)
        self.assertFalse(stale_worker.is_alive())
        self.assertFalse(stale_errors)
        self.assertEqual(len(stale_reports), 1)
        self.assertEqual(self.replica.get_document("lease-refresh").text, "new version")
        self.assertEqual(self.primary.outbox, [])


    def test_lease_renewal_error_only_fails_unacknowledged_items(self):
        self.engine.upsert(Document("ack-before-renew-error", "already applied"), [])
        self.engine.upsert(Document("pending-at-renew-error", "still pending"), [])
        original_renew = self.primary.renew_coordination_lease
        renew_calls = 0

        def fail_second_renew(lease_name, owner_id, fencing_token, *, ttl_seconds):
            nonlocal renew_calls
            renew_calls += 1
            if renew_calls == 2:
                raise ConnectionError("lease renewal database unavailable")
            return original_renew(
                lease_name, owner_id, fencing_token, ttl_seconds=ttl_seconds
            )

        self.primary.renew_coordination_lease = fail_second_renew

        report = self.engine.reconcile_pending()

        self.assertEqual(report.replicated, 1)
        self.assertEqual(report.failed, 1)
        self.assertEqual(len(report.failures), 1)
        self.assertEqual(report.failures[0].item_id, self.primary.outbox[0]["id"])
        self.assertEqual(self.primary.outbox[0]["document_id"], "pending-at-renew-error")
        self.assertIsNotNone(self.replica.get_document("ack-before-renew-error"))
        self.assertIsNone(self.replica.get_document("pending-at-renew-error"))


if __name__ == "__main__":
    unittest.main()
