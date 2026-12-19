import unittest

from selfmemo import (
    BackendDescriptor, BackendRegistry, Chunk, Document,
    SQLReplicationEngine,
)


class MemorySQL:
    def __init__(self):
        self.documents = {}
        self.outbox = []
        self.next_id = 1

    def upsert_document(self, document, chunks):
        self.documents[document.id] = (document, list(chunks))

    def get_document(self, document_id):
        item = self.documents.get(document_id)
        return None if item is None else item[0]

    def delete_document(self, document_id):
        return self.documents.pop(document_id, None) is not None

    def search(self, query, *, limit=5):
        return []

    def upsert_document_with_replication_outbox(self, document, chunks, target_backend_ids):
        self.upsert_document(document, chunks)
        result = []
        for target in target_backend_ids:
            item = {"id": self.next_id, "target_backend_id": target, "document_id": document.id,
                    "operation": "upsert", "revision": 1, "payload": {
                        "document": {"id": document.id, "text": document.text, "metadata": document.metadata},
                        "chunks": [{"id": c.id, "document_id": c.document_id, "text": c.text,
                                    "ordinal": c.ordinal, "metadata": c.metadata} for c in chunks]}}
            self.next_id += 1
            self.outbox.append(item)
            result.append((target, item["id"], item["revision"]))
        return result

    def delete_document_with_replication_outbox(self, document_id, target_backend_ids):
        deleted = self.delete_document(document_id)
        result = []
        for target in target_backend_ids:
            item = {"id": self.next_id, "target_backend_id": target, "document_id": document_id,
                    "operation": "delete", "revision": 1, "payload": {}}
            self.next_id += 1
            self.outbox.append(item)
            result.append((target, item["id"], item["revision"]))
        return deleted, result

    def pending_replication(self, *, limit=100):
        return list(self.outbox[:limit])

    def complete_replication(self, item_id, revision):
        for item in list(self.outbox):
            if item["id"] == item_id and item["revision"] == revision:
                self.outbox.remove(item)
                return True
        return False

    def fail_replication(self, item_id, revision, error):
        for item in self.outbox:
            if item["id"] == item_id and item["revision"] == revision:
                item["attempts"] = item.get("attempts", 0) + 1
                item["last_error"] = error
                return True
        return False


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
        self.engine = SQLReplicationEngine(self.registry)

    def test_atomic_intent_delivery_upsert_and_delete(self):
        document = Document("doc-1", "durable replication content", {"source": "test"})
        chunks = [Chunk("chunk-1", "doc-1", "durable replication content", 0, {"kind": "body"})]
        queued = self.engine.upsert(document, chunks)
        self.assertEqual([item[0] for item in queued], ["replica"])
        self.assertEqual(len(self.primary.outbox), 1)

        report = self.engine.reconcile_pending()
        self.assertEqual((report.scanned, report.replicated, report.failed), (1, 1, 0))
        self.assertEqual(self.replica.get_document("doc-1"), document)
        self.assertEqual(self.primary.outbox, [])

        deleted, queued = self.engine.delete("doc-1")
        self.assertTrue(deleted)
        self.assertEqual(len(queued), 1)
        report = self.engine.reconcile_pending()
        self.assertEqual(report.replicated, 1)
        self.assertIsNone(self.replica.get_document("doc-1"))

    def test_replica_failure_is_retained_for_retry(self):
        class FailingReplica(MemorySQL):
            def upsert_document(self, document, chunks):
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

    def test_primary_cannot_be_selected_as_replica(self):
        with self.assertRaisesRegex(ValueError, "not a distinct SQL replica"):
            self.engine.upsert(Document("doc-3", "invalid"), [], target_backend_ids=["primary"])


if __name__ == "__main__":
    unittest.main()
