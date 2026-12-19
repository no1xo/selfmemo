import tempfile
import unittest
from pathlib import Path
from selfmemo import MemoryEngine, MemoryRecord, SQLiteMemoryStore

class MemoryEngineTests(unittest.TestCase):
    def setUp(self):
        self.store = SQLiteMemoryStore()
        self.engine = MemoryEngine(self.store)
    def tearDown(self): self.store.close()

    def test_remember_get_and_type_filtered_recall(self):
        self.engine.remember(MemoryRecord("event-1", "The database migration completed successfully.",
                                           "episodic", importance=0.8, confidence=0.9))
        self.engine.remember(MemoryRecord("fact-1", "Database indexes improve query performance.",
                                           "semantic", importance=0.6))
        results = self.engine.recall("database", memory_type="semantic")
        self.assertEqual([item.memory.id for item in results], ["fact-1"])
        self.assertEqual(self.engine.get("event-1").memory_type, "episodic")

    def test_recall_updates_access_metadata(self):
        self.engine.remember(MemoryRecord("m1", "The local database is reliable.", "semantic"))
        result = self.engine.recall("database", now="2026-01-01T00:00:00Z")[0]
        self.assertEqual(result.memory.access_count, 1)
        self.assertEqual(result.memory.last_accessed_at, "2026-01-01T00:00:00+00:00")
        result2 = self.engine.recall("database", now="2026-01-02T00:00:00Z")[0]
        self.assertEqual(result2.memory.access_count, 2)

    def test_importance_and_confidence_affect_ranking_after_lexical_match(self):
        self.engine.remember(MemoryRecord("low", "Python database transaction safety.", "semantic",
                                           importance=0.1, confidence=0.2))
        self.engine.remember(MemoryRecord("high", "Python database transaction safety.", "semantic",
                                           importance=0.9, confidence=1.0))
        results = self.engine.recall("database")
        self.assertEqual(results[0].memory.id, "high")
        self.assertGreater(results[0].score, results[1].score)

    def test_reinforce_clamps_values_and_preserves_identity(self):
        self.engine.remember(MemoryRecord("m1", "A useful operational procedure.", "procedural",
                                           importance=0.95, confidence=0.98))
        updated = self.engine.reinforce("m1", importance_delta=0.2, confidence_delta=0.1,
                                        now="2026-01-01T00:00:00Z")
        self.assertEqual(updated.importance, 1.0)
        self.assertEqual(updated.confidence, 1.0)
        self.assertEqual(updated.created_at, self.engine.get("m1").created_at)
        self.assertEqual(updated.updated_at, "2026-01-01T00:00:00+00:00")

    def test_expired_memories_are_not_recalled_and_can_be_pruned(self):
        self.engine.remember(MemoryRecord("expired", "Old database configuration.", "semantic",
                                           expires_at="2025-12-31T00:00:00Z"))
        self.engine.remember(MemoryRecord("live", "Current database configuration.", "semantic"))
        results = self.engine.recall("database", now="2026-01-01T00:00:00Z")
        self.assertEqual([item.memory.id for item in results], ["live"])
        self.assertEqual(self.engine.prune_expired(now="2026-01-01T00:00:00Z"), 1)
        self.assertIsNone(self.engine.get("expired"))

    def test_forget_removes_record_from_recall(self):
        self.engine.remember(MemoryRecord("m1", "Remember this database fact.", "semantic"))
        self.assertTrue(self.engine.forget("m1"))
        self.assertFalse(self.engine.forget("m1"))
        self.assertEqual(self.engine.recall("database"), [])

    def test_invalid_records_and_recall_arguments(self):
        with self.assertRaises(ValueError): MemoryRecord("m", "x", "unknown")
        with self.assertRaises(ValueError): MemoryRecord("m", "x", "semantic", importance=1.1)
        with self.assertRaises(ValueError): MemoryRecord("m", "x", "semantic", confidence=-0.1)
        with self.assertRaises(ValueError): MemoryRecord("m", "x", "semantic", created_at="2026-01-01")
        with self.assertRaises(ValueError): self.engine.recall("query", limit=0)
        with self.assertRaises(ValueError): self.engine.recall("query", memory_type="unknown")

    def test_empty_query_returns_no_results(self):
        self.engine.remember(MemoryRecord("m1", "Some memory content.", "semantic"))
        self.assertEqual(self.engine.recall("   "), [])

class MemoryPersistenceTests(unittest.TestCase):
    def test_records_survive_reopening_database(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "memory.db"
            with SQLiteMemoryStore(path) as store:
                MemoryEngine(store).remember(MemoryRecord("persisted", "Persistent memory content.",
                                                           "episodic", metadata={"source": "test"}))
            with SQLiteMemoryStore(path) as reopened:
                memory = MemoryEngine(reopened).get("persisted")
                self.assertEqual(memory.content, "Persistent memory content.")
                self.assertEqual(memory.metadata["source"], "test")

if __name__ == "__main__": unittest.main()
