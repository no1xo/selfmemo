from concurrent.futures import ThreadPoolExecutor
import sqlite3
import threading
import tempfile
import unittest
from pathlib import Path

from selfmemo import (
    LearningContextAssembler, LearningEngine, SQLiteKnowledgeStore,
    SQLiteLearningStore, TokenBudget,
)


class LearningRuleLifecycleTests(unittest.TestCase):
    def setUp(self):
        self.store = SQLiteLearningStore()
        self.engine = LearningEngine(self.store)

    def tearDown(self):
        self.store.close()

    def add_rule(self, *, task="write python tests", guidance, suffix):
        experience = self.engine.observe(
            task=task,
            input_text="Review the previous response.",
            output_text="The response needs correction.",
            experience_id=f"experience-{suffix}",
            now="2026-02-01T00:00:00+00:00",
        )
        self.engine.feedback(
            experience.id,
            score=-1.0,
            correction=guidance,
            feedback_id=f"feedback-{suffix}",
            now="2026-02-01T00:01:00+00:00",
        )
        return next(rule for rule in self.engine.recall(task, limit=20)
                    if rule.guidance == guidance)

    def test_superseded_rule_is_not_recalled_and_history_is_preserved(self):
        old = self.add_rule(guidance="Always add parser boundary tests.", suffix="old")
        replacement = self.add_rule(guidance="Add malformed, boundary, and regression tests.", suffix="new")

        self.engine.supersede_rule(
            old.id, replacement.id, actor="maintainer",
            rationale="The newer correction replaces the narrower guidance.",
            now="2026-02-02T00:00:00+00:00",
        )

        self.assertEqual(self.engine.rule_status(old.id), "superseded")
        self.assertEqual([item.id for item in self.engine.recall("write python tests")], [replacement.id])
        events = self.engine.rule_events(old.id)
        self.assertEqual([event.event_type for event in events], ["created", "superseded"])
        self.assertEqual(events[-1].related_rule_id, replacement.id)
        with self.assertRaisesRegex(ValueError, "only active rules"):
            self.engine.supersede_rule(
                old.id, replacement.id, actor="maintainer", rationale="Duplicate transition."
            )

    def test_retracted_rule_never_reappears_after_restart(self):
        with tempfile.TemporaryDirectory() as directory:
            database = Path(directory) / "learning.db"
            store = SQLiteLearningStore(database)
            engine = LearningEngine(store)
            experience = engine.observe(
                task="summarize technical documents", input_text="input",
                output_text="output", experience_id="exp-retract",
            )
            engine.feedback(
                experience.id, score=-1,
                correction="Use the old deprecated API.", feedback_id="fb-retract",
            )
            rule = engine.recall("summarize technical documents")[0]
            engine.retract_rule(
                rule.id, actor="reviewer", rationale="The referenced API is deprecated."
            )
            self.assertEqual(engine.recall("summarize technical documents"), [])
            store.close()

            reopened = SQLiteLearningStore(database)
            try:
                restored = LearningEngine(reopened)
                self.assertEqual(restored.rule_status(rule.id), "retracted")
                self.assertEqual(restored.recall("summarize technical documents"), [])
                self.assertEqual(
                    [event.event_type for event in restored.rule_events(rule.id)],
                    ["created", "retracted"],
                )
            finally:
                reopened.close()

    def test_conflicting_guidance_is_withheld_until_explicit_resolution(self):
        preferred = self.add_rule(guidance="Use pytest fixtures for shared setup.", suffix="preferred")
        conflicting = self.add_rule(guidance="Avoid pytest fixtures for shared setup.", suffix="conflicting")

        conflict_id = self.engine.mark_rule_conflict(
            preferred.id, conflicting.id, actor="reviewer",
            rationale="These rules prescribe incompatible fixture policies.",
        )
        self.assertEqual(self.engine.rule_status(preferred.id), "conflicted")
        self.assertEqual(self.engine.rule_status(conflicting.id), "conflicted")
        self.assertEqual(self.engine.recall("write python tests"), [])

        self.engine.resolve_rule_conflict(
            conflict_id,
            keep_rule_id=preferred.id,
            retire_rule_id=conflicting.id,
            disposition="superseded",
            actor="reviewer",
            rationale="The project test policy explicitly requires shared fixtures.",
        )
        self.assertEqual(self.engine.rule_status(preferred.id), "active")
        self.assertEqual(self.engine.rule_status(conflicting.id), "superseded")
        self.assertEqual([item.id for item in self.engine.recall("write python tests")], [preferred.id])
        self.assertEqual(
            [event.event_type for event in self.engine.rule_events(conflicting.id)],
            ["created", "conflict_marked", "superseded"],
        )

    def test_invalid_conflict_and_transition_inputs_fail_closed(self):
        first = self.add_rule(guidance="Use strict parser validation.", suffix="one")
        other_task = self.add_rule(
            task="write database migrations",
            guidance="Use strict migration validation.",
            suffix="two",
        )
        with self.assertRaisesRegex(ValueError, "same task"):
            self.engine.mark_rule_conflict(
                first.id, other_task.id, actor="reviewer", rationale="Different tasks."
            )
        with self.assertRaisesRegex(ValueError, "actor"):
            self.engine.retract_rule(first.id, actor=" ", rationale="No actor.")
        with self.assertRaisesRegex(ValueError, "rationale"):
            self.engine.retract_rule(first.id, actor="reviewer", rationale=" ")
        with self.assertRaisesRegex(ValueError, "disposition"):
            self.engine.resolve_rule_conflict(
                "missing", keep_rule_id=first.id, retire_rule_id=other_task.id,
                disposition="active", actor="reviewer", rationale="Invalid disposition.",
            )

    def test_retracted_guidance_is_removed_from_generation_context(self):
        rule = self.add_rule(
            guidance="Use the deprecated parser compatibility path.",
            suffix="context",
        )
        knowledge = SQLiteKnowledgeStore()
        try:
            assembler = LearningContextAssembler(self.engine, knowledge)
            before = assembler.assemble("write python tests", TokenBudget(10000))
            self.assertEqual([item.id for item in before.rules], [rule.id])
            self.assertIn("unverified", before.text)
            self.engine.retract_rule(
                rule.id, actor="maintainer",
                rationale="The compatibility path is no longer supported.",
            )
            after = assembler.assemble("write python tests", TokenBudget(10000))
            self.assertEqual(after.rules, ())
            self.assertNotIn("deprecated parser compatibility path", after.text)
            self.assertEqual(after.claims, ())
        finally:
            knowledge.close()

    def test_lifecycle_event_ledger_rejects_update_and_delete(self):
        rule = self.add_rule(guidance="Add explicit parser error tests.", suffix="immutable")
        event = self.engine.rule_events(rule.id)[0]
        with self.assertRaises(sqlite3.IntegrityError):
            self.store._connection.execute(
                "UPDATE learned_rule_events SET rationale='rewritten' WHERE event_id=?",
                (event.event_id,),
            )
        with self.assertRaises(sqlite3.IntegrityError):
            self.store._connection.execute(
                "DELETE FROM learned_rule_events WHERE event_id=?", (event.event_id,)
            )
        self.assertEqual(self.engine.rule_events(rule.id)[0].rationale,
                         "Created from explicit corrective feedback.")

    def test_concurrent_retractions_are_serialized_and_only_one_wins(self):
        with tempfile.TemporaryDirectory() as directory:
            database = Path(directory) / "concurrent.db"
            initial = SQLiteLearningStore(database)
            initial_engine = LearningEngine(initial)
            experience = initial_engine.observe(
                task="write concurrent tests", input_text="input", output_text="output",
                experience_id="exp-concurrent",
            )
            initial_engine.feedback(
                experience.id, score=-1, correction="Use a deterministic barrier.",
                feedback_id="fb-concurrent",
            )
            rule_id = initial_engine.recall("write concurrent tests")[0].id
            initial.close()

            barrier = threading.Barrier(2)

            def retract(actor):
                store = SQLiteLearningStore(database)
                try:
                    engine = LearningEngine(store)
                    barrier.wait(timeout=5)
                    try:
                        engine.retract_rule(
                            rule_id, actor=actor, rationale="Concurrent lifecycle transition."
                        )
                    except ValueError:
                        return "rejected"
                    return "retracted"
                finally:
                    store.close()

            with ThreadPoolExecutor(max_workers=2) as executor:
                results = list(executor.map(retract, ("reviewer-a", "reviewer-b")))

            self.assertCountEqual(results, ["retracted", "rejected"])
            reopened = SQLiteLearningStore(database)
            try:
                engine = LearningEngine(reopened)
                self.assertEqual(engine.rule_status(rule_id), "retracted")
                transitions = [
                    event for event in engine.rule_events(rule_id)
                    if event.event_type == "retracted"
                ]
                self.assertEqual(len(transitions), 1)
            finally:
                reopened.close()

    def test_existing_database_rules_migrate_as_active(self):
        with tempfile.TemporaryDirectory() as directory:
            database = Path(directory) / "legacy.db"
            connection = sqlite3.connect(database)
            connection.executescript("""
                CREATE TABLE learning_experiences (
                    id TEXT PRIMARY KEY, task TEXT NOT NULL, input_text TEXT NOT NULL,
                    output_text TEXT NOT NULL, provider TEXT NOT NULL, model TEXT NOT NULL,
                    metadata_json TEXT NOT NULL, created_at TEXT NOT NULL
                );
                CREATE TABLE learning_feedback (
                    id TEXT PRIMARY KEY, experience_id TEXT NOT NULL,
                    score REAL NOT NULL, correction TEXT, notes TEXT NOT NULL,
                    created_at TEXT NOT NULL
                );
                CREATE TABLE learned_rules (
                    id TEXT PRIMARY KEY, task TEXT NOT NULL, guidance TEXT NOT NULL,
                    source_experience_id TEXT NOT NULL, source_feedback_id TEXT NOT NULL UNIQUE,
                    confidence REAL NOT NULL, created_at TEXT NOT NULL
                );
                CREATE VIRTUAL TABLE learned_rules_fts
                USING fts5(rule_id UNINDEXED, task, guidance, tokenize='unicode61');
                INSERT INTO learned_rules VALUES (
                    'legacy-rule', 'write python tests', 'Keep a malformed-input test.',
                    'legacy-experience', 'legacy-feedback', 0.5,
                    '2026-01-01T00:00:00+00:00'
                );
                INSERT INTO learned_rules_fts VALUES (
                    'legacy-rule', 'write python tests', 'Keep a malformed-input test.'
                );
            """)
            connection.commit()
            connection.close()

            migrated = SQLiteLearningStore(database)
            try:
                engine = LearningEngine(migrated)
                self.assertEqual(engine.rule_status("legacy-rule"), "active")
                self.assertEqual(
                    [item.id for item in engine.recall("write python tests")],
                    ["legacy-rule"],
                )
                self.assertEqual(engine.rule_events("legacy-rule"), [])
            finally:
                migrated.close()


if __name__ == "__main__":
    unittest.main()
