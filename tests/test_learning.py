import sqlite3
import tempfile
import unittest
from pathlib import Path

from selfmemo import (
    LearnedRule, LearningEngine, LearningExperience, LearningFeedback,
    SQLiteLearningStore,
)


class LearningEngineTests(unittest.TestCase):
    def setUp(self):
        self.store = SQLiteLearningStore()
        self.engine = LearningEngine(self.store)

    def tearDown(self):
        self.store.close()

    def test_learning_records_reject_non_string_timestamps(self):
        with self.assertRaisesRegex(TypeError, "timestamp must be a string"):
            LearningExperience(
                id="experience", task="task", input_text="input",
                output_text="output", created_at=123,
            )
        with self.assertRaisesRegex(TypeError, "timestamp must be a string"):
            LearningFeedback(
                id="feedback", experience_id="experience", score=0.5,
                created_at=123,
            )

    def test_corrective_feedback_becomes_model_independent_guidance(self):
        experience = self.engine.observe(
            task="write python tests",
            input_text="Create a test for a parser.",
            output_text="The initial test omitted malformed input.",
            provider="provider-a", model="model-a",
            now="2026-01-01T00:00:00Z",
        )
        self.engine.feedback(
            experience.id, score=-1.0,
            correction="Always include malformed-input and boundary cases.",
            feedback_id="feedback-1", now="2026-01-01T00:01:00Z",
        )
        rules = self.engine.recall("write python tests")
        self.assertEqual(len(rules), 1)
        self.assertIn("malformed-input", rules[0].guidance)
        self.assertEqual(rules[0].confidence, 0.5)
        # Provider/model provenance does not constrain retrieval.
        self.assertEqual(rules[0].source_experience_id, experience.id)

    def test_rating_without_correction_does_not_invent_a_rule(self):
        experience = self.engine.observe(
            task="summarize documents", input_text="Document", output_text="Summary"
        )
        self.engine.feedback(experience.id, score=1.0)
        self.assertEqual(self.engine.recall("summarize documents"), [])

    def test_feedback_requires_existing_experience(self):
        with self.assertRaises(KeyError):
            self.engine.feedback("missing", score=0.5)

    def test_learning_feedback_rejects_non_string_identity_and_text_fields(self):
        valid = {
            "id": "feedback",
            "experience_id": "experience",
            "score": 0.5,
        }
        for field in ("id", "experience_id", "correction", "notes"):
            with self.subTest(field=field):
                values = dict(valid)
                if field in {"id", "experience_id"}:
                    values[field] = 123
                else:
                    values[field] = 123
                with self.assertRaises(TypeError):
                    LearningFeedback(**values)

    def test_learning_feedback_rejects_non_numeric_score(self):
        with self.assertRaises(TypeError):
            LearningFeedback(
                id="feedback", experience_id="experience", score="0.5"
            )
        with self.assertRaises(TypeError):
            LearningFeedback(
                id="feedback", experience_id="experience", score=True
            )

        with self.assertRaises(ValueError):
            LearningFeedback(
                id="feedback", experience_id="experience", score=10 ** 1000
            )

    def test_invalid_feedback_score_is_rejected(self):
        experience = self.engine.observe(task="task", input_text="input", output_text="output")
        with self.assertRaises(ValueError):
            self.engine.feedback(experience.id, score=1.1)

    def test_rule_persistence_rejects_invalid_fields_before_sqlite_write(self):
        invalid_rules = (
            LearnedRule(
                id="rule", task="", guidance="guidance",
                source_experience_id="experience", source_feedback_id="feedback",
                confidence=0.5, created_at="2026-01-01T00:00:00Z",
            ),
            LearnedRule(
                id="rule", task="task", guidance=123,
                source_experience_id="experience", source_feedback_id="feedback",
                confidence=0.5, created_at="2026-01-01T00:00:00Z",
            ),
        )
        for rule in invalid_rules:
            with self.subTest(rule=rule):
                with self.assertRaises((TypeError, ValueError)):
                    self.store.record_rule(rule)

        for confidence, error in (
            (True, TypeError),
            ("0.5", TypeError),
            (float("inf"), ValueError),
            (1.1, ValueError),
        ):
            with self.subTest(confidence=confidence):
                rule = LearnedRule(
                    id="rule", task="task", guidance="guidance",
                    source_experience_id="experience", source_feedback_id="feedback",
                    confidence=confidence, created_at="2026-01-01T00:00:00Z",
                )
                with self.assertRaises(error):
                    self.store.record_rule(rule)

        self.assertEqual(
            self.store._connection.execute("SELECT COUNT(*) FROM learned_rules").fetchone()[0],
            0,
        )

    def test_feedback_and_derived_rule_roll_back_together(self):
        experience = self.engine.observe(
            task="transactional feedback", input_text="input", output_text="output"
        )
        self.store._connection.execute("""
            CREATE TRIGGER reject_learned_rule
            BEFORE INSERT ON learned_rules
            BEGIN
                SELECT RAISE(ABORT, 'injected learned-rule failure');
            END
        """)

        with self.assertRaisesRegex(sqlite3.IntegrityError, "injected learned-rule failure"):
            self.engine.feedback(
                experience.id, score=-1.0,
                correction="A correction must be persisted atomically.",
                feedback_id="atomic-feedback",
            )

        feedback_count = self.store._connection.execute(
            "SELECT COUNT(*) FROM learning_feedback WHERE id=?",
            ("atomic-feedback",),
        ).fetchone()[0]
        self.assertEqual(feedback_count, 0)
        self.assertEqual(self.engine.recall("transactional feedback"), [])

    def test_feedback_transaction_rolls_back_on_base_exception(self):
        experience = self.engine.observe(
            task="interrupt-safe feedback", input_text="input", output_text="output"
        )

        class InjectedAbort(BaseException):
            pass

        def abort_rule_insert(_rule):
            raise InjectedAbort("simulated cancellation")

        original_insert_rule = self.store._insert_rule
        self.store._insert_rule = abort_rule_insert
        try:
            with self.assertRaisesRegex(InjectedAbort, "simulated cancellation"):
                self.engine.feedback(
                    experience.id, score=-1.0,
                    correction="This rule must not be partially persisted.",
                    feedback_id="base-exception-feedback",
                )
        finally:
            self.store._insert_rule = original_insert_rule

        self.assertFalse(self.store._connection.in_transaction)
        count = self.store._connection.execute(
            "SELECT COUNT(*) FROM learning_feedback WHERE id=?",
            ("base-exception-feedback",),
        ).fetchone()[0]
        self.assertEqual(count, 0)

    def test_experience_and_learned_rule_survive_restart(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "learning.db"
            with SQLiteLearningStore(path) as store:
                engine = LearningEngine(store)
                item = engine.observe(
                    task="database migrations", input_text="input", output_text="output",
                    provider="model-x", model="model-x-v1", experience_id="exp-1",
                )
                engine.feedback(
                    item.id, score=0.8, correction="Use transactional schema changes.",
                    feedback_id="fb-1",
                )
            with SQLiteLearningStore(path) as reopened:
                engine = LearningEngine(reopened)
                self.assertEqual(engine.store.get_experience("exp-1").model, "model-x-v1")
                self.assertEqual(
                    engine.recall("database migrations")[0].guidance,
                    "Use transactional schema changes.",
                )


if __name__ == "__main__":
    unittest.main()
