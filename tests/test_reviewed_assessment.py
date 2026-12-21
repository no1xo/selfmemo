import json
import sqlite3
import tempfile
import unittest
from pathlib import Path

from selfmemo import (
    FactualityAssessment,
    FactualityCase,
    ReviewedFactualityAssessor,
    SQLiteReviewedAssessmentStore,
)


class ReviewedAssessmentStoreTests(unittest.TestCase):
    def setUp(self):
        self.store = SQLiteReviewedAssessmentStore()
        self.case = FactualityCase(
            "case-1", "Does the service require signed requests?",
            acceptable_answers=("The service requires signed requests.",),
        )
        self.response = "The service requires signed requests."
        self.assessment = FactualityAssessment(
            asserted_claims=(self.response,),
            supported_claims=(self.response,),
            unsupported_claims=(),
            unverifiable_claims=(),
            evidence_ids_by_claim={self.response: ("security-evidence",)},
        )

    def tearDown(self):
        self.store.close()

    def test_review_is_bound_to_exact_case_and_response(self):
        self.store.record(
            case=self.case,
            response_text=self.response,
            assessment=self.assessment,
            assessed_by="reviewer-1",
            rationale="Checked against the approved security specification.",
        )
        assessor = ReviewedFactualityAssessor(self.store)
        self.assertEqual(
            assessor.assess(self.case, self.response),
            self.assessment,
        )
        with self.assertRaises(KeyError):
            assessor.assess(self.case, self.response + " Extra unsupported claim.")

    def test_jsonl_export_import_round_trip_and_idempotency(self):
        self.store.record(
            case=self.case,
            response_text=self.response,
            assessment=self.assessment,
            assessed_by="reviewer-1",
            rationale="Checked against the approved security specification.",
        )
        exported = self.store.export_jsonl()
        imported = SQLiteReviewedAssessmentStore()
        try:
            self.assertEqual(imported.import_jsonl(exported), 1)
            self.assertEqual(imported.import_jsonl(exported), 0)
            self.assertEqual(
                ReviewedFactualityAssessor(imported).assess(self.case, self.response),
                self.assessment,
            )
        finally:
            imported.close()

    def test_jsonl_import_is_atomic_when_a_later_line_is_invalid(self):
        source = SQLiteReviewedAssessmentStore()
        try:
            source.record(
                case=self.case,
                response_text=self.response,
                assessment=self.assessment,
                assessed_by="reviewer-1",
                rationale="Independent review.",
            )
            valid_line = source.export_jsonl()
        finally:
            source.close()
        with self.assertRaisesRegex(ValueError, "line 2"):
            self.store.import_jsonl(valid_line + "\n{not-json}")
        self.assertEqual(self.store.records(), [])

    def test_conflicting_review_cannot_overwrite_existing_record(self):
        self.store.record(
            case=self.case,
            response_text=self.response,
            assessment=self.assessment,
            assessed_by="reviewer-1",
            rationale="Initial independent review.",
        )
        conflicting = FactualityAssessment(
            asserted_claims=(self.response,),
            supported_claims=(),
            unsupported_claims=(self.response,),
            unverifiable_claims=(),
        )
        with self.assertRaisesRegex(ValueError, "immutable assessment already exists"):
            self.store.record(
                case=self.case,
                response_text=self.response,
                assessment=conflicting,
                assessed_by="reviewer-2",
                rationale="Conflicting review.",
            )

    def test_review_ledger_rejects_update_and_delete(self):
        self.store.record(
            case=self.case,
            response_text=self.response,
            assessment=self.assessment,
            assessed_by="reviewer-1",
            rationale="Independent review.",
        )
        with self.assertRaises(sqlite3.IntegrityError):
            self.store._connection.execute(
                "UPDATE reviewed_assessments SET rationale='changed'"
            )
        with self.assertRaises(sqlite3.IntegrityError):
            self.store._connection.execute("DELETE FROM reviewed_assessments")

    def test_jsonl_import_rejects_malformed_records(self):
        with self.assertRaisesRegex(ValueError, "line 1"):
            self.store.import_jsonl("{not-json}")

    def test_existing_database_is_migrated_with_default_reviewer_role(self):
        with tempfile.TemporaryDirectory() as directory:
            database = Path(directory) / "legacy.sqlite3"
            connection = sqlite3.connect(database)
            connection.execute("""
                CREATE TABLE reviewed_assessments (
                    case_id TEXT NOT NULL,
                    response_sha256 TEXT NOT NULL,
                    assessed_by TEXT NOT NULL,
                    rationale TEXT NOT NULL,
                    assessment_json TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    PRIMARY KEY(case_id, response_sha256)
                )
            """)
            payload = json.dumps({
                "asserted_claims": [self.response],
                "supported_claims": [self.response],
                "unsupported_claims": [],
                "unverifiable_claims": [],
                "corrections": [],
                "evidence_ids_by_claim": {self.response: ["security-evidence"]},
            })
            import hashlib
            digest = hashlib.sha256(self.response.encode("utf-8")).hexdigest()
            connection.execute("""
                INSERT INTO reviewed_assessments
                VALUES (?, ?, ?, ?, ?, ?)
            """, (
                self.case.id, digest, "legacy-reviewer", "Legacy review",
                payload, "2026-12-20T00:00:00+00:00",
            ))
            connection.commit()
            connection.close()

            migrated = SQLiteReviewedAssessmentStore(database)
            try:
                records = migrated.records()
                self.assertEqual(len(records), 1)
                self.assertEqual(records[0].assessor_role, "reviewer")
                self.assertEqual(records[0].assessment, self.assessment)
            finally:
                migrated.close()

    def test_invalid_review_metadata_and_unreviewed_response_are_rejected(self):
        with self.assertRaises(ValueError):
            self.store.record(
                case=self.case,
                response_text=self.response,
                assessment=self.assessment,
                assessed_by=" ",
                rationale="Independent review.",
            )
        with self.assertRaises(KeyError):
            ReviewedFactualityAssessor(self.store).assess(self.case, "different response")


if __name__ == "__main__":
    unittest.main()
