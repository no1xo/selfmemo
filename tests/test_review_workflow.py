import json
import unittest

from selfmemo import (
    FactualityAssessment,
    FactualityCase,
    FactualityDataset,
    ReviewedAssessmentWorkflow,
    SQLiteReviewedAssessmentStore,
)


class ReviewedAssessmentWorkflowTests(unittest.TestCase):
    def setUp(self):
        self.store = SQLiteReviewedAssessmentStore()
        self.workflow = ReviewedAssessmentWorkflow(
            self.store,
            reviewer_roles={
                "reviewer-1": "independent_reviewer",
                "reviewer-2": "domain_expert",
            },
        )
        self.case = FactualityCase(
            "case-1",
            "Does the service require signed requests?",
            expected_claims=("The service requires signed requests.",),
            known_unsupported_claims=("The service accepts unsigned requests.",),
            source_references=("spec://security",),
            category="security",
        )
        self.response = "The service requires signed requests."
        self.dataset = FactualityDataset(
            (self.case,),
            name="security-fixture",
            source_revision="rev-1",
            source_sha256="a" * 64,
        )
        self.queue = self.workflow.export_queue(
            self.dataset, {"case-1": self.response}
        )
        self.assessment = {
            "asserted_claims": [self.response],
            "supported_claims": [self.response],
            "unsupported_claims": [],
            "unverifiable_claims": [],
            "corrections": [],
            "evidence_ids_by_claim": {self.response: ["evidence-1"]},
        }

    def tearDown(self):
        self.store.close()

    def submission(self, *, reviewer="reviewer-1", role="independent_reviewer",
                   case_id="case-1", digest=None, rationale="Checked against the source."):
        task = json.loads(self.queue)["tasks"][0]
        return json.dumps({
            "schema_version": 1,
            "reviews": [{
                "case_id": case_id,
                "response_sha256": digest or task["response_sha256"],
                "task_sha256": task["task_sha256"],
                "assessed_by": reviewer,
                "assessor_role": role,
                "rationale": rationale,
                "created_at": "2026-12-21T00:00:00+00:00",
                "assessment": self.assessment,
            }],
        })

    def test_queue_is_deterministic_and_does_not_leak_gold_labels(self):
        second = self.workflow.export_queue(self.dataset, {"case-1": self.response})
        self.assertEqual(self.queue, second)
        self.assertNotIn("expected_claims", self.queue)
        self.assertNotIn("known_unsupported_claims", self.queue)
        self.assertNotIn("The service accepts unsigned requests.", self.queue)
        task = json.loads(self.queue)["tasks"][0]
        self.assertEqual(task["response"], self.response)
        self.assertEqual(len(task["response_sha256"]), 64)

    def test_queue_can_select_only_non_abstained_cases(self):
        second = FactualityCase(
            "case-2", "Does the second service require signed requests?"
        )
        dataset = FactualityDataset(
            (self.case, second),
            name=self.dataset.name,
            source_uri=self.dataset.source_uri,
            source_license=self.dataset.source_license,
            source_revision=self.dataset.source_revision,
            source_sha256=self.dataset.source_sha256,
        )
        queue = self.workflow.export_queue(
            dataset, {"case-1": self.response}, case_ids=("case-1",)
        )
        tasks = json.loads(queue)["tasks"]
        self.assertEqual([task["case_id"] for task in tasks], ["case-1"])
        self.assertEqual(tasks[0]["response"], self.response)

    def test_subset_queue_rejects_invalid_or_mismatched_case_ids(self):
        second = FactualityCase("case-2", "Second prompt")
        dataset = FactualityDataset((self.case, second), name=self.dataset.name)
        with self.assertRaisesRegex(ValueError, "outside the supplied dataset"):
            self.workflow.export_queue(
                dataset, {"missing": "response"}, case_ids=("missing",)
            )
        with self.assertRaisesRegex(ValueError, "duplicates"):
            self.workflow.export_queue(
                dataset, {"case-1": self.response}, case_ids=("case-1", "case-1")
            )
        with self.assertRaisesRegex(ValueError, "exactly one entry"):
            self.workflow.export_queue(
                dataset, {"case-1": self.response, "case-2": "extra"},
                case_ids=("case-1",),
            )
        with self.assertRaisesRegex(ValueError, "at least one case"):
            self.workflow.export_queue(dataset, {}, case_ids=())
    def test_import_validates_role_and_persists_role_provenance(self):
        imported = self.workflow.import_reviews(
            self.queue, self.submission(), required_role="independent_reviewer"
        )
        self.assertEqual(imported, 1)
        self.assertEqual(
            self.workflow.import_reviews(self.queue, self.submission()),
            0,
        )
        record = self.store.records()[0]
        self.assertEqual(record.assessed_by, "reviewer-1")
        self.assertEqual(record.assessor_role, "independent_reviewer")
        self.assertTrue(self.workflow.coverage(self.queue).complete)

    def test_unregistered_or_mismatched_reviewer_role_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "identity/role"):
            self.workflow.import_reviews(
                self.queue, self.submission(role="domain_expert")
            )
        with self.assertRaisesRegex(ValueError, "identity/role"):
            self.workflow.import_reviews(
                self.queue, self.submission(reviewer="unknown", role="independent_reviewer")
            )
        self.assertEqual(self.store.records(), [])

    def test_review_must_match_an_exported_case_and_exact_response_hash(self):
        with self.assertRaisesRegex(ValueError, "does not match"):
            self.workflow.import_reviews(
                self.queue, self.submission(digest="0" * 64)
            )
        with self.assertRaisesRegex(ValueError, "does not match"):
            self.workflow.import_reviews(
                self.queue, self.submission(case_id="not-in-queue")
            )
        self.assertEqual(self.store.records(), [])

    def test_partial_submission_is_explicit_in_coverage(self):
        summary = self.workflow.coverage(self.queue)
        self.assertEqual(summary.total_cases, 1)
        self.assertEqual(summary.reviewed_cases, 0)
        self.assertEqual(summary.pending_cases, 1)
        self.assertFalse(summary.complete)
        self.workflow.import_reviews(self.queue, self.submission())
        summary = self.workflow.coverage(self.queue)
        self.assertEqual(summary.reviewed_cases, 1)
        self.assertEqual(summary.pending_cases, 0)
        self.assertTrue(summary.complete)

    def test_invalid_later_review_does_not_import_earlier_valid_review(self):
        first = json.loads(self.submission())["reviews"][0]
        second = dict(first, case_id="unknown-case")
        submission = json.dumps({"schema_version": 1, "reviews": [first, second]})
        with self.assertRaisesRegex(ValueError, "does not match"):
            self.workflow.import_reviews(self.queue, submission)
        self.assertEqual(self.store.records(), [])

    def test_review_schema_and_queue_hash_tampering_are_rejected(self):
        with self.assertRaisesRegex(ValueError, "hash mismatch"):
            self.workflow.coverage(self.queue.replace(self.response, "Tampered response"))
        with self.assertRaisesRegex(ValueError, "unsupported"):
            self.workflow.import_reviews(
                self.queue, json.dumps({"schema_version": 2, "reviews": []})
            )
        tampered_prompt = self.queue.replace(
            "Does the service require signed requests?", "Altered review prompt"
        )
        with self.assertRaisesRegex(ValueError, "task hash mismatch"):
            self.workflow.coverage(tampered_prompt)

    def test_conflicting_reviewer_submission_cannot_overwrite_review(self):
        self.workflow.import_reviews(self.queue, self.submission())
        conflicting = self.submission(
            reviewer="reviewer-2",
            role="domain_expert",
            rationale="A conflicting independent review.",
        )
        with self.assertRaisesRegex(ValueError, "conflicts with an existing immutable case/response assessment"):
            self.workflow.import_reviews(self.queue, conflicting)
        record = self.store.records()[0]
        self.assertEqual(record.assessed_by, "reviewer-1")
        self.assertEqual(record.assessor_role, "independent_reviewer")

    def test_unregistered_ledger_record_does_not_count_as_workflow_review(self):
        self.store.record(
            case=self.case,
            response_text=self.response,
            assessment=FactualityAssessment(
                asserted_claims=(self.response,),
                supported_claims=(self.response,),
                unsupported_claims=(),
                unverifiable_claims=(),
            ),
            assessed_by="unregistered-reviewer",
            assessor_role="administrator",
            rationale="Not authorized by the workflow registry.",
        )
        summary = self.workflow.coverage(self.queue)
        self.assertEqual(summary.reviewed_cases, 0)
        self.assertEqual(summary.pending_cases, 1)
        self.assertFalse(summary.complete)


if __name__ == "__main__":
    unittest.main()
