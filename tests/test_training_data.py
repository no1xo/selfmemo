import unittest
from dataclasses import replace

from selfmemo import (
    ClaimCorrection,
    FactualityAssessment,
    FactualityCase,
    FactualityDataset,
    FactualityEvaluationReport,
    FactualityEvaluator,
    ReviewedTrainingDatasetBuilder,
    SQLiteReviewedAssessmentStore,
)
from selfmemo.generation_learning import FactualityCaseResult


class ReviewedTrainingDatasetBuilderTests(unittest.TestCase):
    def setUp(self):
        self.store = SQLiteReviewedAssessmentStore()
        self.case = FactualityCase(
            "case-1",
            "Does the service require signed requests?",
            expected_claims=("The service requires signed requests.",),
            source_references=("https://example.org/spec",),
            category="security",
        )
        self.response = (
            "The service requires TLS. "
            "The service does not require signed requests."
        )
        self.assessment = FactualityAssessment(
            asserted_claims=(
                "The service requires TLS.",
                "The service does not require signed requests.",
            ),
            supported_claims=("The service requires TLS.",),
            unsupported_claims=("The service does not require signed requests.",),
            unverifiable_claims=(),
            corrections=(ClaimCorrection(
                claim="The service does not require signed requests.",
                correction="The service requires signed requests.",
                assessed_by="reviewer-1",
                rationale="The official specification states that signed requests are mandatory.",
                evidence_ids=("spec-section-4",),
            ),),
            evidence_ids_by_claim={"The service requires TLS.": ("spec-section-2",)},
        )
        self.store.record(
            case=self.case,
            response_text=self.response,
            assessment=self.assessment,
            assessed_by="reviewer-1",
            assessor_role="independent_reviewer",
            rationale="Compared every factual claim with the cited specification.",
            created_at="2026-12-21T00:00:00+00:00",
        )
        self.report = self.make_report(self.response, self.assessment)

    def tearDown(self):
        self.store.close()

    def make_report(self, response, assessment):
        empty = FactualityAssessment((), (), (), ())
        case_result = FactualityCaseResult(
            case_id=self.case.id,
            baseline_response=response,
            augmented_response=None,
            baseline_assessment=assessment,
            augmented_assessment=empty,
            abstained=True,
            abstention_reasons=("no_augmented_context",),
            baseline_provider="fixture",
            baseline_model="fixture-model",
            baseline_usage={"total_tokens": 10},
        )
        return FactualityEvaluationReport(
            dataset_name="training-fixture",
            baseline=FactualityEvaluator._metrics(
                FactualityDataset((self.case,), name="training-fixture"),
                (assessment,), 0,
            ),
            augmented=FactualityEvaluator._metrics(
                FactualityDataset((self.case,), name="training-fixture"),
                (empty,), 1,
            ),
            cases=(case_result,),
            generation_config={"temperature": 0.0},
        )

    def build(self, *, report=None, roles=None):
        return ReviewedTrainingDatasetBuilder().build(
            FactualityDataset((self.case,), name="training-fixture"),
            report or self.report,
            self.store,
            reviewer_roles=roles or {"reviewer-1": "independent_reviewer"},
            modes=("baseline",),
        )

    def test_exports_only_evidence_bound_reviewed_sft_and_preference_pair(self):
        artifact = self.build()
        self.assertEqual(len(artifact.examples), 1)
        self.assertEqual(len(artifact.preference_pairs), 1)
        expected = (
            "The service requires TLS. "
            "The service requires signed requests."
        )
        self.assertEqual(artifact.examples[0].target, expected)
        self.assertEqual(artifact.preference_pairs[0].chosen, expected)
        self.assertEqual(artifact.preference_pairs[0].rejected, self.response)
        self.assertEqual(
            set(artifact.examples[0].evidence_ids),
            {"spec-section-2", "spec-section-4"},
        )
        self.assertTrue(artifact.dataset_sha256)
        self.assertTrue(artifact.verify())
        self.assertEqual(artifact.to_dict()["dataset"]["name"], "training-fixture")
        self.assertEqual(len(artifact.dataset_fingerprint_sha256), 64)
        self.assertIn('"kind":"sft"', artifact.to_jsonl())
        self.assertIn('"kind":"preference"', artifact.to_jsonl())

    def test_missing_correction_evidence_fails_closed(self):
        assessment = replace(
            self.assessment,
            corrections=(replace(self.assessment.corrections[0], evidence_ids=()),),
        )
        self.store.close()
        self.store = SQLiteReviewedAssessmentStore()
        self.store.record(
            case=self.case, response_text=self.response, assessment=assessment,
            assessed_by="reviewer-1", assessor_role="independent_reviewer",
            rationale="Review fixture without correction evidence.",
        )
        report = self.make_report(self.response, assessment)
        artifact = self.build(report=report)
        self.assertEqual(artifact.examples, ())
        self.assertEqual(artifact.preference_pairs, ())
        self.assertEqual(artifact.skipped_incomplete_corrections, 1)

    def test_unallowlisted_reviewer_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "not allowlisted"):
            self.build(roles={"different-reviewer": "independent_reviewer"})

    def test_correction_author_must_match_reviewed_record(self):
        assessment = replace(
            self.assessment,
            corrections=(replace(
                self.assessment.corrections[0], assessed_by="unregistered-reviewer"
            ),),
        )
        self.store.close()
        self.store = SQLiteReviewedAssessmentStore()
        self.store.record(
            case=self.case, response_text=self.response, assessment=assessment,
            assessed_by="reviewer-1", assessor_role="independent_reviewer",
            rationale="Record reviewer differs from correction author.",
        )
        report = self.make_report(self.response, assessment)
        with self.assertRaisesRegex(ValueError, "correction reviewer"):
            self.build(report=report)

    def test_report_assessment_must_match_immutable_ledger(self):
        altered = FactualityAssessment(
            asserted_claims=self.assessment.asserted_claims,
            supported_claims=("The service requires TLS.",),
            unsupported_claims=(),
            unverifiable_claims=("The service does not require signed requests.",),
            evidence_ids_by_claim={"The service requires TLS.": ("spec-section-2",)},
        )
        with self.assertRaisesRegex(ValueError, "differs from immutable review"):
            self.build(report=self.make_report(self.response, altered))

    def test_fully_supported_answer_exports_without_preference_pair(self):
        response = "The service requires signed requests."
        assessment = FactualityAssessment(
            asserted_claims=(response,),
            supported_claims=(response,),
            unsupported_claims=(),
            unverifiable_claims=(),
            evidence_ids_by_claim={response: ("spec-section-4",)},
        )
        self.store.close()
        self.store = SQLiteReviewedAssessmentStore()
        self.store.record(
            case=self.case, response_text=response, assessment=assessment,
            assessed_by="reviewer-1", assessor_role="independent_reviewer",
            rationale="Exact support in the official specification.",
        )
        artifact = self.build(report=self.make_report(response, assessment))
        self.assertEqual(len(artifact.examples), 1)
        self.assertEqual(artifact.examples[0].target, response)
        self.assertEqual(artifact.preference_pairs, ())

    def test_dataset_digest_is_checked_on_construction(self):
        artifact = self.build()
        with self.assertRaisesRegex(ValueError, "digest"):
            replace(artifact, dataset_sha256="0" * 64)


if __name__ == "__main__":
    unittest.main()
