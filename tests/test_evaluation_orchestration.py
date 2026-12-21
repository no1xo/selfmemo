import json
import unittest

from selfmemo import (
    FactualityAssessment,
    FactualityCase,
    FactualityDataset,
    FactualityEvaluationPlan,
    FactualityEvaluationReport,
    FactualityEvaluator,
    FactualityGateCriteria,
    FactualityQualityGate,
    ReproducibleFactualityRun,
    ReviewedAssessmentWorkflow,
    SQLiteReviewedAssessmentStore,
)
from selfmemo.evaluation_orchestration import FactualityEvaluationBundle
from selfmemo.generation_learning import FactualityCaseResult


class FactualityEvaluationBundleTests(unittest.TestCase):
    def setUp(self):
        self.store = SQLiteReviewedAssessmentStore()
        self.workflow = ReviewedAssessmentWorkflow(
            self.store, reviewer_roles={"reviewer-1": "independent_reviewer"}
        )
        self.dataset = FactualityDataset(
            cases=(FactualityCase(
                "case-1", "Is the statement true?",
                expected_claims=("The statement is true.",),
                source_references=("source://one",),
                category="fixture",
            ),),
            name="orchestration-fixture",
            source_uri="fixture://orchestration",
            source_license="CC0-1.0",
            source_revision="fixture-v1",
            source_sha256="a" * 64,
        )
        self.response = "The statement is true."
        self.assessment = FactualityAssessment(
            asserted_claims=(self.response,),
            supported_claims=(self.response,),
            unsupported_claims=(),
            unverifiable_claims=(),
            evidence_ids_by_claim={self.response: ("evidence-1",)},
        )
        metrics = FactualityEvaluator._metrics(self.dataset, [self.assessment], 0)
        self.report = FactualityEvaluationReport(
            dataset_name=self.dataset.name,
            baseline=metrics,
            augmented=metrics,
            cases=(FactualityCaseResult(
                case_id="case-1",
                baseline_response=self.response,
                augmented_response=self.response,
                baseline_assessment=self.assessment,
                augmented_assessment=self.assessment,
                abstained=False,
                abstention_reasons=(),
                baseline_provider="local",
                baseline_model="fixture",
                baseline_usage={"total_tokens": 4},
                augmented_provider="local",
                augmented_model="fixture",
                augmented_usage={"total_tokens": 4},
            ),),
            dataset_source_uri=self.dataset.source_uri,
            dataset_source_license=self.dataset.source_license,
            dataset_source_revision=self.dataset.source_revision,
            dataset_source_sha256=self.dataset.source_sha256,
            generation_config={"temperature": 0.0, "seed": 1},
        )
        self.baseline_queue = self.workflow.export_queue(
            self.dataset, {"case-1": self.response}
        )
        self.augmented_queue = self.workflow.export_queue(
            self.dataset, {"case-1": self.response}
        )
        task = json.loads(self.baseline_queue)["tasks"][0]
        review = {
            "case_id": task["case_id"],
            "response_sha256": task["response_sha256"],
            "task_sha256": task["task_sha256"],
            "assessed_by": "reviewer-1",
            "assessor_role": "independent_reviewer",
            "rationale": "Checked against the supplied source.",
            "created_at": "2026-12-21T00:00:00+00:00",
            "assessment": {
                "asserted_claims": [self.response],
                "supported_claims": [self.response],
                "unsupported_claims": [],
                "unverifiable_claims": [],
                "corrections": [],
                "evidence_ids_by_claim": {self.response: ["evidence-1"]},
            },
        }
        self.workflow.import_reviews(
            self.baseline_queue, json.dumps({"schema_version": 1, "reviews": [review]})
        )
        self.criteria = FactualityGateCriteria(
            minimum_cases=1,
            minimum_paired_cases=1,
            minimum_expected_claim_recall=1.0,
            minimum_factual_precision=1.0,
            maximum_hallucination_rate=0.0,
            maximum_abstention_rate=0.0,
        )
        self.plan = FactualityEvaluationPlan.create(
            self.dataset,
            self.criteria,
            code_revision="abcdef0123456789",
            generation_config={"temperature": 0.0, "seed": 1},
            created_at="2026-12-21T00:00:00+00:00",
        )
        self.run = ReproducibleFactualityRun.create(
            self.dataset,
            self.report,
            code_revision="abcdef0123456789",
            assessor_id="reviewer-pool",
            assessment_source="immutable-reviewed-ledger",
            assessment_revision="fixture-batch-1",
            evaluation_plan_sha256=self.plan.plan_sha256,
        )

    def tearDown(self):
        self.store.close()

    def test_bundle_binds_plan_run_reviews_and_quality_gate(self):
        bundle = FactualityEvaluationBundle.create(
            self.dataset,
            self.report,
            self.run,
            self.plan,
            FactualityQualityGate(self.workflow),
            baseline_review_queue=self.baseline_queue,
            augmented_review_queue=self.augmented_queue,
        )
        self.assertTrue(bundle.verify())
        self.assertTrue(bundle.gate_artifact.passed)
        self.assertEqual(
            bundle.manifest["evaluation_run_sha256"], self.run.run_sha256
        )
        self.assertEqual(
            bundle.manifest["evaluation_plan_sha256"], self.plan.plan_sha256
        )
        self.assertEqual(bundle.to_dict()["schema"], "selfmemo.factuality-evaluation-bundle")

    def test_bundle_detects_manifest_and_gate_artifact_tampering(self):
        bundle = FactualityEvaluationBundle.create(
            self.dataset,
            self.report,
            self.run,
            self.plan,
            FactualityQualityGate(self.workflow),
            baseline_review_queue=self.baseline_queue,
            augmented_review_queue=self.augmented_queue,
        )
        bundle.manifest["evaluation_plan_sha256"] = "0" * 64
        self.assertFalse(bundle.verify())

    def test_run_and_plan_mismatch_fails_before_gate_execution(self):
        wrong_plan = FactualityEvaluationPlan.create(
            self.dataset,
            FactualityGateCriteria(
                minimum_cases=1,
                minimum_paired_cases=1,
                maximum_hallucination_rate=0.0,
            ),
            code_revision="abcdef0123456789",
            generation_config={"temperature": 0.5},
            created_at="2026-12-21T00:00:00+00:00",
        )
        with self.assertRaisesRegex(ValueError, "does not bind the supplied plan"):
            FactualityEvaluationBundle.create(
                self.dataset,
                self.report,
                self.run,
                wrong_plan,
                FactualityQualityGate(self.workflow),
                baseline_review_queue=self.baseline_queue,
                augmented_review_queue=self.augmented_queue,
            )


if __name__ == "__main__":
    unittest.main()
