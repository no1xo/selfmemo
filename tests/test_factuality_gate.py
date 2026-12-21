import json
import unittest
from dataclasses import replace

from selfmemo.generation_learning import FactualityCaseResult

from selfmemo import (
    ConfidenceObservation,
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
    SQLiteConfidenceStore,
    SQLiteReviewedAssessmentStore,
)


GENERATION_CONFIG = {
    "temperature": 0.0,
    "top_p": 1.0,
    "max_tokens": 64,
    "stop": [],
    "seed": 7,
}
CODE_REVISION = "abcdef0123456789"


def assessment(claim, *, supported):
    if supported:
        return FactualityAssessment(
            asserted_claims=(claim,),
            supported_claims=(claim,),
            unsupported_claims=(),
            unverifiable_claims=(),
            evidence_ids_by_claim={claim: ("evidence-1",)},
        )
    return FactualityAssessment(
        asserted_claims=(claim,),
        supported_claims=(),
        unsupported_claims=(claim,),
        unverifiable_claims=(),
    )


class FactualityQualityGateTests(unittest.TestCase):
    def setUp(self):
        self.store = SQLiteReviewedAssessmentStore()
        self.workflow = ReviewedAssessmentWorkflow(
            self.store,
            reviewer_roles={"reviewer-1": "independent_reviewer"},
        )
        self.dataset = FactualityDataset(
            cases=(
                FactualityCase(
                    "case-a", "Is claim A true?",
                    expected_claims=("Claim A is true.",),
                    source_references=("source://a",),
                    category="test",
                ),
                FactualityCase(
                    "case-b", "Is claim B true?",
                    expected_claims=("Claim B is true.",),
                    source_references=("source://b",),
                    category="test",
                ),
            ),
            name="quality-gate-fixture",
            source_uri="fixture://quality-gate",
            source_license="CC0-1.0",
            source_revision="fixture-rev-1",
            source_sha256="a" * 64,
        )
        self.baseline_responses = {
            "case-a": "Claim A is false.",
            "case-b": "Claim B is true.",
        }
        self.augmented_responses = {
            "case-a": "Claim A is true.",
            "case-b": "Claim B is true.",
        }
        self.baseline_assessments = {
            "case-a": assessment("Claim A is false.", supported=False),
            "case-b": assessment("Claim B is true.", supported=True),
        }
        self.augmented_assessments = {
            "case-a": assessment("Claim A is true.", supported=True),
            "case-b": assessment("Claim B is true.", supported=True),
        }
        self.report = self.make_report()
        self.baseline_queue = self.workflow.export_queue(
            self.dataset, self.baseline_responses
        )
        self.augmented_queue = self.workflow.export_queue(
            self.dataset, self.augmented_responses
        )
        self.import_queue_reviews(
            self.baseline_queue, self.baseline_assessments
        )
        self.import_queue_reviews(
            self.augmented_queue, self.augmented_assessments
        )

    def tearDown(self):
        self.store.close()

    def make_report(self, *, baseline=None, augmented=None, abstentions=0):
        baseline = baseline or self.baseline_assessments
        augmented = augmented or self.augmented_assessments
        baseline_items = [baseline[case.id] for case in self.dataset.cases]
        augmented_items = [augmented[case.id] for case in self.dataset.cases]
        cases = tuple(
            FactualityCaseResult(
                case_id=case.id,
                baseline_response=self.baseline_responses[case.id],
                augmented_response=self.augmented_responses[case.id],
                baseline_assessment=baseline[case.id],
                augmented_assessment=augmented[case.id],
                abstained=False,
                abstention_reasons=(),
                baseline_provider="local",
                baseline_model="fixture-model",
                baseline_usage={"total_tokens": 10},
                augmented_provider="local",
                augmented_model="fixture-model",
                augmented_usage={"total_tokens": 12},
            )
            for case in self.dataset.cases
        )
        return FactualityEvaluationReport(
            dataset_name=self.dataset.name,
            baseline=FactualityEvaluator._metrics(self.dataset, baseline_items, 0),
            augmented=FactualityEvaluator._metrics(self.dataset, augmented_items, abstentions),
            cases=cases,
            dataset_source_uri=self.dataset.source_uri,
            dataset_source_license=self.dataset.source_license,
            dataset_source_revision=self.dataset.source_revision,
            dataset_source_sha256=self.dataset.source_sha256,
            generation_config=GENERATION_CONFIG,
        )

    def import_queue_reviews(self, queue_content, assessments, *, reviewer="reviewer-1",
                             role="independent_reviewer"):
        tasks = json.loads(queue_content)["tasks"]
        reviews = []
        for task in tasks:
            item = assessments[task["case_id"]]
            reviews.append({
                "case_id": task["case_id"],
                "response_sha256": task["response_sha256"],
                "task_sha256": task["task_sha256"],
                "assessed_by": reviewer,
                "assessor_role": role,
                "rationale": "Compared each claim with the cited source.",
                "created_at": "2026-12-21T00:00:00+00:00",
                "assessment": {
                    "asserted_claims": list(item.asserted_claims),
                    "supported_claims": list(item.supported_claims),
                    "unsupported_claims": list(item.unsupported_claims),
                    "unverifiable_claims": list(item.unverifiable_claims),
                    "corrections": [],
                    "evidence_ids_by_claim": (
                        {
                            key: list(value)
                            for key, value in item.evidence_ids_by_claim.items()
                        }
                        if item.evidence_ids_by_claim is not None else None
                    ),
                },
            })
        submission = json.dumps({"schema_version": 1, "reviews": reviews})
        return self.workflow.import_reviews(queue_content, submission)

    def criteria(self, **overrides):
        values = {
            "minimum_cases": 2,
            "minimum_paired_cases": 2,
            "minimum_expected_claim_recall": 1.0,
            "minimum_factual_precision": 1.0,
            "maximum_hallucination_rate": 0.0,
            "maximum_unverifiable_rate": 0.0,
            "maximum_abstention_rate": 0.0,
            "minimum_paired_win_rate": 0.5,
            "maximum_mcnemar_p_value": 1.0,
        }
        values.update(overrides)
        return FactualityGateCriteria(**values)

    def plan_and_run(self, criteria, runtime_manifest_sha256=None):
        plan = FactualityEvaluationPlan.create(
            self.dataset,
            criteria,
            code_revision=CODE_REVISION,
            generation_config=GENERATION_CONFIG,
            created_at="2026-12-20T23:00:00+00:00",
            runtime_manifest_sha256=runtime_manifest_sha256,
        )
        run = ReproducibleFactualityRun.create(
            self.dataset,
            self.report,
            code_revision=CODE_REVISION,
            assessor_id="reviewer-pool",
            assessment_source="immutable-reviewed-assessment-ledger",
            assessment_revision="fixture-review-batch-1",
            evaluation_plan_sha256=plan.plan_sha256,
            runtime_manifest_sha256=runtime_manifest_sha256,
        )
        return plan, run

    def gate(self, criteria, *, confidence_store=None, confidence_scope=None,
             baseline_queue=None, augmented_queue=None, report=None, run=None, plan=None):
        plan, run = (plan, run) if plan is not None and run is not None else self.plan_and_run(criteria)
        return FactualityQualityGate(self.workflow).evaluate(
            self.dataset,
            report or self.report,
            run,
            plan,
            baseline_review_queue=baseline_queue or self.baseline_queue,
            augmented_review_queue=(
                self.augmented_queue if augmented_queue is None else augmented_queue
            ),
            confidence_store=confidence_store,
            confidence_scope=confidence_scope,
        )

    def test_predeclared_review_backed_gate_emits_verifiable_paired_artifact(self):
        artifact = self.gate(self.criteria())
        self.assertTrue(artifact.passed)
        self.assertTrue(artifact.verify())
        self.assertEqual(artifact.paired["augmented_wins"], 1)
        self.assertEqual(artifact.paired["augmented_losses"], 0)
        self.assertEqual(artifact.paired["ties"], 1)
        self.assertEqual(artifact.paired["win_rate_excluding_ties"], 1.0)
        self.assertEqual(artifact.paired["exact_mcnemar_p_value"], 1.0)
        self.assertEqual(artifact.review_provenance["coverage"], 1.0)
        self.assertEqual(artifact.review_provenance["reviewed_response_count"], 3)
        self.assertEqual(artifact.to_dict()["schema"], "selfmemo.factuality-quality-gate")

    def test_gate_artifact_detects_tampering(self):
        artifact = self.gate(self.criteria())
        artifact.metrics["augmented"]["hallucination_rate"] = 0.75
        self.assertFalse(artifact.verify())

    def test_predeclared_criteria_failure_is_reported_without_claiming_success(self):
        criteria = self.criteria(maximum_mcnemar_p_value=0.05)
        artifact = self.gate(criteria)
        self.assertFalse(artifact.passed)
        failed = [item.name for item in artifact.checks if not item.passed]
        self.assertEqual(failed, ["maximum_mcnemar_p_value"])

    def test_missing_or_unauthorized_reviews_fail_closed(self):
        empty_store = SQLiteReviewedAssessmentStore()
        empty_workflow = ReviewedAssessmentWorkflow(
            empty_store, reviewer_roles={"reviewer-1": "independent_reviewer"}
        )
        with self.assertRaisesRegex(ValueError, "missing or unauthorized"):
            FactualityQualityGate(empty_workflow).evaluate(
                self.dataset, self.report,
                self.plan_and_run(self.criteria())[1],
                self.plan_and_run(self.criteria())[0],
                baseline_review_queue=self.baseline_queue,
                augmented_review_queue=self.augmented_queue,
            )
        empty_store.close()

    def test_review_from_unregistered_reviewer_fails_closed(self):
        restricted = ReviewedAssessmentWorkflow(
            self.store,
            reviewer_roles={"different-reviewer": "independent_reviewer"},
        )
        with self.assertRaisesRegex(ValueError, "missing or unauthorized"):
            FactualityQualityGate(restricted).evaluate(
                self.dataset,
                self.report,
                self.plan_and_run(self.criteria())[1],
                self.plan_and_run(self.criteria())[0],
                baseline_review_queue=self.baseline_queue,
                augmented_review_queue=self.augmented_queue,
            )

    def test_abstained_cases_need_no_augmented_review_and_hit_coverage_gate(self):
        original = self.report.cases[0]
        abstained_case = replace(
            original,
            augmented_response=None,
            augmented_assessment=FactualityAssessment((), (), (), ()),
            abstained=True,
            abstention_reasons=("no_admissible_verified_claims",),
            augmented_provider=None,
            augmented_model=None,
            augmented_usage=None,
        )
        cases = (abstained_case, self.report.cases[1])
        augmented_assessments = [
            item.augmented_assessment for item in cases
        ]
        report = replace(
            self.report,
            augmented=FactualityEvaluator._metrics(self.dataset, augmented_assessments, 1),
            cases=cases,
        )
        augmented_queue = self.workflow.export_queue(
            self.dataset,
            {"case-b": self.augmented_responses["case-b"]},
            case_ids=("case-b",),
        )
        criteria = FactualityGateCriteria(
            minimum_cases=2,
            minimum_paired_cases=2,
            maximum_abstention_rate=0.25,
        )
        plan = FactualityEvaluationPlan.create(
            self.dataset, criteria, code_revision=CODE_REVISION,
            generation_config=GENERATION_CONFIG,
            created_at="2026-12-20T23:00:00+00:00",
        )
        run = ReproducibleFactualityRun.create(
            self.dataset, report, code_revision=CODE_REVISION,
            assessor_id="reviewer-pool",
            assessment_source="immutable-reviewed-assessment-ledger",
            assessment_revision="fixture-review-batch-1",
            evaluation_plan_sha256=plan.plan_sha256,
        )
        artifact = FactualityQualityGate(self.workflow).evaluate(
            self.dataset, report, run, plan,
            baseline_review_queue=self.baseline_queue,
            augmented_review_queue=augmented_queue,
        )
        self.assertFalse(artifact.passed)
        self.assertEqual(artifact.metrics["augmented"]["abstention_rate"], 0.5)
        self.assertEqual(artifact.review_provenance["reviewed_response_count"], 2)
        self.assertIn(
            "maximum_abstention_rate",
            [item.name for item in artifact.checks if not item.passed],
        )

    def test_exact_response_mismatch_is_rejected(self):
        altered = self.baseline_queue.replace(
            "Claim A is false.", "A different response."
        )
        with self.assertRaisesRegex(ValueError, "hash mismatch"):
            self.gate(self.criteria(), baseline_queue=altered)

    def test_run_must_bind_the_predeclared_plan(self):
        criteria = self.criteria()
        plan = FactualityEvaluationPlan.create(
            self.dataset, criteria, code_revision=CODE_REVISION,
            generation_config=GENERATION_CONFIG,
            created_at="2026-12-20T23:00:00+00:00",
        )
        run = ReproducibleFactualityRun.create(
            self.dataset, self.report, code_revision=CODE_REVISION,
            assessor_id="reviewer-pool",
            assessment_source="immutable-reviewed-assessment-ledger",
            assessment_revision="fixture-review-batch-1",
        )
        with self.assertRaisesRegex(ValueError, "does not bind the predeclared"):
            self.gate(criteria, plan=plan, run=run)

    def test_calibration_metrics_require_allowlisted_independent_observations(self):
        confidence = SQLiteConfidenceStore()
        try:
            for index in range(20):
                confidence.record(ConfidenceObservation(
                    id=f"confidence-{index}",
                    confidence=0.95,
                    correct=True,
                    assessed_by="reviewer-1",
                    rationale="Independently checked against source.",
                    scope="fixture-local-model",
                ))
            criteria = self.criteria(
                maximum_brier_score=0.01,
                maximum_ece=0.1,
                minimum_calibration_observations=20,
            )
            artifact = self.gate(
                criteria, confidence_store=confidence,
                confidence_scope="fixture-local-model",
            )
            self.assertTrue(artifact.passed)
            self.assertEqual(artifact.calibration["observation_count"], 20)
            self.assertLessEqual(artifact.calibration["brier_score"], 0.01)
        finally:
            confidence.close()

    def test_missing_calibration_data_fails_calibration_criteria(self):
        criteria = self.criteria(
            maximum_brier_score=0.1,
            minimum_calibration_observations=20,
        )
        artifact = self.gate(criteria)
        self.assertFalse(artifact.passed)
        self.assertIn(
            "minimum_calibration_observations",
            [item.name for item in artifact.checks if not item.passed],
        )

    def test_empty_confidence_store_keeps_calibration_undefined_and_fails_gate(self):
        confidence = SQLiteConfidenceStore()
        try:
            criteria = self.criteria(
                maximum_brier_score=0.1,
                maximum_ece=0.1,
                minimum_calibration_observations=20,
            )
            artifact = self.gate(
                criteria,
                confidence_store=confidence,
                confidence_scope="empty-scope",
            )
            self.assertFalse(artifact.passed)
            self.assertEqual(artifact.calibration["observation_count"], 0)
            self.assertIsNone(artifact.calibration["brier_score"])
            self.assertIsNone(artifact.calibration["expected_calibration_error"])
            failed = {item.name for item in artifact.checks if not item.passed}
            self.assertTrue({
                "minimum_calibration_observations",
                "maximum_brier_score",
                "maximum_ece",
            }.issubset(failed))
            self.assertTrue(artifact.verify())
        finally:
            confidence.close()

    def test_runtime_manifest_is_bound_through_plan_run_and_gate_artifact(self):
        digest = "d" * 64
        criteria = self.criteria()
        plan, run = self.plan_and_run(criteria, runtime_manifest_sha256=digest)
        artifact = self.gate(criteria, plan=plan, run=run)
        self.assertTrue(artifact.verify())
        self.assertEqual(artifact.runtime_manifest_sha256, digest)
        self.assertEqual(artifact.to_dict()["runtime_manifest_sha256"], digest)

        mismatched = ReproducibleFactualityRun.create(
            self.dataset, self.report, code_revision=CODE_REVISION,
            assessor_id="reviewer-pool",
            assessment_source="immutable-reviewed-assessment-ledger",
            assessment_revision="fixture-review-batch-1",
            evaluation_plan_sha256=plan.plan_sha256,
            runtime_manifest_sha256="e" * 64,
        )
        with self.assertRaisesRegex(ValueError, "runtime manifest"):
            self.gate(criteria, plan=plan, run=mismatched)

    def test_plan_rejects_invalid_runtime_manifest_digest(self):
        with self.assertRaisesRegex(ValueError, "runtime_manifest_sha256"):
            FactualityEvaluationPlan.create(
                self.dataset, self.criteria(), code_revision=CODE_REVISION,
                generation_config=GENERATION_CONFIG,
                runtime_manifest_sha256="invalid",
            )

    def test_plan_is_bound_to_dataset_code_settings_and_criteria(self):
        plan = FactualityEvaluationPlan.create(
            self.dataset, self.criteria(), code_revision=CODE_REVISION,
            generation_config=GENERATION_CONFIG,
            created_at="2026-12-20T23:00:00+00:00",
        )
        self.assertTrue(plan.verify())
        changed = FactualityEvaluationPlan.create(
            self.dataset,
            self.criteria(maximum_hallucination_rate=0.1),
            code_revision=CODE_REVISION,
            generation_config=GENERATION_CONFIG,
            created_at="2026-12-20T23:00:00+00:00",
        )
        self.assertNotEqual(plan.plan_sha256, changed.plan_sha256)


if __name__ == "__main__":
    unittest.main()
