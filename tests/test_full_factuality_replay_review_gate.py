"""Integration test for capture, blind review, exact replay, and the quality gate."""
import json
import unittest

from selfmemo import (
    AbstentionPolicy,
    ConfidenceCalibrator,
    ConfidenceObservation,
    EvidenceSource,
    FactualityAssessment,
    FactualityCase,
    FactualityDataset,
    FactualityEvaluationPlan,
    FactualityEvaluator,
    FactualityGateCriteria,
    GenerationConfig,
    FactualityQualityGate,
    KnowledgeClaim,
    LearningContextAssembler,
    LearningEngine,
    ReplayGenerationProvider,
    ReproducibleFactualityRun,
    ReviewedAssessmentWorkflow,
    ReviewedFactualityAssessor,
    SQLiteConfidenceStore,
    SQLiteKnowledgeStore,
    SQLiteLearningStore,
    SQLiteReviewedAssessmentStore,
    TokenBudget,
)
from selfmemo.evaluation_orchestration import FactualityEvaluationBundle
from selfmemo.runtime import GenerationResponse


BASELINE = "The API does not require signed requests."
AUGMENTED = "The API requires signed requests."
EXPECTED = AUGMENTED
CODE_REVISION = "40fe31c83069de5431c44d19db9221b035072780"


class CaptureProvider:
    def __init__(self):
        self.responses = iter((BASELINE, AUGMENTED))
        self.calls = 0

    def generate(self, request):
        self.calls += 1
        return GenerationResponse(
            text=next(self.responses),
            provider="fixture",
            model="capture-review-replay",
            usage={"total_tokens": 8},
        )


class CaptureOnlyAssessor:
    """Capture outputs without pretending an automated label is ground truth."""

    def assess(self, case, response_text):
        return FactualityAssessment((), (), (), ())


def review_submission(queue, *, supported):
    tasks = json.loads(queue)["tasks"]
    reviews = []
    for task in tasks:
        response = task["response"]
        assessment = {
            "asserted_claims": [response],
            "supported_claims": [response] if supported else [],
            "unsupported_claims": [] if supported else [response],
            "unverifiable_claims": [],
            "corrections": [],
            "evidence_ids_by_claim": {response: ["independent-source-1"]} if supported else {},
        }
        reviews.append({
            "case_id": task["case_id"],
            "response_sha256": task["response_sha256"],
            "task_sha256": task["task_sha256"],
            "assessed_by": "reviewer-1",
            "assessor_role": "independent_reviewer",
            "rationale": "Fixture review represents an independently supplied human label.",
            "created_at": "2026-12-21T00:00:00+00:00",
            "assessment": assessment,
        })
    return json.dumps({"schema_version": 1, "reviews": reviews})


class FullFactualityReplayReviewGateTests(unittest.TestCase):
    def test_capture_review_replay_and_quality_gate_are_connected(self):
        dataset = FactualityDataset(
            cases=(FactualityCase(
                "signed-requests",
                "Does the API require signed requests?",
                expected_claims=(EXPECTED,),
                source_references=("https://example.org/api-security",),
                category="security",
            ),),
            name="capture-review-replay-fixture",
            source_uri="fixture://api-security",
            source_license="CC0-1.0",
            source_revision="fixture-v1",
            source_sha256="a" * 64,
        )
        criteria = FactualityGateCriteria(
            minimum_cases=1,
            minimum_paired_cases=1,
            minimum_expected_claim_recall=1.0,
            minimum_factual_precision=1.0,
            maximum_hallucination_rate=0.0,
            maximum_abstention_rate=0.0,
        )
        plan = FactualityEvaluationPlan.create(
            dataset,
            criteria,
            code_revision=CODE_REVISION,
            generation_config={
                "temperature": 0.0, "top_p": 1.0, "max_tokens": 64,
                "stop": [], "seed": 7,
            },
            created_at="2026-12-21T00:00:00+00:00",
        )

        with (
            SQLiteLearningStore() as learning_store,
            SQLiteKnowledgeStore() as knowledge_store,
            SQLiteConfidenceStore() as confidence_store,
            SQLiteReviewedAssessmentStore() as review_store,
        ):
            knowledge_store.add_evidence(EvidenceSource.from_content(
                source_uri="https://example.org/api-security",
                source_type="official-documentation",
                content=EXPECTED,
                evidence_id="api-security-evidence",
            ))
            knowledge_store.add_claim(KnowledgeClaim(
                id="signed-requests",
                statement=EXPECTED,
                proposition_key="api requires signed requests",
                polarity=True,
                evidence_ids=("api-security-evidence",),
            ))
            knowledge_store.assess_claim(
                "signed-requests",
                status="verified",
                assessed_by="independent-reviewer",
                rationale="The authoritative API specification confirms the requirement.",
            )
            for index in range(20):
                confidence_store.record(ConfidenceObservation(
                    id=f"calibration-{index}",
                    confidence=0.95,
                    correct=True,
                    assessed_by="independent-reviewer",
                    rationale="Independently compared with authoritative references.",
                ))
            policy = AbstentionPolicy(
                ConfidenceCalibrator(confidence_store),
                minimum_observations=20,
                minimum_lower_bound=0.80,
            )
            assembler = LearningContextAssembler(
                LearningEngine(learning_store),
                knowledge_store,
                abstention_policy=policy,
            )

            def context_builder(case):
                return assembler.assemble(
                    case.prompt,
                    TokenBudget(10000),
                    claim_confidences={"signed-requests": 0.95},
                )

            # Capture is deliberately label-free; the fixed fixture assessor is
            # not used as an evaluator or source of ground truth.
            capture_provider = CaptureProvider()
            capture_report = FactualityEvaluator().evaluate(
                dataset, capture_provider, context_builder, CaptureOnlyAssessor(),
                config=GenerationConfig(temperature=0.0, max_tokens=64, seed=7),
            )
            self.assertEqual(capture_provider.calls, 2)

            capture_artifact = ReplayGenerationProvider.from_report(
                dataset, capture_report
            ).to_json()
            replay = ReplayGenerationProvider.from_json(capture_artifact)

            workflow = ReviewedAssessmentWorkflow(
                review_store,
                reviewer_roles={"reviewer-1": "independent_reviewer"},
            )
            baseline_queue = workflow.export_queue(
                dataset, {"signed-requests": BASELINE}
            )
            augmented_queue = workflow.export_queue(
                dataset, {"signed-requests": AUGMENTED}
            )
            workflow.import_reviews(
                baseline_queue, review_submission(baseline_queue, supported=False)
            )
            workflow.import_reviews(
                augmented_queue, review_submission(augmented_queue, supported=True)
            )
            self.assertTrue(workflow.coverage(baseline_queue).complete)
            self.assertTrue(workflow.coverage(augmented_queue).complete)

            scored_report = FactualityEvaluator().evaluate(
                dataset,
                replay,
                context_builder,
                ReviewedFactualityAssessor(review_store),
                config=GenerationConfig(temperature=0.0, max_tokens=64, seed=7),
            )
            replay.assert_consumed()
            self.assertEqual(scored_report.cases[0].baseline_response, BASELINE)
            self.assertEqual(scored_report.cases[0].augmented_response, AUGMENTED)
            self.assertEqual(scored_report.baseline.hallucination_rate, 1.0)
            self.assertEqual(scored_report.augmented.factual_precision, 1.0)
            self.assertEqual(scored_report.augmented.expected_claim_recall, 1.0)

            run = ReproducibleFactualityRun.create(
                dataset,
                scored_report,
                code_revision=CODE_REVISION,
                assessor_id="independent-review-pool",
                assessment_source="immutable-reviewed-ledger",
                assessment_revision="fixture-batch-1",
                evaluation_plan_sha256=plan.plan_sha256,
            )
            bundle = FactualityEvaluationBundle.create(
                dataset,
                scored_report,
                run,
                plan,
                FactualityQualityGate(workflow),
                baseline_review_queue=baseline_queue,
                augmented_review_queue=augmented_queue,
            )
            self.assertTrue(bundle.verify())
            self.assertTrue(bundle.gate_artifact.passed)
            self.assertEqual(
                bundle.manifest["evaluation_run_sha256"], run.run_sha256
            )


if __name__ == "__main__":
    unittest.main()
