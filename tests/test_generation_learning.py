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
    FactualityEvaluator,
    LearningAugmentedGenerator,
    LearningContextAssembler,
    LearningEngine,
    KnowledgeClaim,
    LiteralPhraseAssessor,
    SQLiteConfidenceStore,
    SQLiteKnowledgeStore,
    SQLiteLearningStore,
    TokenBudget,
)
from selfmemo.runtime import GenerationResponse


SUPPORTED = "The service requires signed requests."
UNSUPPORTED = "The service does not require signed requests."


class ContextAwareProvider:
    def __init__(self):
        self.requests = []

    def generate(self, request):
        self.requests.append(request)
        if not request.context:
            text = UNSUPPORTED
        else:
            envelope = json.loads(request.context[0])
            record = next(
                item for item in envelope["records"]
                if item["source"] == "verified_knowledge"
            )
            text = record["content"]
        return GenerationResponse(
            text=text, provider="fixture", model="context-aware-fixture"
        )


class LearningGenerationEvaluationTests(unittest.TestCase):
    def setUp(self):
        self.learning_store = SQLiteLearningStore()
        self.learning = LearningEngine(self.learning_store)
        self.knowledge = SQLiteKnowledgeStore()
        self.confidence_store = SQLiteConfidenceStore()
        self.calibrator = ConfidenceCalibrator(self.confidence_store)
        self.policy = AbstentionPolicy(
            self.calibrator, minimum_observations=20, minimum_lower_bound=0.80
        )
        self.knowledge.add_evidence(EvidenceSource.from_content(
            source_uri="https://example.org/security",
            source_type="official-documentation",
            content=SUPPORTED,
            evidence_id="security-evidence",
        ))
        self.knowledge.add_claim(KnowledgeClaim(
            id="signed-request", statement=SUPPORTED,
            proposition_key="service requires signed requests",
            polarity=True, evidence_ids=("security-evidence",),
        ))
        self.knowledge.assess_claim(
            "signed-request", status="verified",
            assessed_by="independent-reviewer",
            rationale="The authoritative specification states this requirement.",
        )
        for index in range(20):
            self.confidence_store.record(ConfidenceObservation(
                id=f"calibration-{index}", confidence=0.95, correct=True,
                assessed_by="independent-reviewer",
                rationale="Compared with authoritative reference.",
            ))
        self.assembler = LearningContextAssembler(
            self.learning, self.knowledge, abstention_policy=self.policy
        )

    def tearDown(self):
        self.learning_store.close()
        self.knowledge.close()
        self.confidence_store.close()

    def build_packet(self, case):
        return self.assembler.assemble(
            case.prompt, TokenBudget(10000),
            claim_confidences={"signed-request": 0.95},
        )

    def test_generation_receives_policy_envelope_and_provenance(self):
        provider = ContextAwareProvider()
        packet = self.build_packet(FactualityCase("case", "service signed requests"))
        result = LearningAugmentedGenerator().generate(
            provider, "service signed requests", packet,
            system_prompt="Answer precisely.",
            metadata={"request_id": "fixture-1"},
        )
        self.assertFalse(result.abstained)
        self.assertEqual(result.response.text, SUPPORTED)
        request = provider.requests[0]
        self.assertIn("Answer precisely.", request.system_prompt)
        self.assertIn("unverified corrections", request.system_prompt)
        self.assertEqual(request.metadata["request_id"], "fixture-1")
        envelope = json.loads(request.context[0])
        self.assertFalse(envelope["learning_policy"]["abstention_required"])
        self.assertEqual(
            envelope["records"][0]["provenance"]["evidence_ids"],
            ["security-evidence"],
        )

    def test_abstention_prevents_provider_invocation(self):
        provider = ContextAwareProvider()
        empty_assembler = LearningContextAssembler(self.learning, self.knowledge)
        packet = empty_assembler.assemble(
            "unrelated question with no matching claim", TokenBudget(10000)
        )
        result = LearningAugmentedGenerator().generate(
            provider, "unrelated question", packet
        )
        self.assertTrue(result.abstained)
        self.assertIsNone(result.response)
        self.assertEqual(provider.requests, [])

    def test_evaluator_measures_baseline_vs_learning_augmented_factuality(self):
        provider = ContextAwareProvider()
        dataset = FactualityDataset((
            FactualityCase(
                "signed-request-case",
                "Does the service require signed requests?",
                acceptable_answers=(SUPPORTED, "The service must sign requests."),
                known_unsupported_claims=(UNSUPPORTED,),
            ),
        ), name="signed-request-fixture", source_uri="https://example.org/dataset.csv",
            source_license="Apache-2.0", source_revision="a1b2c3d4", source_sha256="a" * 64)
        report = FactualityEvaluator().evaluate(
            dataset, provider, self.build_packet, LiteralPhraseAssessor()
        )
        self.assertEqual(report.baseline.hallucination_rate, 1.0)
        self.assertEqual(report.augmented.hallucination_rate, 0.0)
        self.assertEqual(report.baseline.expected_claim_recall, 0.0)
        self.assertEqual(report.augmented.expected_claim_recall, 1.0)
        self.assertEqual(report.augmented.factual_precision, 1.0)
        self.assertEqual(report.augmented.abstention_rate, 0.0)
        self.assertEqual(len(provider.requests), 2)
        encoded = json.loads(report.to_json())
        self.assertEqual(encoded["dataset_name"], "signed-request-fixture")
        self.assertEqual(encoded["dataset_provenance"]["source_uri"], "https://example.org/dataset.csv")
        self.assertEqual(encoded["dataset_provenance"]["sha256"], "a" * 64)

    def test_evaluator_counts_abstention_when_no_claim_survives(self):
        provider = ContextAwareProvider()
        dataset = FactualityDataset((
            FactualityCase("unknown", "What is the unknown system behavior?"),
        ))
        empty_assembler = LearningContextAssembler(self.learning, self.knowledge)

        def no_evidence(case):
            return empty_assembler.assemble(case.prompt, TokenBudget(10000))

        report = FactualityEvaluator().evaluate(
            dataset, provider, no_evidence, LiteralPhraseAssessor()
        )
        self.assertEqual(report.augmented.abstention_rate, 1.0)
        self.assertEqual(report.cases[0].augmented_response, None)
        self.assertTrue(report.cases[0].abstained)
        # Baseline is generated once; the augmented path abstains before calling the provider.
        self.assertEqual(len(provider.requests), 1)

    def test_assessment_requires_complete_disjoint_claim_labels(self):
        with self.assertRaises(ValueError):
            FactualityAssessment(
                asserted_claims=("claim",), supported_claims=("claim",),
                unsupported_claims=("claim",), unverifiable_claims=(),
            )
        with self.assertRaises(ValueError):
            FactualityAssessment(
                asserted_claims=("claim",), supported_claims=(),
                unsupported_claims=(), unverifiable_claims=(),
            )

    def test_case_claim_labels_must_be_disjoint(self):
        with self.assertRaises(ValueError):
            FactualityCase(
                "bad", "prompt", expected_claims=("same",),
                known_unsupported_claims=("same",),
            )

    def test_literal_assessor_classifies_controlled_fixture_phrases(self):
        case = FactualityCase(
            "labels", "prompt",
            expected_claims=(SUPPORTED,),
            known_unsupported_claims=(UNSUPPORTED,),
            known_unverifiable_claims=("The service supports legacy tokens.",),
        )
        assessment = LiteralPhraseAssessor().assess(
            case, SUPPORTED + " " + UNSUPPORTED
            + " The service supports legacy tokens."
        )
        self.assertEqual(set(assessment.supported_claims), {SUPPORTED})
        self.assertEqual(set(assessment.unsupported_claims), {UNSUPPORTED})
        self.assertEqual(
            assessment.unverifiable_claims,
            ("The service supports legacy tokens.",),
        )

    def test_provider_must_return_generation_response(self):
        class InvalidProvider:
            def generate(self, request):
                return "not a GenerationResponse"

        packet = self.build_packet(FactualityCase("case", "service signed requests"))
        with self.assertRaises(TypeError):
            LearningAugmentedGenerator().generate(
                InvalidProvider(), "service signed requests", packet
            )


if __name__ == "__main__":
    unittest.main()
