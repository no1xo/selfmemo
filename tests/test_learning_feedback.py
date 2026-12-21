import json
import unittest

from selfmemo import (
    AssessmentFeedbackRecorder,
    ClaimCorrection,
    FactualityAssessment,
    FactualityCase,
    LearningContextAssembler,
    LearningEngine,
    SQLiteConfidenceStore,
    SQLiteKnowledgeStore,
    SQLiteLearningStore,
    TokenBudget,
)
from selfmemo.runtime import GenerationResponse


FALSE_CLAIM = "The service does not require signed requests."
CORRECTION = "The service requires signed requests."


class AssessmentFeedbackRecorderTests(unittest.TestCase):
    def setUp(self):
        self.learning_store = SQLiteLearningStore()
        self.learning = LearningEngine(self.learning_store)
        self.confidence_store = SQLiteConfidenceStore()
        self.knowledge = SQLiteKnowledgeStore()
        self.recorder = AssessmentFeedbackRecorder(
            self.learning, confidence_store=self.confidence_store
        )
        self.case = FactualityCase(
            "signed-request",
            "service signed requests",
            expected_claims=(CORRECTION,),
            known_unsupported_claims=(FALSE_CLAIM,),
        )
        self.response = GenerationResponse(
            text=FALSE_CLAIM, provider="fixture", model="fixture-model"
        )

    def tearDown(self):
        self.learning_store.close()
        self.confidence_store.close()
        self.knowledge.close()

    def test_explicit_assessed_correction_becomes_unverified_learned_guidance(self):
        assessment = FactualityAssessment(
            asserted_claims=(FALSE_CLAIM,),
            supported_claims=(),
            unsupported_claims=(FALSE_CLAIM,),
            unverifiable_claims=(),
            corrections=(ClaimCorrection(
                claim=FALSE_CLAIM,
                correction=CORRECTION,
                assessed_by="reviewer-1",
                rationale="Checked against the signed-request specification.",
                evidence_ids=("signed-request-spec-section-4",),
            ),),
        )
        result = self.recorder.record(
            case=self.case, response=self.response, assessment=assessment,
            assessed_by="reviewer-1",
            rationale="Independent review against source evidence.",
            mode="augmented", predicted_confidence=0.95,
            confidence_scope="security",
        )
        self.assertEqual(result.feedback.score, -1.0)
        self.assertIn(CORRECTION, result.feedback.correction)
        self.assertEqual(result.experience.provider, "fixture")
        self.assertEqual(result.experience.model, "fixture-model")
        self.assertEqual(result.confidence_observation.correct, False)
        self.assertEqual(result.confidence_observation.scope, "security")
        self.assertEqual(len(self.confidence_store.observations(scope="security")), 1)
        notes = json.loads(result.feedback.notes)
        self.assertEqual(notes["assessed_by"], "reviewer-1")
        self.assertEqual(notes["corrections"][0]["assessed_by"], "reviewer-1")
        self.assertEqual(
            notes["corrections"][0]["evidence_ids"],
            ["signed-request-spec-section-4"],
        )
        self.assertIn("signed-request-spec-section-4", result.feedback.correction)

        rules = self.learning.recall("service signed requests")
        self.assertEqual(len(rules), 1)
        self.assertIn(CORRECTION, rules[0].guidance)
        packet = LearningContextAssembler(
            self.learning, self.knowledge
        ).assemble("service signed requests", TokenBudget(10000))
        self.assertEqual(packet.claims, ())
        self.assertEqual(len(packet.rules), 1)
        payload = json.loads(packet.text)
        rule_record = next(item for item in payload["records"] if item["source"] == "learned_guidance")
        self.assertEqual(rule_record["metadata"]["verification"], "unverified")
        self.assertTrue(packet.abstention_required)

    def test_negative_rating_without_explicit_correction_creates_no_rule(self):
        assessment = FactualityAssessment(
            asserted_claims=(FALSE_CLAIM,),
            supported_claims=(),
            unsupported_claims=(FALSE_CLAIM,),
            unverifiable_claims=(),
        )
        result = self.recorder.record(
            case=self.case, response=self.response, assessment=assessment,
            assessed_by="reviewer-2", rationale="Incorrect claim.", mode="augmented",
        )
        self.assertEqual(result.feedback.score, -1.0)
        self.assertIsNone(result.feedback.correction)
        self.assertEqual(self.learning.recall("service signed requests"), [])
        self.assertIsNone(result.confidence_observation)

    def test_confidence_correctness_comes_from_independent_assessment(self):
        assessment = FactualityAssessment(
            asserted_claims=(CORRECTION,),
            supported_claims=(CORRECTION,),
            unsupported_claims=(),
            unverifiable_claims=(),
        )
        result = self.recorder.record(
            case=self.case,
            response=GenerationResponse(
                text=CORRECTION, provider="fixture", model="fixture-model"
            ),
            assessment=assessment, assessed_by="reviewer-3",
            rationale="All expected claims supported; no unsupported assertions.",
            mode="augmented", predicted_confidence=0.95,
        )
        self.assertEqual(result.feedback.score, 1.0)
        self.assertTrue(result.confidence_observation.correct)
        self.assertEqual(self.confidence_store.observations()[0].correct, True)

    def test_one_acceptable_alternative_is_sufficient_for_correctness(self):
        case = FactualityCase(
            "alternative-answer", "service signed requests",
            acceptable_answers=(CORRECTION, "The service mandates signed requests."),
        )
        assessment = FactualityAssessment(
            asserted_claims=(CORRECTION,), supported_claims=(CORRECTION,),
            unsupported_claims=(), unverifiable_claims=(),
        )
        result = self.recorder.record(
            case=case,
            response=GenerationResponse(
                text=CORRECTION, provider="fixture", model="fixture-model"
            ),
            assessment=assessment, assessed_by="reviewer",
            rationale="One accepted reference answer is fully supported.",
            mode="augmented", predicted_confidence=0.95,
        )
        self.assertTrue(result.confidence_observation.correct)
        self.assertEqual(result.feedback.score, 1.0)

    def test_missing_expected_claim_is_not_marked_correct(self):
        assessment = FactualityAssessment((), (), (), ())
        result = self.recorder.record(
            case=self.case,
            response=GenerationResponse(text="I cannot verify this.", provider="fixture", model="fixture-model"),
            assessment=assessment, assessed_by="reviewer-4",
            rationale="The answer omitted the expected fact.", mode="augmented",
            predicted_confidence=0.95,
        )
        self.assertEqual(result.feedback.score, 0.0)
        self.assertFalse(result.confidence_observation.correct)

    def test_confidence_prediction_requires_expected_claim_labels(self):
        case = FactualityCase("no-gold", "open-ended prompt")
        assessment = FactualityAssessment((), (), (), ())
        with self.assertRaises(ValueError):
            self.recorder.record(
                case=case, response=self.response, assessment=assessment,
                assessed_by="reviewer", rationale="No expected claim labels.",
                mode="augmented", predicted_confidence=0.9,
            )

    def test_confidence_prediction_requires_a_confidence_store(self):
        recorder = AssessmentFeedbackRecorder(self.learning)
        assessment = FactualityAssessment((), (), (), ())
        with self.assertRaises(ValueError):
            recorder.record(
                case=self.case, response=self.response, assessment=assessment,
                assessed_by="reviewer", rationale="Review", mode="augmented",
                predicted_confidence=0.9,
            )

    def test_correction_must_refer_to_an_unsupported_claim(self):
        with self.assertRaises(ValueError):
            FactualityAssessment(
                asserted_claims=(CORRECTION,),
                supported_claims=(CORRECTION,),
                unsupported_claims=(),
                unverifiable_claims=(),
                corrections=(ClaimCorrection(
                    claim=CORRECTION, correction="Another claim",
                    assessed_by="reviewer", rationale="No basis",
                ),),
            )

    def test_baseline_control_response_cannot_enter_learning_feedback(self):
        assessment = FactualityAssessment(
            asserted_claims=(FALSE_CLAIM,),
            supported_claims=(),
            unsupported_claims=(FALSE_CLAIM,),
            unverifiable_claims=(),
        )
        with self.assertRaisesRegex(ValueError, "baseline/control"):
            self.recorder.record(
                case=self.case, response=self.response, assessment=assessment,
                assessed_by="reviewer", rationale="Control condition assessment.",
                mode="baseline",
            )
        self.assertEqual(self.learning.recall("service signed requests"), [])
        self.assertEqual(self.confidence_store.observations(), [])

    def test_invalid_assessor_and_mode_are_rejected(self):
        assessment = FactualityAssessment((), (), (), ())
        with self.assertRaises(ValueError):
            self.recorder.record(
                case=self.case, response=self.response, assessment=assessment,
                assessed_by=" ", rationale="Review", mode="baseline",
            )
        with self.assertRaises(ValueError):
            self.recorder.record(
                case=self.case, response=self.response, assessment=assessment,
                assessed_by="reviewer", rationale="Review", mode="automatic",
            )


if __name__ == "__main__":
    unittest.main()
