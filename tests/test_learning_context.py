import json
import unittest

from selfmemo import (
    AbstentionPolicy,
    ConfidenceCalibrator,
    ConfidenceObservation,
    EvidenceSource,
    LearningContextAssembler,
    LearningEngine,
    KnowledgeClaim,
    SQLiteConfidenceStore,
    SQLiteKnowledgeStore,
    SQLiteLearningStore,
    TokenBudget,
)


class LearningContextAssemblerTests(unittest.TestCase):
    def setUp(self):
        self.learning_store = SQLiteLearningStore()
        self.learning = LearningEngine(self.learning_store)
        self.knowledge = SQLiteKnowledgeStore()
        self.confidence_store = SQLiteConfidenceStore()
        self.calibrator = ConfidenceCalibrator(self.confidence_store)
        self.policy = AbstentionPolicy(
            self.calibrator, minimum_observations=20, minimum_lower_bound=0.80
        )
        self.assembler = LearningContextAssembler(
            self.learning, self.knowledge, abstention_policy=self.policy
        )
        self.knowledge.add_evidence(EvidenceSource.from_content(
            source_uri="https://example.org/python", source_type="documentation",
            content="Python dictionaries preserve insertion order.",
            evidence_id="python-evidence",
        ))

    def tearDown(self):
        self.learning_store.close()
        self.knowledge.close()
        self.confidence_store.close()

    def add_claim(self, claim_id, statement, key, polarity=True, status="verified"):
        self.knowledge.add_claim(KnowledgeClaim(
            id=claim_id, statement=statement, proposition_key=key,
            polarity=polarity, evidence_ids=("python-evidence",),
        ))
        self.knowledge.assess_claim(
            claim_id, status=status, assessed_by="independent-reviewer",
            rationale="Compared with the cited documentation.",
        )

    def calibrate_reliable_bucket(self):
        for index in range(20):
            self.confidence_store.record(ConfidenceObservation(
                id=f"correct-{index}", confidence=0.95, correct=True,
                assessed_by="independent-reviewer",
                rationale="Checked against authoritative reference.",
            ))

    def test_explicit_correction_is_included_only_as_unverified_guidance(self):
        experience = self.learning.observe(
            task="write python dictionary tests", input_text="Add tests",
            output_text="Test omitted insertion order.",
            provider="provider-a", model="model-a",
        )
        self.learning.feedback(
            experience.id, score=-1,
            correction="Include insertion-order and overwrite cases.",
        )
        packet = self.assembler.assemble(
            "write python dictionary tests", TokenBudget(10000)
        )
        payload = json.loads(packet.text)
        record = next(item for item in payload["records"] if item["source"] == "learned_guidance")
        self.assertEqual(record["metadata"]["verification"], "unverified")
        self.assertEqual(record["provenance"]["trust_level"], "unverified_user_correction")
        self.assertEqual(len(packet.rules), 1)
        self.assertEqual(packet.claims, ())
        self.assertTrue(packet.abstention_required)

    def test_verified_claim_requires_calibration_and_is_provenance_tagged(self):
        self.add_claim(
            "dict-order", "Python dictionaries preserve insertion order.",
            "python dictionaries preserve insertion order",
        )
        self.calibrate_reliable_bucket()
        packet = self.assembler.assemble(
            "python dictionaries insertion order", TokenBudget(10000),
            claim_confidences={"dict-order": 0.95},
        )
        payload = json.loads(packet.text)
        record = next(item for item in payload["records"] if item["source"] == "verified_knowledge")
        self.assertEqual(record["provenance"]["evidence_ids"], ["python-evidence"])
        self.assertEqual(record["metadata"]["status"], "verified")
        self.assertGreater(record["metadata"]["confidence_lower_bound"], 0.80)
        self.assertEqual([item.id for item in packet.claims], ["dict-order"])
        self.assertFalse(packet.abstention_required)

    def test_unverified_and_rejected_claims_never_enter_context(self):
        self.add_claim(
            "unverified", "Python dictionaries preserve insertion order.",
            "python dictionaries preserve insertion order", status="unverified",
        )
        self.add_claim(
            "rejected", "Python dictionaries randomize insertion order.",
            "python dictionaries preserve insertion order", polarity=False, status="rejected",
        )
        packet = self.assembler.assemble(
            "python dictionaries insertion order", TokenBudget(10000),
            claim_confidences={"unverified": 0.99, "rejected": 0.99},
        )
        self.assertEqual(packet.claims, ())
        self.assertEqual(
            {item.reason for item in packet.excluded_claims},
            {"claim_unverified", "claim_rejected"},
        )
        self.assertNotIn("unverified", packet.text)
        self.assertNotIn("rejected", packet.text)
        self.assertTrue(packet.abstention_required)

    def test_opposite_verified_claims_are_suppressed_as_conflicted(self):
        self.add_claim(
            "positive", "Python dictionaries preserve insertion order.",
            "python dictionaries preserve insertion order",
        )
        self.add_claim(
            "negative", "Python dictionaries do not preserve insertion order.",
            "python dictionaries preserve insertion order", polarity=False,
        )
        self.calibrate_reliable_bucket()
        packet = self.assembler.assemble(
            "python dictionaries insertion order", TokenBudget(10000),
            claim_confidences={"positive": 0.95, "negative": 0.95},
        )
        self.assertEqual(packet.claims, ())
        self.assertEqual({item.reason for item in packet.excluded_claims}, {"claim_conflicted"})
        self.assertTrue(packet.abstention_required)

    def test_insufficient_calibration_forces_abstention(self):
        self.add_claim(
            "dict-order", "Python dictionaries preserve insertion order.",
            "python dictionaries preserve insertion order",
        )
        packet = self.assembler.assemble(
            "python dictionaries insertion order", TokenBudget(10000),
            claim_confidences={"dict-order": 0.95},
        )
        self.assertEqual(packet.claims, ())
        self.assertEqual(packet.excluded_claims[0].reason, "insufficient_calibration_data")
        self.assertTrue(packet.abstention_required)

    def test_claim_confidence_is_mandatory(self):
        self.add_claim(
            "dict-order", "Python dictionaries preserve insertion order.",
            "python dictionaries preserve insertion order",
        )
        self.calibrate_reliable_bucket()
        packet = self.assembler.assemble(
            "python dictionaries insertion order", TokenBudget(10000)
        )
        self.assertEqual(packet.excluded_claims[0].reason, "claim_confidence_missing")
        self.assertTrue(packet.abstention_required)

    def test_lexical_claim_search_is_deterministic_and_includes_non_verified_states(self):
        self.add_claim(
            "dict-order", "Python dictionaries preserve insertion order.",
            "python dictionaries preserve insertion order", status="unverified",
        )
        self.assertEqual(
            [item.id for item in self.knowledge.search_claims("python dictionaries")],
            ["dict-order"],
        )
        self.assertEqual(self.knowledge.search_claims("unrelated database topic"), [])

    def test_claim_excluded_by_context_budget_is_reported_and_abstains(self):
        statement = "Python dictionaries preserve insertion order. " + ("details " * 300)
        self.add_claim(
            "long-dict-claim", statement,
            "python dictionaries preserve insertion order",
        )
        self.calibrate_reliable_bucket()
        packet = self.assembler.assemble(
            "python dictionaries insertion order", TokenBudget(1000),
            claim_confidences={"long-dict-claim": 0.95},
        )
        self.assertEqual(packet.claims, ())
        self.assertEqual(packet.excluded_claims[0].reason, "token_budget_exceeded")
        self.assertTrue(packet.abstention_required)

    def test_guidance_only_requires_explicit_opt_in_and_preserves_unverified_status(self):
        experience = self.learning.observe(
            task="write python dictionary tests",
            input_text="Add tests",
            output_text="The initial tests omit boundary cases.",
            provider="provider-a",
            model="model-a",
        )
        self.learning.feedback(
            experience.id,
            score=-1.0,
            correction="Include boundary and malformed-input cases.",
        )

        default_packet = self.assembler.assemble(
            "write python dictionary tests", TokenBudget(10000)
        )
        self.assertTrue(default_packet.abstention_required)

        packet = self.assembler.assemble(
            "write python dictionary tests",
            TokenBudget(10000),
            allow_guidance_only=True,
        )
        self.assertFalse(packet.abstention_required)
        self.assertEqual(packet.claims, ())
        self.assertEqual(len(packet.rules), 1)
        payload = json.loads(packet.text)
        record = next(
            item for item in payload["records"]
            if item["source"] == "learned_guidance"
        )
        self.assertEqual(record["metadata"]["verification"], "unverified")
        self.assertEqual(
            record["provenance"]["trust_level"],
            "unverified_user_correction",
        )

    def test_guidance_only_flag_requires_boolean(self):
        with self.assertRaises(TypeError):
            self.assembler.assemble(
                "write python tests",
                TokenBudget(1000),
                allow_guidance_only="yes",
            )

    def test_without_abstention_policy_no_factual_claim_is_admitted(self):
        self.add_claim(
            "dict-order", "Python dictionaries preserve insertion order.",
            "python dictionaries preserve insertion order",
        )
        assembler = LearningContextAssembler(self.learning, self.knowledge)
        packet = assembler.assemble(
            "python dictionaries insertion order", TokenBudget(10000),
            claim_confidences={"dict-order": 0.99},
        )
        self.assertEqual(packet.excluded_claims[0].reason, "abstention_policy_missing")
        self.assertTrue(packet.abstention_required)

    def test_claim_confidences_must_be_a_mapping_when_supplied(self):
        for value in ([("claim-id", 0.9)], "claim-id"):
            with self.subTest(value=value), self.assertRaisesRegex(
                TypeError, "claim_confidences must be a mapping"
            ):
                self.assembler.assemble(
                    "python dictionaries insertion order",
                    TokenBudget(10000),
                    claim_confidences=value,
                )

    def test_invalid_limits_and_empty_task_are_rejected(self):
        with self.assertRaises(ValueError):
            self.assembler.assemble("", TokenBudget(100))
        with self.assertRaises(ValueError):
            self.assembler.assemble("python dictionaries", TokenBudget(100), max_rules=-1)
        with self.assertRaises(ValueError):
            self.assembler.assemble("python dictionaries", TokenBudget(100), max_claims=1.5)


    def test_tampered_verified_evidence_is_excluded_from_context(self):
        self.add_claim(
            "tampered-claim",
            "Python dictionaries preserve insertion order.",
            "python dictionaries preserve insertion order",
        )
        self.calibrate_reliable_bucket()
        with self.knowledge._connection:
            self.knowledge._connection.execute(
                "UPDATE evidence_sources SET excerpt=? WHERE id=?",
                ("Altered persisted documentation.", "python-evidence"),
            )

        packet = self.assembler.assemble(
            "python dictionaries insertion order",
            TokenBudget(10000),
            claim_confidences={"tampered-claim": 0.95},
        )
        self.assertEqual(packet.claims, ())
        self.assertEqual(
            packet.excluded_claims[0].reason, "evidence_integrity_failure"
        )
        self.assertTrue(packet.abstention_required)
        self.assertNotIn("Python dictionaries preserve insertion order.", packet.text)


if __name__ == "__main__":
    unittest.main()
