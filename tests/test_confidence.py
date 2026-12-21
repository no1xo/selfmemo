import sqlite3
import tempfile
import unittest
from pathlib import Path

from selfmemo import (
    AbstentionPolicy,
    ConfidenceCalibrator,
    ConfidenceObservation,
    EvidenceSource,
    KnowledgeClaim,
    SQLiteConfidenceStore,
    SQLiteKnowledgeStore,
)


class ConfidenceCalibrationTests(unittest.TestCase):
    def setUp(self):
        self.store = SQLiteConfidenceStore()
        self.calibrator = ConfidenceCalibrator(self.store)

    def tearDown(self):
        self.store.close()

    def record(self, observation_id, confidence, correct, *, scope="global"):
        self.store.record(ConfidenceObservation(
            id=observation_id, confidence=confidence, correct=correct,
            assessed_by="independent-reviewer",
            rationale="Compared against the authoritative reference.",
            scope=scope,
        ))

    def test_calibration_uses_assessed_outcomes_not_ratings(self):
        self.record("c1", 0.85, True)
        self.record("c2", 0.85, False)
        estimate = self.calibrator.calibrate(0.85)
        self.assertEqual(estimate.observation_count, 2)
        self.assertEqual(estimate.correct_count, 1)
        self.assertAlmostEqual(estimate.calibrated_confidence, (1 + 2 * 0.85) / 4)

    def test_confidence_one_is_counted_once_in_last_bucket(self):
        self.record("perfect", 1.0, True)
        estimate = self.calibrator.calibrate(1.0)
        self.assertEqual(estimate.observation_count, 1)
        self.assertEqual(estimate.correct_count, 1)

    def test_calibration_isolated_by_scope(self):
        self.record("global-1", 0.85, False)
        self.record("domain-1", 0.85, True, scope="technical")
        estimate = self.calibrator.calibrate(0.85, scope="technical")
        self.assertEqual(estimate.observation_count, 1)
        self.assertEqual(estimate.correct_count, 1)

    def test_confidence_metrics_report_brier_and_ece(self):
        self.record("m1", 0.9, True)
        self.record("m2", 0.9, False)
        metrics = self.calibrator.metrics()
        self.assertEqual(metrics.observation_count, 2)
        self.assertAlmostEqual(metrics.brier_score, 0.41)
        self.assertAlmostEqual(metrics.expected_calibration_error, 0.4)

    def test_empty_confidence_metrics_are_undefined_not_perfect(self):
        metrics = self.calibrator.metrics()
        self.assertEqual(metrics.observation_count, 0)
        self.assertIsNone(metrics.brier_score)
        self.assertIsNone(metrics.expected_calibration_error)

    def test_subjective_non_boolean_outcome_is_rejected(self):
        with self.assertRaises(TypeError):
            ConfidenceObservation(
                id="bad", confidence=0.9, correct=1,
                assessed_by="reviewer", rationale="rating",
            )

    def test_abstains_without_sufficient_calibration_data(self):
        policy = AbstentionPolicy(self.calibrator, minimum_observations=2)
        decision = policy.decide(
            0.95, evidence_verified=True, contradiction_free=True
        )
        self.assertFalse(decision.allowed)
        self.assertEqual(decision.reason, "insufficient_calibration_data")

    def test_abstains_when_evidence_is_unverified_or_conflicted(self):
        policy = AbstentionPolicy(self.calibrator)
        unverified = policy.decide(
            0.95, evidence_verified=False, contradiction_free=True
        )
        conflicted = policy.decide(
            0.95, evidence_verified=True, contradiction_free=False
        )
        self.assertEqual(unverified.reason, "evidence_not_verified")
        self.assertEqual(conflicted.reason, "contradictory_evidence")

    def test_wilson_lower_bound_prevents_small_sample_overconfidence(self):
        for index in range(20):
            self.record(f"correct-{index}", 0.95, True)
        estimate = self.calibrator.calibrate(0.95)
        self.assertLess(estimate.lower_bound, 0.95)
        self.assertGreater(estimate.lower_bound, 0.80)

    def test_policy_allows_only_verified_claim_after_sufficient_reliable_outcomes(self):
        for index in range(20):
            self.record(f"allow-{index}", 0.95, True)
        knowledge = SQLiteKnowledgeStore()
        knowledge.add_evidence(EvidenceSource.from_content(
            source_uri="https://example.org/source", source_type="specification",
            content="The service requires signed requests.", evidence_id="allow-ev",
        ))
        claim = KnowledgeClaim(
            id="allow-claim", statement="The service requires signed requests.",
            proposition_key="service requires signed requests", polarity=True,
            evidence_ids=("allow-ev",),
        )
        knowledge.add_claim(claim)
        knowledge.assess_claim(
            claim.id, status="verified", assessed_by="reviewer", rationale="source supports claim"
        )
        decision = AbstentionPolicy(self.calibrator).decide_claim(knowledge, claim.id, 0.95)
        self.assertTrue(decision.allowed)
        self.assertEqual(decision.reason, "sufficient_evidence_and_calibration")
        knowledge.close()

    def test_confidence_observations_are_immutable(self):
        self.record("immutable", 0.8, True)
        with self.assertRaises(sqlite3.IntegrityError):
            self.store._connection.execute(
                "UPDATE confidence_observations SET correct=0 WHERE id='immutable'"
            )
        with self.assertRaises(Exception):
            self.store._connection.execute(
                "DELETE FROM confidence_observations WHERE id='immutable'"
            )

    def test_confidence_ledger_survives_restart(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "confidence.db"
            with SQLiteConfidenceStore(path) as store:
                store.record(ConfidenceObservation(
                    id="persisted", confidence=0.8, correct=True,
                    assessed_by="reviewer", rationale="checked",
                ))
            with SQLiteConfidenceStore(path) as reopened:
                self.assertEqual(len(reopened.observations()), 1)

    def test_claim_decision_requires_verified_conflict_free_knowledge(self):
        knowledge = SQLiteKnowledgeStore()
        evidence = EvidenceSource.from_content(
            source_uri="https://example.org/source", source_type="specification",
            content="The service requires signed requests.", evidence_id="ev",
        )
        knowledge.add_evidence(evidence)
        claim = KnowledgeClaim(
            id="verified-claim", statement="The service requires signed requests.",
            proposition_key="service requires signed requests", polarity=True,
            evidence_ids=("ev",),
        )
        knowledge.add_claim(claim)
        policy = AbstentionPolicy(self.calibrator)
        unverified = policy.decide_claim(knowledge, claim.id, 0.9)
        self.assertEqual(unverified.reason, "evidence_not_verified")
        knowledge.assess_claim(
            claim.id, status="verified", assessed_by="reviewer", rationale="source supports claim"
        )
        self.assertEqual(
            policy.decide_claim(knowledge, claim.id, 0.9).reason,
            "insufficient_calibration_data",
        )
        knowledge.close()


    def test_policy_rejects_verified_claim_when_persisted_evidence_is_tampered(self):
        knowledge = SQLiteKnowledgeStore()
        knowledge.add_evidence(EvidenceSource.from_content(
            source_uri="https://example.org/source",
            source_type="specification",
            content="The service requires signed requests.",
            evidence_id="tampered-ev",
        ))
        claim = KnowledgeClaim(
            id="tampered-claim",
            statement="The service requires signed requests.",
            proposition_key="service requires signed requests",
            polarity=True,
            evidence_ids=("tampered-ev",),
        )
        knowledge.add_claim(claim)
        knowledge.assess_claim(
            claim.id, status="verified", assessed_by="reviewer",
            rationale="Synthetic test fixture; not an independent truth assessment.",
        )
        with knowledge._connection:
            knowledge._connection.execute(
                "UPDATE evidence_sources SET excerpt=? WHERE id=?",
                ("Altered persisted evidence.", "tampered-ev"),
            )

        decision = AbstentionPolicy(self.calibrator).decide_claim(
            knowledge, claim.id, 0.95
        )
        self.assertFalse(decision.allowed)
        self.assertEqual(decision.reason, "evidence_integrity_failure")
        knowledge.close()


if __name__ == "__main__":
    unittest.main()
