import tempfile
import unittest
from pathlib import Path

from selfmemo import EvidenceSource, KnowledgeClaim, SQLiteKnowledgeStore


class EvidenceKnowledgeTests(unittest.TestCase):
    def setUp(self):
        self.store = SQLiteKnowledgeStore()
        self.evidence = EvidenceSource.from_content(
            source_uri="https://example.org/spec", source_type="documentation",
            content="The protocol requires signed requests.", evidence_id="evidence-1",
            retrieved_at="2026-01-01T00:00:00Z",
        )
        self.store.add_evidence(self.evidence)

    def tearDown(self):
        self.store.close()

    def claim(self, claim_id="claim-1", *, polarity=True, key="protocol signed requests"):
        return KnowledgeClaim(
            id=claim_id, statement="The protocol requires signed requests." if polarity
            else "The protocol does not require signed requests.",
            proposition_key=key, polarity=polarity, evidence_ids=("evidence-1",),
        )

    def test_claims_start_unverified_and_are_not_usable(self):
        self.store.add_claim(self.claim())
        self.assertEqual(self.store.get_claim("claim-1").status, "unverified")
        self.assertEqual(self.store.usable_claims(), [])

    def test_explicit_assessment_is_required_for_verified_knowledge(self):
        self.store.add_claim(self.claim())
        self.store.assess_claim(
            "claim-1", status="verified", assessed_by="reviewer",
            rationale="Evidence excerpt directly supports the statement.",
            assessment_id="assessment-1",
        )
        self.assertEqual([item.id for item in self.store.usable_claims()], ["claim-1"])

    def test_opposite_polarity_suppresses_both_claims_from_usable_set(self):
        self.store.add_claim(self.claim())
        self.store.add_claim(self.claim("claim-2", polarity=False, key=" PROTOCOL   SIGNED REQUESTS "))
        self.store.assess_claim(
            "claim-1", status="verified", assessed_by="reviewer", rationale="reviewed"
        )
        self.store.assess_claim(
            "claim-2", status="verified", assessed_by="reviewer", rationale="reviewed"
        )
        self.assertEqual([item.id for item in self.store.find_contradictions("claim-1")], ["claim-2"])
        self.assertEqual(self.store.usable_claims(), [])

    def test_claim_cannot_be_inserted_as_verified(self):
        verified = KnowledgeClaim(
            id="preverified", statement="Claim", proposition_key="claim",
            polarity=True, evidence_ids=("evidence-1",), status="verified",
        )
        with self.assertRaises(ValueError):
            self.store.add_claim(verified)

    def test_claim_requires_existing_evidence(self):
        claim = KnowledgeClaim(
            id="orphan", statement="Claim", proposition_key="claim", polarity=True,
            evidence_ids=("missing",),
        )
        with self.assertRaises(KeyError):
            self.store.add_claim(claim)

    def test_claim_requires_at_least_one_evidence_reference(self):
        with self.assertRaises(ValueError):
            KnowledgeClaim(
                id="empty", statement="Claim", proposition_key="claim",
                polarity=True, evidence_ids=(),
            )

    def test_evidence_checksum_is_deterministic(self):
        import hashlib
        expected = hashlib.sha256(b"The protocol requires signed requests.").hexdigest()
        self.assertEqual(self.evidence.checksum_sha256, expected)

    def test_explicit_evidence_checksum_must_match_captured_excerpt(self):
        with self.assertRaisesRegex(ValueError, "must match"):
            EvidenceSource(
                id="forged-evidence",
                source_uri="https://example.org/spec",
                source_type="documentation",
                excerpt="The protocol requires signed requests.",
                checksum_sha256="0" * 64,
            )

    def test_evidence_checksum_rejects_non_string_values(self):
        with self.assertRaisesRegex(TypeError, "must be a string"):
            EvidenceSource(
                id="invalid-evidence",
                source_uri="https://example.org/spec",
                source_type="documentation",
                excerpt="The protocol requires signed requests.",
                checksum_sha256=123,
            )

    def test_explicit_uppercase_evidence_checksum_is_normalized(self):
        import hashlib
        digest = hashlib.sha256(b"Captured excerpt").hexdigest()
        item = EvidenceSource(
            id="uppercase-evidence",
            source_uri="https://example.org/spec",
            source_type="documentation",
            excerpt="Captured excerpt",
            checksum_sha256=digest.upper(),
        )
        self.assertEqual(item.checksum_sha256, digest)


    def test_assessment_requires_actor_and_rationale(self):
        self.store.add_claim(self.claim())
        with self.assertRaises(ValueError):
            self.store.assess_claim(
                "claim-1", status="verified", assessed_by="", rationale="reviewed"
            )

    def test_evidence_and_assessment_survive_restart(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "knowledge.db"
            with SQLiteKnowledgeStore(path) as store:
                store.add_evidence(self.evidence)
                store.add_claim(self.claim())
                store.assess_claim(
                    "claim-1", status="verified", assessed_by="reviewer",
                    rationale="source checked",
                )
            with SQLiteKnowledgeStore(path) as reopened:
                self.assertEqual(reopened.get_claim("claim-1").status, "verified")
                self.assertEqual(len(reopened.usable_claims()), 1)

    def test_rejected_opposite_claim_no_longer_blocks_verified_claim(self):
        self.store.add_claim(self.claim())
        self.store.add_claim(self.claim("claim-2", polarity=False))
        self.store.assess_claim(
            "claim-1", status="verified", assessed_by="reviewer", rationale="supported"
        )
        self.store.assess_claim(
            "claim-2", status="rejected", assessed_by="reviewer", rationale="refuted"
        )
        self.assertEqual(self.store.find_contradictions("claim-1"), [])
        self.assertEqual([item.id for item in self.store.usable_claims()], ["claim-1"])



    def test_verified_claim_reports_intact_evidence_without_claiming_truth(self):
        self.store.add_claim(self.claim())
        self.store.assess_claim(
            "claim-1", status="verified", assessed_by="reviewer", rationale="reviewed"
        )
        result = self.store.verify_claim("claim-1")
        self.assertEqual(result.status, "evidence_intact_not_truth")
        self.assertEqual(result.evidence[0].status, "intact")
        self.assertEqual(result.evidence[0].expected_sha256, result.evidence[0].actual_sha256)

    def test_verifier_detects_persisted_excerpt_tampering(self):
        self.store.add_claim(self.claim())
        self.store.assess_claim(
            "claim-1", status="verified", assessed_by="reviewer", rationale="reviewed"
        )
        self.store._connection.execute(
            "UPDATE evidence_sources SET excerpt=? WHERE id=?",
            ("Tampered excerpt.", "evidence-1"),
        )
        result = self.store.verify_claim("claim-1")
        self.assertEqual(result.status, "evidence_integrity_failure")
        self.assertEqual(result.evidence[0].status, "checksum_mismatch")

    def test_verifier_detects_missing_checksum(self):
        self.store.add_claim(self.claim())
        self.store.assess_claim(
            "claim-1", status="verified", assessed_by="reviewer", rationale="reviewed"
        )
        self.store._connection.execute(
            "UPDATE evidence_sources SET checksum_sha256=NULL WHERE id=?",
            ("evidence-1",),
        )
        result = self.store.verify_claim("claim-1")
        self.assertEqual(result.status, "evidence_integrity_failure")
        self.assertEqual(result.evidence[0].status, "missing_checksum")

    def test_verifier_reports_unverified_claim_without_promoting_it(self):
        self.store.add_claim(self.claim())
        result = self.store.verify_claim("claim-1")
        self.assertEqual(result.status, "unverified")
        self.assertEqual(self.store.get_claim("claim-1").status, "unverified")

    def test_verifier_reports_explicit_contradiction(self):
        self.store.add_claim(self.claim())
        self.store.add_claim(self.claim("claim-2", polarity=False))
        self.store.assess_claim(
            "claim-1", status="verified", assessed_by="reviewer", rationale="reviewed"
        )
        result = self.store.verify_claim("claim-1")
        self.assertEqual(result.status, "conflicted")
        self.assertEqual(result.contradiction_ids, ("claim-2",))

    def test_get_evidence_exposes_corrupt_checksum_for_audit(self):
        self.store._connection.execute(
            "UPDATE evidence_sources SET checksum_sha256=? WHERE id=?",
            ("0" * 64, "evidence-1"),
        )
        stored = self.store.get_evidence("evidence-1")
        self.assertEqual(stored.checksum_sha256, "0" * 64)
        self.assertEqual(self.store.verify_claim if False else stored.id, "evidence-1")


if __name__ == "__main__":
    unittest.main()
