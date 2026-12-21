# Phase 2.23 — Evidence integrity verification

## Purpose

Verify that evidence excerpts persisted in the knowledge ledger still match their recorded SHA-256 digests, and report claim state and explicit contradictions without asserting semantic support.

## Contract

- `SQLiteKnowledgeStore.get_evidence(evidence_id)` reads the persisted source record without trusting or validating its stored digest during deserialization. This allows corrupted records to be inspected.
- `SQLiteKnowledgeStore.verify_claim(claim_id)` recomputes SHA-256 over the exact stored UTF-8 excerpt bytes for every referenced evidence record.
- Evidence results distinguish intact content, missing checksum, malformed checksum, checksum mismatch, and missing source.
- Claim results distinguish rejected and unverified claims, evidence-integrity failures, explicit proposition-key conflicts, and the narrow state `evidence_intact_not_truth`.
- Verification never upgrades claim status and never interprets a matching digest as proof that a source entails a claim. SHA-256 establishes byte integrity only.
- Contradiction detection remains deterministic and limited to matching normalized proposition keys with opposite polarity.

## Acceptance tests

Focused tests cover intact evidence, persisted excerpt tampering, missing checksum, unverified-claim non-promotion, contradiction reporting, and reading a corrupted checksum for audit.

Large-scale factuality evaluation, human review, and stress/performance tests remain deferred to final validation.
