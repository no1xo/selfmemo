# Phase 2.12 — Review workflow and adjudication operations

## Purpose

Phase 2.11 introduced an immutable ledger for assessments bound to an exact
case ID and generated-response SHA-256. Phase 2.12 adds a portable workflow
around that ledger so independent reviewers can receive a reproducible queue
and return structured decisions without exposing benchmark gold labels.

## API

`ReviewedAssessmentWorkflow` is constructed with:
- a `SQLiteReviewedAssessmentStore`;
- a trusted mapping of reviewer IDs to reviewer roles, supplied by the caller.

`export_queue(dataset, responses)` emits deterministic JSON containing the
dataset provenance and one task per case. Each task contains the prompt,
exact response, response hash, source references, category, and a canonical task hash binding all review context. It deliberately
omits expected claims, acceptable answers, and known unsupported/unverifiable
labels to reduce review leakage.

`import_reviews(queue_json, review_json)` validates the schema, exact case/hash
pair, reviewer identity, registered role, rationale, and assessment envelope
before delegating the complete batch to the ledger's atomic importer. Partial
submissions are supported. Duplicate or conflicting records remain subject to
the ledger's idempotency/conflict rules.

The ledger now persists `assessor_role`. Existing SQLite databases are upgraded
additively with a default role of `reviewer`; legacy JSONL records without the
field remain importable. Role is metadata validated against caller-provided
trusted configuration, not proof of reviewer competence or independence.

`coverage(queue_json)` reports total, reviewed, and pending cases. An incomplete
queue remains incomplete; pending cases are never synthesized into labels or
treated as ground truth.

## Safety boundaries

- The workflow does not certify reviewer expertise, independence, or authority.
  The caller owns reviewer registry governance and must authenticate the actual submitter out-of-band; the allowlist validates asserted identity metadata, not cryptographic identity.
- Reviewers receive no gold claim labels through the exported queue.
- A review is accepted only for a case, exact response hash, and intact task-context hash in the queue.
- Malformed, unauthorized, duplicate, or mismatched reviews are rejected
  before ledger import. The ledger performs final schema/conflict validation
  atomically.
- A hash binds bytes; it does not prove truth.
- No model-as-judge output is elevated to independent ground truth by this API.
- No external service, model inference, or non-standard dependency is required.
