# Phase 2.11 — Immutable reviewed-assessment ledger

## Purpose

Factuality evaluation requires an independent assessor. A review must not be
reused for a different model response or silently changed after it has
influenced learning and calibration.

## API

`SQLiteReviewedAssessmentStore` stores an assessment keyed by:
- factuality case ID;
- SHA-256 of the exact UTF-8 response text.

Each record retains assessor identity, rationale, full claim-level labels,
explicit corrections, and evidence IDs. The ledger rejects updates and
deletes. Re-recording the same case/response with identical review data is
idempotent; a conflicting review is rejected rather than overwriting history.

`ReviewedFactualityAssessor` implements the existing assessor protocol. It
returns a review only for the exact case/response pair and raises `KeyError`
when no matching review exists. This allows a generation run to be reviewed
offline and then evaluated reproducibly without invoking a model-as-judge.

## Interchange

`export_jsonl()` emits review records suitable for external adjudication
workflows. `import_jsonl()` imports the same schema and is idempotent. The
response hash is checked when the assessor is used: a review imported for a
different response cannot be applied to it.

## Boundaries

- The store does not decide whether a reviewer is qualified or independent.
  The caller is responsible for reviewer governance.
- SHA-256 binds a review to exact response bytes; it does not prove the
  response or the review is truthful.
- Evidence IDs are retained for audit and can be checked with
  `EvidenceBoundFactualityAssessor`.
- No external model, network service, or ML dependency is required.
