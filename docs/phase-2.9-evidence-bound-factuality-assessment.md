# Phase 2.9 — Evidence-bound factuality assessment

## Conservative support validation

`EvidenceBoundFactualityAssessor` wraps an independent
`FactualityAssessor`. It does not extract claims or decide truth itself.
It validates only the wrapped assessor's proposed `supported` labels against
the persistent knowledge ledger.

A proposed supported statement remains supported only when:
- an exact whitespace/case-normalized statement exists in the knowledge store;
- the claim status is explicitly `verified`;
- the claim has one or more attached evidence IDs; and
- the knowledge store reports no unresolved opposite-polarity claim.

If any condition fails, the statement is relabeled `unverifiable`, never
silently retained as supported. The wrapper does not upgrade unsupported or
unverifiable claims.

## Evidence traceability

`FactualityAssessment.evidence_ids_by_claim` records the evidence IDs that
justify each supported statement. Validation prevents evidence references
from being attached to unsupported/unverifiable claims or from being empty.
This makes the assessment output traceable to the evidence ledger.

## Boundaries

- Matching is deliberately exact after case-folding and whitespace
  normalization. Semantic equivalence/paraphrase matching is not inferred.
- The ledger's `verified` status is an explicit prior assessment, not an
  automatic conclusion drawn from lexical overlap.
- Evidence existence and contradiction checks are deterministic; they do not
  prove that the evidence source is current or authoritative.
- Use an independent assessor for claim extraction and initial classification.
  This wrapper is a conservative evidence gate, not an LLM judge.
