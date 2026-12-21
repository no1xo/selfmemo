# Phase 2.3 — Provider-neutral learning context assembly

## Purpose

Phase 2.3 connects the durable learning, evidence, and confidence ledgers to a
single deterministic context packet. It does not call a model, select a
provider, or alter model weights.

## API

`LearningContextAssembler` accepts a `LearningEngine`, a
`SQLiteKnowledgeStore`, and an optional `AbstentionPolicy`. Without a policy,
factual claims fail closed and are excluded. Its `assemble()` method
returns a `LearningContextPacket` containing the serialized context, selected
records, excluded claims, and abstention metadata.

## Trust boundaries

- Explicit corrective feedback is emitted only as `learned_guidance` with
  `verification=unverified` and provenance back to its experience and feedback.
  It is guidance, not a factual assertion.
- Factual claims are eligible only when explicitly verified, supported by
  registered evidence, and free of unresolved opposite-polarity claims.
- A claim also requires a caller-supplied confidence estimate and an
  outcome-calibrated abstention policy that admits it. Missing calibration,
  missing confidence, rejected/unverified claims, and contradictions exclude
  the claim and record a reason.
- The context formatter JSON-encodes records as untrusted data. It does not
  turn retrieved text into executable instructions.
- Claims omitted by the context token budget are reported as excluded.

## Retrieval behavior and limitations

Claim retrieval is deterministic lexical overlap over claim statements and
proposition keys. It is not semantic retrieval and does not infer entailment.
The caller supplies the confidence estimate for each candidate claim; this
module does not manufacture confidence from retrieval relevance.

The packet sets `abstention_required=true` when no factual claim survives the
gates and budget. Callers must respect that flag rather than treating learned
guidance as a substitute for evidence. A packet with verified claims may still
contain excluded-claim reasons; those excluded claims must not be asserted.

## Measurement boundary

These tests establish context-layer safety properties: whether unverified,
rejected, conflicted, or under-calibrated claims are withheld. They do not
measure generated-answer factuality or prove a reduction in model hallucination,
because this phase deliberately does not invoke a generation provider. That
outcome must be measured in a later provider-neutral evaluation harness using
fixed, independently labeled prompts and generated outputs; no improvement is
claimed from context assembly alone.

## Acceptance tests

`tests/test_learning_context.py` covers unverified correction handling,
verified-claim provenance, calibration gating, abstention, rejection,
contradiction suppression, deterministic claim retrieval, and input
validation. These tests are focused unit/regression checks; large benchmarks
remain deferred to final validation.
