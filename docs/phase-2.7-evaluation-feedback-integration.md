# Phase 2.7 — Evaluation-to-learning feedback integration

## End-to-end path

`FactualityEvaluator.evaluate()` can now accept an optional
`AssessmentFeedbackRecorder`. When enabled, it persists only the
learning-augmented response after independent assessment.

- Baseline responses remain controls and are not written into the learning
  ledger. `AssessmentFeedbackRecorder.record()` rejects `mode="baseline"` so
  direct callers cannot bypass this isolation boundary.
- An augmented response is recorded with its provider/model provenance,
  evaluation case ID, assessor identity, rationale, and claim-level labels.
- An explicit `ClaimCorrection` creates reusable learned guidance.
- A score without an explicit correction does not create a rule.
- Feedback record IDs are included in each evaluation case result.
- All feedback is persisted after the complete evaluation pass, so a correction from an early case cannot leak into later cases in the same benchmark run.
- If the generation adapter abstains before calling the provider, no fake
  generation experience or confidence observation is recorded.

## Confidence integration

An optional `confidence_extractor` can read a prediction from the
`GenerationResponse`. The recorder pairs that forecast with correctness
derived from the independent assessment. It does not use model self-report as
the correctness label.

Confidence observations are skipped when the case has no expected or
acceptable answer labels. The caller must configure a confidence store on the
recorder before supplying predictions.

## Safety and scope

Learned corrections are still marked unverified when reintroduced into
generation context. They cannot override evidence verification or the
abstention policy. Baseline control outputs are intentionally excluded from
persistent learning to avoid training the system on the unaugmented control
condition.

The learning and confidence stores remain separate ledgers; their writes are
not an atomic cross-store transaction.
