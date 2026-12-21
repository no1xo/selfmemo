# Phase 2.5 — Assessment feedback loop

## Purpose

Phase 2.5 persists independently assessed generation outcomes back into the
provider-neutral learning and confidence ledgers.

## Learning feedback

`AssessmentFeedbackRecorder` records the prompt and provider response as a
`LearningExperience`, then appends a `LearningFeedback` assessment.

- Unsupported assertions produce a negative score.
- Unverifiable assertions or missing expected claims do not count as correct.
- A positive score requires all expected claims to be supported and no
  unsupported or unverifiable assertions.
- A learned rule is created only when the independent assessment includes an
  explicit `ClaimCorrection` tied to a claim labeled unsupported.
- A score or negative rating alone never invents corrective guidance.

Corrections remain unverified guidance when later assembled into generation
context. They do not become verified facts; factual promotion still requires
the separate evidence and verification workflow.

## Confidence calibration

If the caller supplies a predicted confidence and a confidence store, the
recorder appends a `ConfidenceObservation`. Its `correct` label is derived
from the independent assessment, not the model's self-report. The prediction
is only the forecast being calibrated. No confidence observation is written
when no prediction is supplied or when no confidence store is configured.

Confidence labels are answer-level and conservative: an answer is correct
only when it covers every expected claim and contains no unsupported or
unverifiable claims. Cases without expected claims do not produce a confidence observation, because no answer-level truth target is available.

## Provenance and transaction boundary

Feedback notes preserve the assessor identity, rationale, claim labels,
corrections, and evaluation mode. Experiences preserve provider/model
provenance. The learning and confidence stores are separate SQLite ledgers;
writes across them are not a single cross-database transaction.

## Acceptance tests

`tests/test_learning_feedback.py` verifies explicit-correction learning,
rating-only non-learning, assessor-derived confidence labels, missing-claim
handling, provenance, and the rule that corrections remain unverified when
reintroduced into context.
