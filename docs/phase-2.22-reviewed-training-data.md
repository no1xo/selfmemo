# Phase 2.22 — evidence-bound reviewed training corpus

## Purpose

Create deterministic supervised fine-tuning (SFT) examples and preference pairs
from the immutable, exact-response-bound factuality review ledger. This is a
data-preparation stage only. It does not authenticate reviewers, establish
reviewer expertise, infer truth, invoke a model, download data, or update model
weights.

## Safety and admission rules

- The caller supplies the trusted reviewer-ID/role mapping. The builder checks
  that metadata against the immutable assessment record; this is not
  authentication. Production reviewer authentication and qualification remain
  an explicitly separate prerequisite.
- Every exported source response must match an immutable ledger record by
  case ID and exact response SHA-256.
- The report's case ordering, claim assessments, recomputed metrics, and dataset
  provenance must match the supplied dataset.
- Every supported claim must have evidence IDs.
- An unsupported claim is eligible for correction only when the reviewer
  supplied an exact correction, that correction has its own evidence IDs, and
  the original response contains the incorrect claim exactly once.
- A response with any unverifiable claim is excluded. A response with missing
  or ambiguous corrections is excluded. Partial corrections are never
  promoted to a training target.
- Expected claims must be covered by supported claims or evidence-bound
  corrections; an acceptable answer must likewise be present in the reviewed
  target.
- Abstained augmented responses are not turned into fabricated training
  targets.
- All exported examples retain case, response digest, reviewer metadata,
  evidence IDs, and source references. The dataset sidecar also binds the
  source URI, license, immutable revision, source SHA-256, and canonical
  dataset fingerprint. Output is deterministic and content-addressed.

ClaimCorrection.evidence_ids is optional for backward compatibility with
older review records. A correction without evidence IDs remains reviewable but
is ineligible for training export.

## API

```python
from selfmemo import (
    ReviewedTrainingDatasetBuilder,
    SQLiteReviewedAssessmentStore,
)

artifact = ReviewedTrainingDatasetBuilder().build(
    dataset,
    factuality_report,
    reviewed_assessment_store,
    reviewer_roles={
        "reviewer-id-from-trusted-registry": "independent_reviewer",
    },
    modes=("baseline", "augmented"),
)

jsonl = artifact.to_jsonl()
digest = artifact.dataset_sha256
```

The JSONL contains kind=sft examples and kind=preference pairs. SFT
targets are the exact reviewed response when all claims are supported, or an
exact replacement of every unsupported claim when every replacement is
evidence-bound. Preference pairs use that corrected target as chosen and
the exact reviewed original response as rejected.

## Acceptance criteria

- Unit tests cover exact response binding, reviewer allowlisting, ledger/report
  equality, evidence-bound corrections, incomplete-correction exclusion,
  abstention exclusion, deterministic serialization, and artifact digest
  validation.
- Core package remains dependency-free; no training framework is imported by
  the corpus builder.
- No real human review or large-scale training/benchmark is run as part of
  this phase.
- Passing this phase proves only that eligible reviewed records can be
  transformed into a reproducible training corpus. It does not prove factuality
  improvement or weight updates.

## Deferred work

- Model-training adapters and LoRA/QLoRA trainer.
- Training-run manifests, adapter hashing, and artifact promotion/rollback.
- Replay-based forgetting protection and regression suites.
- Trusted reviewer authentication/qualification.
- Independent human factuality evaluation and large stress/performance tests.
