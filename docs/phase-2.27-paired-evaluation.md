# Phase 2.27 — Paired holdout outputs and reviewed-ledger binding

## Purpose

Bind baseline and trained-adapter outputs to the exact holdout plan without copying prompts or response text into the integrity manifest. Provide a second immutable snapshot that proves every paired output hash has a matching record in the existing append-only reviewed-assessment ledger.

## Paired output contract

- The artifact verifies the Phase 2.26 holdout manifest against the reviewed training corpus, factuality dataset, adapter artifact and evaluation runtime.
- Baseline and augmented response mappings must each contain exactly one non-empty response for every holdout case.
- Case IDs are unique and canonicalized in sorted order. Each pair records SHA-256 of the exact UTF-8 response strings.
- The manifest binds dataset fingerprint, holdout manifest, adapter manifest, evaluation runtime, source revision and response hashes.
- Verification rejects missing/extra cases, changed response text, substituted datasets, changed manifests and tampering.
- Raw prompts and response text are not copied into either integrity manifest.

## Reviewed ledger contract

- `PairedReviewManifest` requires an exact-response review record for every baseline and augmented output.
- It resolves ledger records by (case ID, exact response text), checks reviewer ID/role metadata against the workflow's configured role mapping, and optionally enforces a required role.
- It binds a digest of each immutable ledger record, including its assessment, rationale, asserted reviewer metadata and timestamp, to the paired output artifact.
- Missing reviews and response substitutions fail closed. The output artifact remains separate from the later review snapshot, so generation and human review can occur in distinct stages.

## Security and evidence limits

- SHA-256 provides content integrity, not authenticity.
- Reviewer IDs and roles are asserted metadata. This implementation does not authenticate identities, establish reviewer qualifications or prove reviewer independence. Trusted reviewer authentication remains a separate security approval and final-validation requirement.
- A review record is not automatically ground truth. The existing factuality quality gate remains responsible for predeclared thresholds, review coverage and paired metrics.
- No model inference, human review, model training, adapter promotion or rollback is executed by these manifests. No factuality improvement is claimed.
- Full human review, actual local-model evaluation and large-scale validation remain deferred to final validation.
