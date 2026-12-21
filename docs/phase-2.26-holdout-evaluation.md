# Phase 2.26 — Leakage-resistant holdout evaluation bindings

## Purpose

Prevent evaluation leakage and make post-training adapter evaluation
reproducible. This phase establishes immutable evaluation inputs; it does
not perform inference, score outputs, promote adapters, or claim factuality
improvement.

## Contract

- A holdout FactualityDataset must be non-empty.
- Every case ID in the holdout is checked against SFT and preference-pair
  case IDs in the reviewed training corpus. Any overlap fails closed.
- The reviewed training dataset digest must match the dataset digest embedded
  in the TrainingArtifactManifest.
- The manifest binds the exact holdout fingerprint, case count and case-ID
  digest; training corpus digest and case-ID digest; adapter manifest digest;
  evaluation runtime manifest digest; full source revision; and canonical
  evaluation configuration.
- Verification can re-check the live dataset, adapter manifest and runtime
  manifest against the immutable plan. Dataset substitution and manifest
  tampering fail closed.
- No prompts, targets, reviewer identities, or local filesystem paths are
  copied into the holdout manifest.

## Validation

Dependency-free tests cover disjointness, round-trip, dataset substitution,
manifest tampering, empty holdout, invalid revision, and non-finite config.

## Explicit non-claims and deferred work

This manifest is an integrity/binding record, not a signature, authenticated
reviewer identity, semantic ground truth, or factuality result. The independent
human review workflow and existing factuality quality gate remain mandatory.
Actual model inference, paired factuality measurement, adapter promotion and
rollback are separate follow-on work. Large-scale and human evaluation remain
deferred to final validation.
