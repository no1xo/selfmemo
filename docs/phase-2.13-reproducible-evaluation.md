# Phase 2.13 — Reproducible end-to-end local factuality evaluation

## Purpose

The existing `FactualityEvaluator` executes baseline and learning-augmented
generation over the same ordered dataset and records per-case responses,
assessments, usage, and metric deltas. This phase adds a deterministic,
machine-readable provenance envelope so a report can be identified and
integrity-checked against the exact evaluation inputs and outputs.

## API

`dataset_fingerprint(dataset)` computes SHA-256 over canonical JSON containing
the dataset name, source provenance, ordered prompts, categories, source
references, and all claim labels. The fingerprint changes when any of these
inputs change.

`ReproducibleFactualityRun.create(dataset, report, ...)` validates that the
report belongs to the exact dataset case order and denominator, recomputes metrics from the recorded per-case assessments and dataset labels, rejects reports
that persisted learning feedback during evaluation, and produces a versioned
manifest containing:

- dataset fingerprint and source/license/revision metadata;
- exact Git code revision;
- generation settings and observed baseline/augmented provider-model identities;
- caller-supplied assessor identity, assessment source, and assessment revision;
- SHA-256 digests of each baseline and augmented response;
- canonical report digest and deterministic run digest.

The JSON envelope includes the full factuality report so the manifest and
response digests can be audited without reconstructing hidden in-memory state.

`run.verify()` recomputes the canonical report digest, validates each exact
baseline/augmented response digest against the included report, checks the
report digest embedded in the manifest, and recomputes the run digest. It returns
`False` on detected tampering.

## Reproducibility contract

- Freeze the dataset, including labels and source revision, before generation.
- Use fixed generation settings and a provider/model identity that can be
  resolved to the same local model artifact and runtime configuration.
- Supply the exact code revision and assessment provenance used for the run.
- Do not record learning feedback during the measured run. Feedback from
  evaluation must remain deferred to a separate operation to avoid contaminating
  subsequent cases or changing the evaluation state.
- Preserve the emitted JSON artifact. Identical inputs, settings, identities,
  code revision, and outputs produce the same manifest and run digest.

## Safety and limitations

- The manifest records assessment provenance asserted by the caller; it does
  not authenticate a reviewer, certify expertise, or prove labels are true.
- A dataset fingerprint proves byte-level identity of the canonicalized
  dataset representation, not source authority or factual correctness.
- Provider/model names alone do not pin a model artifact. The caller must
  preserve the local model file digest, llama.cpp/runtime build, and relevant
  hardware/runtime settings alongside the run when bitwise replay is required.
- A run digest detects changes to the manifest; it is not a digital signature.
- No model-as-judge output is promoted to ground truth.
- No model download, network call, paid service, or new runtime dependency is
  introduced by this manifest layer.
- This phase adds reproducibility metadata and integrity checks; it does not
  claim that learning augmentation improves factuality. Such a claim requires
  independently reviewed outcomes and a predeclared, repeatable evaluation.
