# Phase 2.25 — Reproducible training and adapter artifact manifest

## Purpose

Bind a trained adapter to the exact reviewed training corpus, base model/runtime
manifest, training configuration, source revision, software versions, and
adapter bytes. The manifest is deterministic and content-addressed.

## Contract

- The reviewed dataset digest and provenance/count metadata are recorded;
  raw prompts, targets, reviewer IDs, and private source contents are not copied.
- The complete schema-v1 base `ModelRuntimeManifest` envelope is embedded and
  its integrity digest is verified on load.
- Training configuration excludes local model/output paths and records target
  modules, LoRA/QLoRA settings, sequence/batch settings, optimizer learning
  rate, epochs, and seed.
- Full 40- or 64-character source revision and exact Python/torch/Transformers/
  PEFT versions are recorded; QLoRA also requires bitsandbytes version.
- Every adapter file is SHA-256 hashed with exact byte length and deterministic
  filename ordering. Extra, missing, renamed, or modified files fail verification.
- JSON writing is atomic and refuses overwrite unless explicitly requested.
- Base model/runtime file verification delegates to the embedded immutable
  model/runtime manifest and requires the caller to supply the local files.

## Non-claims

The manifest is not a digital signature, authenticated provenance, proof that
reviewers are who they claim to be, proof that evidence semantically supports
the examples, or proof of factuality improvement. It does not promote adapters
or modify production model selection. A manifest digest detects accidental or
post-creation modification only when the expected digest is independently
retained.

## Validation

Dependency-free tests cover deterministic round-trip, adapter file-set/hash
integrity, base model/runtime file verification, manifest tampering, and safe
atomic writes. Real model training and large evaluations remain deferred.
