# Phase 2.18 — Content-addressed model/runtime provenance

**Status:** merged via PR #101 (`b63230f2fdeaa6aa16a84543c350f26c85b372ac`). PR CI Run #1087 and post-merge main CI Run #1090 passed.

## Purpose

Provider/model labels alone do not identify the exact model weights or the
runtime that produced an evaluation. This phase adds a standard-library
sidecar manifest and binds its digest into the predeclared evaluation plan,
reproducible run, and final quality-gate artifact.

## Runtime manifest

ModelRuntimeManifest.create_from_files(...) reads the exact model
file and llama.cpp server binary using streaming SHA-256. The manifest records:

- model basename, byte size, SHA-256, source URI, full immutable source revision (40- or 64-character commit SHA),
  and exact license identifier;
- runtime name/version/full revision (40- or 64-character commit SHA), server binary basename, byte size, and SHA-256;
- host platform, OS, architecture, processor, Python version, logical CPU count,
  and RAM where /proc/meminfo is available;
- caller-supplied GPU/hardware facts and server options;
- timezone-aware creation timestamp.

Absolute file paths are deliberately excluded. Secret-bearing keys in hardware metadata and server options are rejected. Source URIs must be HTTP(S) and cannot embed credentials. GPU model/VRAM and runtime-specific settings must be
supplied explicitly; portable host capture cannot infer every accelerator
detail.

verify() checks the schema and canonical manifest digest.
verify_files(model_path, runtime_binary_path) re-hashes both files and checks
their names and sizes against the manifest. from_dict() validates the
serialized envelope and its digest. The digest is an integrity checksum, not a
digital signature, and the manifest does not independently prove that the
asserted source URI, revision, license, runtime revision, or hardware facts are
true. Preserve source and build evidence separately.

## Evaluation binding

FactualityEvaluationPlan.create(..., runtime_manifest_sha256=...) includes
the sidecar digest in the predeclared plan hash.

ReproducibleFactualityRun.create(..., runtime_manifest_sha256=...) includes
the same digest in its run manifest and run hash.

FactualityQualityGate.evaluate(...) rejects a plan/run runtime digest mismatch.
The emitted FactualityGateArtifact also records the digest and includes it in
its integrity hash. The parameter remains optional for backwards compatibility
with non-final legacy evaluations; the final-validation runbook requires it.

## Safety and scope

- No model weights are committed to the repository.
- No network access, paid API, or new third-party dependency is introduced.
- Secret-bearing server option fields are rejected; do not put credentials in
  hardware metadata or other free-form fields.
- The manifest excludes absolute local paths to avoid leaking host filesystem
  details.
- The manifest binds exact files and declared runtime configuration, but it
  cannot prove that inference actually used those files/options. The operator
  must preserve launch logs and ensure the server process was started with the
  declared binary and options.
- No inference, reviewer assessment, benchmark, or factuality-improvement
  claim is performed by this phase.
