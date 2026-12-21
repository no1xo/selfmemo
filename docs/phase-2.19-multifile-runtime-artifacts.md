# Phase 2.19 — Multi-file model and auxiliary artifact provenance

**Status:** merged via PR #104 (`24f2041a0c803ded17dfc61ecd94d3e988e13ad2`). PR CI Run #1093 and post-merge main CI Run #1094 passed.

## Purpose

A model name or one GGUF file hash does not identify a complete inference
configuration when weights are split across shards or generation depends on
additional files. Phase 2.19 extends the runtime manifest so the content
identity covers all model shards and every declared auxiliary artifact.

## Schema v2

New manifests use schema version 2. The model record contains:

- the primary file's existing filename, size, and SHA-256 fields for convenient
  single-file compatibility;
- a sorted, complete list of model weight files with basename, byte size, and
  SHA-256 for each;
- aggregate byte count and a digest over the canonical file list;
- the immutable model source URI/revision and exact license identifier.

The top-level auxiliary artifact list records files that affect inference but
are not model weight shards, such as PLE/lookup caches, draft-model weights,
adapters, or other runtime-loaded assets. Its list, total byte count, and
canonical digest are also bound into the manifest hash. Auxiliary file bytes
are pinned here; when an auxiliary artifact has an independent upstream source
or generation procedure, record that source/revision/license separately.

The API accepts one model path or a sequence of model paths:

- Single file: pass one path.
- Split GGUF: pass every shard in model_path.
- Additional runtime inputs: pass every relevant file in auxiliary_paths.

Files are sorted by basename for deterministic manifests. Duplicate basenames
across model and auxiliary files are rejected because absolute paths are not
stored and the files must remain unambiguous. The exact model and auxiliary
file lists must be supplied again to verify_files().

Schema v1 single-file manifests remain readable and verifiable. New manifests
are emitted as schema v2.

## Integrity properties

- Every file is hashed with streaming SHA-256.
- File identity metadata is checked before and after hashing; mutation during
  hashing fails closed.
- verify_files() re-hashes all model shards, auxiliary artifacts, and the
  runtime binary and compares exact sorted records.
- Imported manifests reject unexpected fields, unsafe filenames, malformed
  digests, unpinned source/runtime revisions, credentialed or query-bearing
  source URLs, local paths, and secret-bearing metadata.
- The manifest digest binds all model, auxiliary, runtime, hardware, and server
  option metadata.

The manifest remains an integrity record, not a digital signature. It cannot
prove that the runtime process actually loaded every declared file or used the
declared settings; preserve launch logs and source/build evidence.

## Validation scope

Focused tests cover single-file and split-model manifests, auxiliary file
tampering, shard ordering, duplicate basenames, schema v1 compatibility,
schema v2 integrity, and imported-manifest tampering. No model weights are
committed, no inference or benchmark is run, and no factuality-improvement
claim is made.
