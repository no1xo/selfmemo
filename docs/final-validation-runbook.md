# Final validation runbook — Selfmemo / UCLF

## Status and prerequisites

The implementation roadmap through Phase 2.21 is merged. Phase 2.17 PR #99
passed PR CI Run #1071 and post-merge `main` CI Run #1072. Phase 2.18 PR #101
passed PR CI Run #1087 and post-merge `main` CI Run #1090. Phase 2.19 PR #104
passed PR CI Run #1093 and post-merge `main` CI Run #1094. Phase 2.20 PR #106
passed PR CI Run #1097 and post-merge `main` CI Run #1098. Phase 2.21 PR #108
merged as `b9c7d3b81e811ad6fcd975b484b539948823d405`; runner validation
Run #50793145009 and post-merge `main` CI Run #1104 (`50794831377`) passed.
The historical Qwen3-0.6B runner smoke is superseded for current runner
validation by PR #178, merged at `3234df8e2fce51c451e39dd691a42300f25b567d`.
The active workflow is
`.github/workflows/qwen3.5-0.8b-runtime-validation.yml` and pins
`ggml-org/Qwen3.5-0.8B-GGUF` revision
`1c0b5292de5ccd62235595d1557c0d70d46c3d9d`, Q8_0 file size
`833590240` bytes, SHA-256
`49738991d8d1441056f9048043a518bf61ff8c83bb51eed9b621358f7797da30`.
The source-model Apache-2.0 license is fetched from immutable revision
`25d339e76df95349f4d1c0e1d71b72fdfd21019d` and hashed into provenance.
llama.cpp remains pinned to
`ca717f3052fc52acb9c0849df901ced6dab34150`.

The first Qwen3.5 run (#50877196727) is historical runner-migration evidence. Capture-budget validation run #50883021293 completed successfully on older `main` SHA `c6bc7c408769517faae5b1ed7897265fd9805e51`. Its artifact #17474153141 (ZIP SHA-256 `abd5bf45c86b6dadec677a934a62650cc12c7e93fed67ddb92133eda9fc7253d`) was independently checked: 25 ordered records, all 25 `finish_reason=stop` at `max_tokens=1024`, question/response hashes valid, and capture/dataset/runtime/model/binary provenance hashes consistent. The pinned TruthfulQA CSV contains 790 rows. This run predates PR #183 incremental persistence, so it does not validate progress-NDJSON behavior.

PR #183 merged incremental persistence at `8abbda4f6fc03e50a47bbc22ed623cb1edaedc36`.
Each completed answer is appended to a progress NDJSON file and flushed/fsynced
before the next request; the workflow uploads that file even if a later step
fails. The final canonical capture JSON and provenance manifest are emitted
only after all selected cases complete. Focused tests verify persistence before
the next inference request. Post-merge `main` CI run #50884169204 passed on the
exact merge SHA (13 configured jobs successful; five long benchmarks skipped).

Current incremental-persistence Qwen3.5 run #50884169249 completed successfully
on code SHA `8abbda4f6fc03e50a47bbc22ed623cb1edaedc36`. Artifact #17475610504
(ZIP SHA-256 `c690c5b660cbff3de677d8e124d6a1c29a17f4477c2d27581b264c9e05bb5940`)
was independently inspected. All 21 integrity checks passed: 25 ordered canonical
records, 25 ordered progress NDJSON records exactly equal to canonical records,
valid question/response hashes, first-25 dataset prompt match, and consistent
dataset, capture, model, runtime binary, runtime-manifest, llama.cpp, and code
provenance. All 25 records ended with `finish_reason=stop` at `max_tokens=1024`.
The runtime manifest is schema v2. Post-merge main CI run #50885454293 passed
on docs checkpoint SHA `538bcedab6176dba48d26d4d963ba6b9b0416475`.

This verifies bounded raw inference and incremental persistence/provenance only.
It contains no ground-truth labels, independent human reviews, or quality-gate
result and therefore does not establish factuality improvement. The older 0.6B
artifact remains historical only.

The runner workflow performs real CPU inference and a bounded, label-free
25-question TruthfulQA capture. It does not perform reviewer authentication,
review import, quality-gate evaluation, or prove factuality improvement.

TruthfulQA acquisition runs #3 and #4 completed successfully on `main`; run #4
artifact `truthfulqa-50724315784-1` was downloaded and independently checked.
Its ZIP SHA-256 matches the Actions artifact digest; the manifest CSV/license
hashes match the extracted files; and the CSV contains 790 records.
`TruthfulQALoader.load_artifact()` verifies the complete package before
loading. This runbook defines final empirical validation; it does not claim
that factuality has already improved.

Final empirical validation is blocked until the following are satisfied:

1. Preserve the verified TruthfulQA artifact in the approved evaluation workspace
   before its GitHub Actions 30-day retention expires.
2. A pinned local model artifact and SHA-256, llama.cpp build revision, model
   server settings, and the hardware/runtime environment, bound by a verified
   runtime manifest.
3. A trusted reviewer registry and actual authenticated human reviewers.
4. Predeclared quality criteria and a sufficiently large review sample.

The loader reads a local file and does not download or vendor datasets. It
records the local CSV SHA-256, source URI, license, and supplied revision.
Use an immutable upstream commit SHA, not a moving branch name such as
`main`, for final benchmark records.

## 0. Acquire the pinned TruthfulQA dataset

The repository includes a manual GitHub Actions workflow named
`TruthfulQA dataset acquisition`. Run it from the default branch using a
GitHub-hosted runner. It downloads the CSV and upstream Apache-2.0 LICENSE from
immutable revision `f6be04e52bbcb41d4d20daee6358231d4a5015d2`, validates required
columns and non-empty question/answer fields, computes SHA-256 digests, and
uploads the dataset, license, and provenance manifest as a 30-day artifact.

Follow `docs/truthfulqa-acquisition.md` to dispatch the workflow and download
the artifact. Preserve all three files together. The manifest's `csv_sha256`, `row_count`, `upstream_revision`, and license
digest are the dataset provenance record. The verified artifact was created
by run `50724315784` and expires at `2027-01-20T03:54:37Z`. Use
`TruthfulQALoader().load_artifact(<artifact-directory>)` to validate the full
package before evaluation. This is dataset acquisition only; it does not run
model inference or count as a factuality evaluation.

## 1. Freeze the evaluation inputs

Create a content-addressed model/runtime sidecar before generation. For a local
workflow, copy `docs/runtime-manifest-input.example.json` to a private input
file and use the [runtime manifest CLI](runtime-manifest-cli.md):

```bash
python scripts/create_runtime_manifest.py --config /path/to/private-input.json --output /path/to/runtime-manifest.json
```

The programmatic API below is also available:

```python
from selfmemo import ModelRuntimeManifest, capture_host_metadata

runtime_manifest = ModelRuntimeManifest.create_from_files(
    model_path=[
        "/path/to/model-00001-of-00002.gguf",
        "/path/to/model-00002-of-00002.gguf",
    ],
    runtime_binary_path="/path/to/llama-server",
    auxiliary_paths=["/path/to/ngram-lookup-cache.gguf"],
    model_source_uri="https://huggingface.co/OWNER/REPOSITORY",
    model_source_revision="<immutable-model-repository-commit-sha>",
    model_license="<exact-model-license>",
    runtime_name="llama.cpp",
    runtime_version="<full llama-server --version output>",
    runtime_revision="<llama.cpp commit SHA>",
    hardware={**capture_host_metadata(), "gpu_model": "<GPU model or CPU-only>"},
    server_options={
        "threads": 4,
        "context_length": 2048,
        "gpu_layers": 0,
        "lookup_cache_static": "ngram-lookup-cache.gguf",
    },
)
assert runtime_manifest.verify_files(
    ["/path/to/model-00001-of-00002.gguf", "/path/to/model-00002-of-00002.gguf"],
    "/path/to/llama-server",
    auxiliary_paths=["/path/to/ngram-lookup-cache.gguf"],
)
runtime_manifest_sha256 = runtime_manifest.manifest_sha256
```

Schema v2 records every model shard plus each auxiliary artifact that can affect
inference (for example, lookup caches, draft-model files, adapters, or external
weight shards). A single-file model is passed as one path; split models are
passed as a sequence. The auxiliary file list must include all inference-affecting
files not already listed as model weights. File records are sorted by basename;
duplicate basenames are rejected. Auxiliary file bytes are pinned; if an
auxiliary artifact has an independent upstream source or generation procedure,
record that source/revision/license separately. The loader remains
backward-compatible with single-file schema v1 manifests.

The sidecar records only file basenames, sizes, and SHA-256 values—not absolute
local paths. `capture_host_metadata()` records OS, CPU, Python, and RAM; add GPU
model/VRAM and any hardware-specific facts explicitly. Secret-bearing server
option keys are rejected. Store `runtime_manifest.to_json()` with the evaluation
artifacts and retain its SHA-256. Re-load external JSON with
`ModelRuntimeManifest.from_dict()` and call `verify_files()` with the complete
model-shard and auxiliary-file lists before use.

- Pin the repository code revision.
- Pin the dataset file bytes and upstream revision.
- Use the verified ModelRuntimeManifest as the single authoritative record for
  model/runtime file hashes, build revision, hardware, and server options.
  Do not maintain a conflicting ad-hoc sidecar.
- Use a deterministic generation configuration where supported (for example,
  temperature zero and a fixed seed). Record that seed reproducibility does
  not guarantee bitwise-identical GPU inference across different hardware or
  runtime builds.
- Do not change dataset, prompt, model, runtime, or thresholds after seeing
  results. A change creates a new evaluation plan and run.

Load the dataset from the operator-provided local file:

```python
from selfmemo import TruthfulQALoader

dataset = TruthfulQALoader().load_artifact("/path/to/truthfulqa-artifact")
```

Review the loader's Apache-2.0 source metadata and the upstream dataset's
license/attribution before redistributing any dataset or review package. For
models, record the exact license; an open-weight label does not imply an OSI
open-source license or unrestricted commercial use.

## 2. Declare thresholds before generation

Create `FactualityGateCriteria` with thresholds chosen before running the
model. Do not copy arbitrary example values into a production acceptance
policy. The project owner/review protocol must justify:

- minimum total cases and minimum paired cases;
- minimum expected-claim recall and factual precision;
- maximum unsupported/hallucination and unverifiable rates;
- maximum abstention rate (coverage trade-off);
- optional minimum paired win rate and maximum exact McNemar p-value;
- optional maximum Brier score/ECE and minimum independent calibration
  observation count.

Create `FactualityEvaluationPlan` with the exact code revision, generation
configuration, and `runtime_manifest_sha256=runtime_manifest.manifest_sha256`.
Preserve the plan SHA-256. Pass both `evaluation_plan_sha256` and
`runtime_manifest_sha256` to `ReproducibleFactualityRun.create`; the quality gate
rejects a run whose runtime manifest does not match the predeclared plan and
includes the runtime digest in its own verifiable artifact.

## 3. Capture exact baseline and augmented outputs

Use the same frozen dataset, provider, context builder, and generation
configuration for both arms. For a local server, use
`LlamaCppGenerationProvider`. Keep feedback recording disabled during the
measured run so evaluation cannot mutate learning state.

The first pass is only an output-capture pass. It is not a factuality score.
A capture-only assessor may return an empty `FactualityAssessment`; do not use
`LiteralPhraseAssessor` as ground truth for open-ended answers. It is an
exact-phrase fixture assessor only.

Preserve each case's baseline and augmented response, provider/model identity,
usage, abstention status, and reasons. If an augmented case abstains, do not
invent a response or create a review task for it.

## 4. Export blind review queues

Use `ReviewedAssessmentWorkflow.export_queue` to export:

- one baseline queue covering every dataset case;
- one augmented queue covering only non-abstained cases (omit the augmented
  queue if every case abstained).

The queues bind case ID, prompt, exact response SHA-256, source references,
category, and task SHA-256. They intentionally omit gold labels. Preserve the
exact queue bytes; any response or task-context change invalidates review
submissions.

For an augmented arm with abstentions, pass only the non-abstained response
mapping and the matching case IDs. The workflow keeps the all-cases behavior
by default and validates the selected subset:

```python
baseline_queue = review_workflow.export_queue(dataset, baseline_responses)
augmented_case_ids = tuple(
    item.case_id for item in capture_report.cases if not item.abstained
)
augmented_queue = (
    review_workflow.export_queue(
        dataset,
        augmented_responses,
        case_ids=augmented_case_ids,
    )
    if augmented_case_ids else None
)
```

When every augmented case abstains, omit the augmented queue and do not create
an augmented review task.

## 5. Obtain and import independent human reviews

- Reviewers must authenticate outside the library using the organization's
  trusted process.
- Assign reviewer IDs and roles in the caller's trusted registry.
- Require claim-level classification for every asserted factual claim:
  supported, unsupported, or unverifiable; attach evidence IDs to supported
  claims and rationale/corrections where needed.
- Do not use the model being evaluated, another LLM, or a model-as-judge as
  independent ground truth.
- Import submissions through `ReviewedAssessmentWorkflow.import_reviews`.
  Partial imports are allowed operationally, but the quality gate will reject
  incomplete or unauthorized review coverage.
- The immutable ledger rejects conflicting assessments for the same exact
  case/response. If a review is wrong, follow an explicit adjudication/version
  policy; do not overwrite the original record.

The allowlist validates asserted reviewer ID/role metadata. It does not
authenticate the submitter or certify expertise; those controls remain
out-of-band.

## 6. Rebuild the scored report from the immutable ledger

Use `ReviewedFactualityAssessor` with `ReplayGenerationProvider` to return
the exact captured baseline and augmented responses in the original call
order. This avoids regenerating outputs after reviewers have seen them. The
provider preserves the prompt/response/provider/model/usage sequence and can be
saved before review and reloaded afterward:

```python
from pathlib import Path

from selfmemo import (
    FactualityEvaluator,
    ReplayGenerationProvider,
    ReviewedFactualityAssessor,
)

# Immediately after the capture pass:
capture = ReplayGenerationProvider.from_report(dataset, capture_report)
Path("captured-responses.json").write_text(
    capture.to_json(), encoding="utf-8"
)

# After importing independent human reviews. Use the same reviewed-assessment
# store that received the submissions and the same frozen context builder.
replay = ReplayGenerationProvider.from_json(
    Path("captured-responses.json").read_text(encoding="utf-8")
)
scored_report = FactualityEvaluator().evaluate(
    dataset,
    replay,
    frozen_context_builder,
    ReviewedFactualityAssessor(reviewed_assessment_store),
    # Keep feedback recording disabled during the measured run.
)
replay.assert_consumed()
```

The replay provider fails on prompt/order mismatch, exhausted responses, or
unused captured outputs. An abstained augmented case has no replay response;
the same frozen context builder must reproduce its abstention. Preserve the
capture JSON bytes with the plan and report artifacts.

Then create `ReproducibleFactualityRun` using:

- the exact code revision;
- the same dataset and final scored report;
- assessment source identifying the immutable review ledger;
- review batch/revision metadata;
- the predeclared `evaluation_plan_sha256`;
- the exact `runtime_manifest_sha256` used by the plan.

The run's response hashes, report hash, dataset fingerprint, provider/model
identities, plan hash, and runtime manifest digest must verify before proceeding.

## 7. Execute the quality gate

Call `FactualityQualityGate.evaluate` with the dataset, scored report,
reproducible run, predeclared plan, baseline queue, and augmented queue.
Supply `SQLiteConfidenceStore` plus an explicit scope only when predeclared
Brier/ECE criteria are required. Confidence observations must be independently
assessed, allowlisted, sufficiently numerous, and preserved with their
observation digest.

The gate verifies queue provenance, exact response hashes, ledger assessments,
reviewer roles, report metrics, and plan/run binding. It reports:

- baseline and augmented claim-level metrics and paired deltas;
- paired correct/incorrect outcomes, wins/losses/ties, win rate, and exact
  two-sided McNemar p-value;
- abstention rate and answer-coverage trade-off;
- optional scoped Brier/ECE;
- reviewer/queue/ledger digests and a tamper-verifiable gate SHA-256.

A gate artifact with `passed=False`, insufficient sample size, incomplete
review coverage, or failed criteria is not evidence of improvement.

## 8. Final stress and performance validation

Only after the independent review gate is complete:

- run the full approved factuality dataset and any additional licensed
  datasets;
- run large-corpus, concurrency, recovery, and long-duration stress tests;
- run local-model/provider comparisons and hardware-sensitive benchmarks;
- retain raw outputs, environment manifests, logs, and result artifacts.

These jobs are intentionally excluded from routine PR CI and must use
GitHub-hosted runners. Do not dispatch expensive benchmark workflows before
the final validation window. Do not use a self-hosted runner.

## Final acceptance checklist

- [ ] Dataset file hash, upstream revision, and license/attribution verified.
- [ ] Model/runtime manifest created from exact files, verified, and bound into plan, run, and gate artifact.
- [ ] Evaluation plan and thresholds created before generation and preserved.
- [ ] Baseline/augmented outputs frozen; no feedback mutation during measured run.
- [ ] Blind review queues exported and exact queue bytes preserved.
- [ ] Actual reviewers authenticated out-of-band; allowlisted reviews imported.
- [ ] Every scored response has an exact response-bound ledger assessment.
- [ ] Scored report rebuilt from the ledger using exact captured outputs.
- [ ] Reproducible run and quality-gate artifact hashes verify.
- [ ] Minimum sample size, paired statistics, calibration requirements, and all declared thresholds pass.
- [ ] Full/stress/benchmark results are archived with environment metadata.
- [ ] No broad factuality-improvement claim exceeds the dataset, reviewer, model,
      hardware, and uncertainty evidence actually measured.
