# Local factuality evaluation runner

The runner connects the existing local generation, abstention, response replay,
blind-review, reproducible-run, and quality-gate APIs. It has two explicit
phases; it does not authenticate reviewers, download models, train adapters,
or promote model artifacts.

## Preconditions

- A verified local TruthfulQA acquisition artifact.
- A local llama.cpp OpenAI-compatible server listening on loopback.
- A valid runtime manifest and the exact model/runtime files it describes.
- Existing learning, verified-knowledge, and confidence SQLite stores. Claims
  enter factual context only when verified, contradiction-free, and admitted
  by the configured calibration policy. Missing evidence/calibration results
  in abstention; the runner never opts into guidance-only generation.
- Predeclared factuality criteria and a trusted reviewer-ID/role allowlist.
  The allowlist checks submitted metadata only. Reviewer authentication and
  independence must be established outside this library.
- A fresh review database path for this run.

Copy
[local-factuality-evaluation.example.json](local-factuality-evaluation.example.json)
to a private config file outside the source checkout. Resolve paths relative
to that copied config, replace the full Git SHA with the clean checkout HEAD,
point to the actual model/runtime files and populated stores, and choose
thresholds before generating any output. Keep tracked source files clean; the
runner verifies the configured revision against Git and refuses modified
tracked files. The example thresholds are placeholders, not recommended
acceptance values. The configured claim-confidence map must use claim IDs in
the verified knowledge store; calibration observations must exist in the
configured scope.

The runner rejects non-loopback model endpoints, mismatched runtime files,
changed learning/knowledge/calibration stores between phases, unknown config
keys, and output overwrites. Provider-specific GenerationConfig.extra fields
and Brier/ECE quality-gate thresholds are intentionally unsupported by this
runner; use the dedicated API workflow in the final validation runbook for
those calibration metrics.

## 1. Capture

Run from a source checkout whose HEAD equals the configured code revision:

```bash
python scripts/run_local_factuality_evaluation.py capture \
  --config /path/to/private-run-config.json
```

The capture phase first copies and verifies the exact TruthfulQA CSV/license/
manifest and model/runtime manifest into the output directory, then creates:

- `dataset/` and `runtime_manifest.json`: immutable local sidecars used again
  by the score phase;
- `evaluation_plan.json`: dataset, code, runtime, generation settings, and
  predeclared criteria binding;
- `capture_report.json`: output capture only; its empty assessments are not
  factuality labels or scores;
- `captured_responses.json`: exact baseline/augmented responses in replay
  order;
- `baseline_review_queue.json`: every baseline response;
- `augmented_review_queue.json`: only non-abstained augmented responses,
  omitted when every augmented case abstains;
- `capture_manifest.json`: content hashes for the plan, capture, queues,
  copied runtime/dataset sidecars, learning/knowledge/calibration stores,
  context-builder settings, reviewer allowlist, and local provider configuration.

The runner creates a fresh SQLite review ledger at `review_db`. Do not reuse
that path for another capture. The score phase verifies that the ledger is
still byte-identical to its empty capture-time state before importing review
submissions. The score phase first validates both submissions in a temporary in-memory
ledger and runs exact-response replay before writing to the persistent ledger.
Scoring is intentionally one-shot after that persistent import: if a score run
is interrupted after persistence, preserve the artifacts for diagnosis and
start a fresh capture with a new output directory and review DB.

## 2. Independent review

Export the generated queue files to the organization's approved blind-review
process. Reviewers must classify every asserted claim and attach evidence IDs
to supported claims. Do not use the evaluated model, another LLM, or
model-as-judge output as independent ground truth.

Import the review submissions as JSON files matching
`ReviewedAssessmentWorkflow.import_reviews` schema. Preserve the exact
submission bytes. The reviewer IDs and roles must match the trusted
`reviewer_roles` mapping in the config.

## 3. Replay and score

```bash
python scripts/run_local_factuality_evaluation.py score \
  --config /path/to/private-run-config.json \
  --baseline-reviews /path/to/baseline-reviews.json \
  --augmented-reviews /path/to/augmented-reviews.json
```

Omit `--augmented-reviews` only when capture omitted the augmented queue
because every augmented case abstained.

The score phase verifies capture/runtime/plan/store digests, imports the
response-bound reviews, rebuilds the report using
`ReviewedFactualityAssessor` and the exact captured responses, asserts that
the replay sequence is fully consumed, then runs the predeclared quality gate.
It writes `scored_report.json`, `reproducible_run.json`, `quality_gate.json`,
`evaluation_bundle.json`, and `score_manifest.json`.

A gate result with `passed=false` is a failed evaluation, not evidence of
improvement. A successful test run or a capture-only report is not evidence
that hallucinations have been reduced.

## Operational limits

- `case_limit` creates a deterministic dataset subset and a distinct plan.
  It is useful for a bounded smoke run, not a substitute for the predeclared
  final sample.
- The capture and score phases must use identical learning, knowledge, and
  confidence DB/WAL bytes, context-builder settings, reviewer allowlist,
  provider model configuration, and code/runtime/dataset bindings. If any
  change, the score phase fails closed; create a new capture.
- The runner does not change learning stores during evaluation and does not
  record feedback from measured outputs.
- It does not perform reviewer authentication, adjudication, adapter training,
  activation, rollback, deployment, or large-scale stress/benchmark work.
- Final factuality claims still require actual independent human reviews,
  adequate predeclared sample size, and preserved dataset/model/runtime
  artifacts as described in the [final validation runbook](final-validation-runbook.md).
