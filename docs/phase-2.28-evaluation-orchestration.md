# Phase 2.28 — Reproducible factuality evaluation orchestration

## Purpose

Join the existing evaluation plan, reproducible run, exact-response review queues and factuality quality gate into one verifiable evaluation bundle. This phase composes existing APIs; it does not introduce a second metric implementation or a new truth-label source.

## Orchestration contract

`FactualityEvaluationBundle.create(...)`:

- Requires a valid `FactualityEvaluationPlan`, `ReproducibleFactualityRun`, matching dataset and exact report.
- Checks that run, plan and dataset agree on dataset fingerprint, code revision, generation configuration and runtime manifest.
- Invokes the existing `FactualityQualityGate.evaluate(...)` with the caller-provided baseline and augmented review queues. The existing gate remains authoritative for exact response-to-ledger binding, reviewer-role allowlist metadata, metric recomputation, abstention accounting, paired statistics and predeclared criteria.
- Stores the dataset, run, plan, runtime, gate-artifact digests and pass/fail outcome in a deterministic bundle manifest.
- Verifies the embedded gate artifact and cross-checks its run, plan, dataset and runtime identities.
- Preserves a failed quality-gate outcome as a valid evaluation result. A valid bundle is not equivalent to a passing gate.

## Optional paired holdout evidence

When paired holdout artifacts are supplied, both the paired output artifact and paired review manifest are required, along with the reviewed training dataset, holdout manifest, training artifact and evaluation runtime. The orchestrator re-verifies those inputs, checks exact response hashes against the reproducible report, and confirms review coverage against the paired artifact.

The current paired-output schema requires a non-empty augmented response for every case. Therefore it is deliberately rejected for reports containing abstentions. Such runs continue through the existing review-backed quality gate, which supports abstention queues and explicitly scores answer coverage. No synthetic empty response is substituted for an abstention.

Paired holdout evidence is optional for the general orchestration path; when omitted, the existing quality gate still requires and verifies its own baseline/augmented review queues.

## Integrity correction

The paired review manifest serializer now deep-copies nested review records. Mutating a serialized payload cannot mutate the in-memory frozen artifact. A regression test covers this aliasing boundary.

## Limits

- The bundle is a content-integrity envelope, not a digital signature or authenticated timestamp.
- Reviewer IDs and roles remain caller-configured metadata; identity, qualification and independence are not authenticated here.
- A passing gate applies only to the supplied dataset, assessments and predeclared criteria. It is not proof of general model superiority.
- This phase runs no model inference, human review, model training or adapter promotion. No hallucination-reduction claim is made.
- Actual human factuality review, local model evaluation and large-scale validation remain deferred to final validation.
