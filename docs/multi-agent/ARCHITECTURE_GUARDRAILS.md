# Architecture Guardrails

## Product boundary
Do not introduce objectives beyond persistent model-independent learning and hallucination/fabrication reduction without explicit authorization.

## Learning and factuality invariants
- Every persisted claim or learned item should retain source/provenance and its evidence status.
- Confidence must be calibrated to evidence and scope, not merely model self-reported certainty.
- Contradictions must remain visible and resolvable; do not silently overwrite competing claims.
- Insufficient evidence must permit abstention.
- User corrections and model feedback must not become verified facts without the established review/evidence process.
- Evaluation labels must not leak into training or model prompts in ways that invalidate the evaluation.
- Synthetic labels and model-as-judge outputs are not independent factuality ground truth.

## Technical boundaries
- Preserve provider-neutral interfaces and existing compatibility contracts.
- Preserve local-first behavior and avoid implicit external calls.
- Shared APIs, schemas, migrations, storage formats, and lifecycle semantics require Architect review.
- Do not introduce a dependency until its license, maintenance, security posture, and necessity are assessed.
- Do not add hidden telemetry, remote model calls, paid infrastructure, or private-data transfer without the authorization specified in `AI_HANDOFF.md`.

## Evidence
Tests establish implementation invariants; they do not by themselves establish real-world factuality improvement. Any improvement claim requires a predeclared evaluation plan, reproducible model/runtime artifacts, independent human assessment, and the quality gates defined by the project.
