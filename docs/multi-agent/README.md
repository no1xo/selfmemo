# Multi-Agent Engineering Contract

This directory defines how specialized agents contribute to Selfmemo/UCLF without fragmenting architecture or project state.

## Authority
1. `AGENTS.md` defines repository-wide contributor rules.
2. `AI_HANDOFF.md` is authoritative for the live roadmap, project snapshot, approval boundaries, autonomous invocation loop, checkpointing, and CI policy (especially Sections 8–13).
3. This directory defines role boundaries and task/review coordination. It must not duplicate or redefine the live roadmap.

If documents conflict, follow `AI_HANDOFF.md` and report the inconsistency for correction.

## Roles
- [Coordinator](roles/coordinator.md): task selection, dependency ordering, locks, and integration sequence.
- [Architect](roles/architect.md): architecture and shared-contract review.
- [Learning](roles/learning.md): persistent, model-independent learning.
- [Factuality](roles/factuality.md): evidence integrity and hallucination-reduction mechanisms.
- [Retrieval](roles/retrieval.md): retrieval quality, provenance, and source handling.
- [Persistence](roles/persistence.md): durable storage, migrations, and recovery.
- [Testing](roles/testing.md): focused validation and CI evidence.
- [Security](roles/security.md): threat analysis, privacy, and dependency/security review.
- [Reviewer](roles/reviewer.md): independent acceptance review.

A role is a responsibility profile, not proof that a separate model, process, or autonomous runtime is running. One model may temporarily perform multiple roles, but the Reviewer must remain independent of the implementation decision where practical.

## Operating rules
- Every work unit has a stable task ID, one accountable owner, scope, non-goals, dependencies, acceptance criteria, and verification plan.
- Parallelize only independent tasks. Shared API/schema/persistence changes require Architect review before implementation or integration.
- Use separate branches for independent work. Never let multiple workers write the same branch or files concurrently.
- Coordinator sequences integration; Reviewer independently evaluates evidence; required GitHub checks remain merge gates.
- GitHub Issues/PRs and version-controlled artifacts are the durable coordination record. Chat history, hidden model memory, and local workspaces are not authoritative.
- Each invocation is bounded and checkpointed. Yield when blocked or when CI is pending; do not busy-poll indefinitely.

## Current implementation boundary
These Markdown contracts do not execute agents. Real multi-agent operation additionally requires an approved agent runtime, scheduler/dispatch mechanism, least-privilege GitHub access, durable locking/checkpointing, and verified credentials. Do not add a workflow that merely runs tests or echoes text and call it an AI agent runtime. Until those prerequisites are approved and available, use the contract to coordinate work in the currently available environment.
