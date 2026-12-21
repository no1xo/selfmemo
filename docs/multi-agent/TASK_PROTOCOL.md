# Task Protocol

Every task record (normally a GitHub Issue or a PR linked to one) must include:

- **Task ID:** stable and unique across retries.
- **Objective:** one outcome tied to an approved project objective.
- **Owner:** exactly one accountable agent/person.
- **Role:** primary role responsible for execution.
- **Scope:** permitted files/components and explicit non-goals.
- **Dependencies:** required tasks, interfaces, and review decisions.
- **Acceptance criteria:** observable conditions for PASS.
- **Validation:** focused tests, CI workflows, and evidence expected.
- **Risk/rollback:** relevant failure modes and safe recovery.

## Lifecycle
`PROPOSED → READY → IN_PROGRESS → REVIEW → CI_PENDING → ACCEPTED`

Alternative terminal states are `BLOCKED`, `REJECTED`, or `CANCELLED`. Never mark a task ACCEPTED while required evidence is missing.

## Execution
1. Search for an existing issue/PR/task ID before creating a new one.
2. Verify branch head and dependency state.
3. Confirm no active owner is editing the same paths.
4. Implement only the stated scope.
5. Run focused tests and record exact commands/results.
6. Open or update a PR with acceptance evidence and deferred validation.
7. Yield while required CI is pending; resume by re-reading GitHub state.
8. Update durable handoff/roadmap records when project state changes.

## Idempotency
Retries reuse the same task identity and reconcile existing branches, commits, PRs, and artifacts. Never create duplicate records or repeat external side effects merely because an invocation restarted.
