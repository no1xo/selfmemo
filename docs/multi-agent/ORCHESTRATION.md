# Orchestration Protocol

## Roles in the execution loop
1. Coordinator discovers eligible tasks and checks dependencies/conflicts.
2. Architect reviews cross-cutting design and shared contracts.
3. A single owner implements one bounded task on an isolated branch.
4. Testing owner runs focused tests and records exact evidence.
5. Reviewer independently checks implementation, tests, risks, and acceptance criteria.
6. Coordinator integrates only after required checks pass and verifies post-merge CI.

## Parallelism
Parallel work is allowed only when tasks have disjoint ownership and no unresolved dependency. Shared interfaces, schemas, migrations, or core persistence changes are serialized behind Architect review. A branch and its files have one active writer.

## Locks and recovery
Use GitHub concurrency controls or a durable lease when an actual scheduler/runtime exists. A lock must identify task, owner/runtime, acquisition time, expiry, and checkpoint. Expired locks may be reclaimed only after verifying that the prior worker has not advanced the branch. Retries must be idempotent.

## Bounded invocation
Each invocation performs one coherent task or bounded continuation. It must checkpoint before yielding for CI, missing permissions, runtime limits, or dependencies. Never create unbounded self-triggering workflows or claim continuous execution from a schedule definition alone.

## Integration
Prefer small PRs. Do not merge failing, cancelled, stale, or missing checks. Reconcile changed base/head commits before merge; never overwrite another contributor's work.
