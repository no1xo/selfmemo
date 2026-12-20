# Phase 1.24 — Scalable SQL Replica Bootstrap Design

## Status

Architecture decision record for Phase 1.24. This document defines the consistency protocol before implementation. It is not evidence that the feature is implemented or tested.

## Required guarantees

- Bounded application memory for primary inventory, replica inventory, staging pages, and replay batches.
- Durable progress checkpoints; a crash may cause a batch to be replayed but must not cause it to be skipped.
- Concurrent primary document writes remain permitted during baseline scanning and replay.
- A completed bootstrap is verified against a deterministic expected snapshot.
- Existing per-target SQL lease and replica-side fencing remain mandatory for every replica mutation.
- Delivery remains at-least-once. No cross-database atomic transaction, consensus, or automatic primary promotion is claimed.

## Why the existing outbox is insufficient

The current replication outbox coalesces pending operations by target/document and deletes an entry after acknowledgement. It is a delivery queue, not an immutable change log. It cannot provide the complete history required to reconcile writes that occur while a large baseline is being scanned.

The current inventory methods also materialize complete document and chunk lists in application memory. Adding a LIMIT to those methods alone would not solve the concurrent-write consistency problem.

## Chosen protocol

### 1. Commit-ordered primary change journal

Add a primary-side singleton replication clock row and an append-only change journal. Every primary document mutation supported by the SQL provider—including the replication-engine upsert/delete paths—must, in the same SQL transaction:

1. Lock the singleton clock row with SELECT ... FOR UPDATE.
2. Increment and read its monotonically increasing sequence.
3. Apply the document/chunk mutation.
4. Append an immutable journal event containing that sequence, document ID, operation, and complete upsert payload (or delete tombstone).
5. Persist any existing replication outbox intent in the same transaction when the caller supplied replica targets.

The clock-row lock is held until commit. This serializes sequence allocation with transaction commit order and prevents a transaction with a lower sequence from committing after a higher sequence. PostgreSQL, MySQL, and MariaDB implementations must each be validated with independent connections. A non-transactional database sequence alone is not sufficient for this ordering guarantee.

The journal must not coalesce events. Existing outbox coalescing and acknowledgement semantics remain unchanged.

### 2. Durable bootstrap run and baseline staging

Persist a bootstrap run per primary/replica target with:
- immutable run ID and target backend ID;
- starting journal high-watermark H;
- phase/state;
- keyset cursor for baseline document IDs;
- journal replay cursor;
- orphan-cleanup cursor;
- fencing token/lease ownership metadata needed for safe resumption;
- counters and terminal error state.

At run creation, read H while holding the clock-row lock, then commit. All later committed primary mutations receive sequence greater than H and are retained in the journal while this run is active.

Scan the live primary inventory by deterministic document-ID keyset pages. For each page, stage document rows and their chunks in primary-side bootstrap staging tables and advance the page cursor in the same primary transaction. Stage data is stored in SQL, not accumulated in process memory. A crash before commit leaves both stage rows and cursor unchanged; a crash after commit resumes after the committed cursor.

The baseline is intentionally not treated as a point-in-time database snapshot. It is a bounded scan whose concurrent changes are repaired by replaying the complete journal after H.

### 3. Fenced replica baseline and orphan cleanup

Acquire the existing per-target SQL lease and publish its fencing token to the replica before applying any bootstrap mutation. Hold/renew that lease throughout baseline application, orphan cleanup, journal replay, and verification. If renewal fails, stop before the next mutation batch. Every replica write must use the existing atomic replica-side fencing check.

Apply staged baseline documents to the replica in bounded batches. Then keyset-scan the replica inventory and delete replica-only document IDs absent from the staged primary baseline. Persist each cleanup cursor only after the corresponding replica batch commits. Replaying a batch after a crash is safe because upsert/delete are idempotent.

Normal replication workers cannot apply competing outbox work while this bootstrap owns the target lease. Their pending operations remain durable.

### 4. Ordered journal replay and expected-state maintenance

Replay immutable journal events with sequence greater than H in ascending sequence order and in bounded batches.

For each event:
1. Apply the event to the replica using the held fencing token.
2. Only after the replica transaction succeeds, update the primary-side expected staging state and advance the durable journal checkpoint.

If the process crashes after replica commit but before the primary checkpoint, the event is replayed. The replica operation and staging update must be idempotent. The checkpoint must never be advanced before the replica confirms the mutation.

The staging tables are updated with the same ordered journal events. Therefore, after replay through high-watermark T, the staged inventory represents the primary corpus as of T even though the baseline scan itself observed different rows at different times. Inserts, updates, and deletes after H are all represented by the journal.

### 5. Verified completion at a journal watermark

Capture a committed journal high-watermark T after baseline and orphan cleanup. Replay all events through T, updating both replica and expected staging state. Then compare the replica against the staged expected inventory using bounded keyset pages and deterministic document/chunk fingerprints.

The bootstrap is complete only if the verification finds no missing, orphaned, mismatched, or dangling document/chunk state at watermark T. If verification fails, retain the run and its journal history for repair/resume; do not mark it complete.

Primary writes after T are not part of this verified snapshot. Mutations submitted through the existing replication engine also have durable ordinary outbox intents and are delivered after the bootstrap releases the target lease. The system remains asynchronous and at-least-once.

### 6. Journal retention

Do not delete journal rows required by any active bootstrap. Retention must be computed from the oldest active run's starting watermark. Once no active run requires a journal range, old rows may be pruned transactionally. Completed/failed run metadata and cleanup policy must not allow pruning events needed for a resumable run.

## Important implementation constraints

- All SQL statements must be parameterized; SQL dialect differences must be explicit.
- Bootstrap state, stage rows, journal events, and checkpoints must be durable across process restarts.
- Use keyset pagination, never OFFSET pagination.
- Batch limits must be validated and bounded; ordering must be deterministic.
- A target lease/fencing token must protect baseline upserts, orphan deletes, and journal replay equally.
- A checkpoint is advanced only after the corresponding target-side transaction is confirmed.
- The primary journal clock row is a deliberate serialization point. Measure write contention; do not hide this trade-off.
- Journal payloads must preserve the complete document and chunk state needed for deterministic replay.
- Run IDs, cursors, watermarks, and target IDs must be validated against the owning primary/target.
- A failed or expired worker must be resumable by a new lease owner with a higher fencing token.
- No claim of distributed atomicity: primary journal/checkpoint and replica mutation are separate transactions. At-least-once replay closes the crash window.

## Verification plan

Unit tests must cover:
- concurrent writers receiving commit-ordered, gap-tolerant journal sequence values;
- insert/update/delete during baseline scan, including IDs inserted behind the current keyset cursor;
- crash between replica commit and primary checkpoint, followed by idempotent resume;
- crash during a baseline page and during replica orphan cleanup;
- lease loss and stale fencing-token rejection during every bootstrap phase;
- journal retention with multiple active runs and cleanup after completion;
- final staged-vs-replica verification detecting missing, orphaned, mismatched, and dangling records;
- bounded page/batch behavior and deterministic cursor progression.

Live integration tests must exercise PostgreSQL 17, MySQL 8.4, and MariaDB 11 with separate connections and concurrent writers. Tests must prove the sequence-ordering and restart invariants on each dialect, not merely test SQL syntax.

## Explicit non-goals

- Synchronous replication or cross-database transactions.
- Distributed consensus or automatic primary promotion.
- Transparent replication of writes that bypass the documented primary mutation/replication contract after bootstrap completion.
- Unbounded in-memory inventories or OFFSET pagination.
