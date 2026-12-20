# Phase 1.24 — Scalable SQL Replica Bootstrap

## Status

This document describes the implementation contract for Phase 1.24. Code is under active development on the phase branch. Do not interpret the presence of an API or a passing unit test as proof of the complete distributed consistency guarantee; the live PostgreSQL/MySQL/MariaDB CI matrix and failure-injection tests must pass before merge.

## Guarantees

- Keyset-paged primary document and chunk inventory.
- SQL-persisted baseline staging, per-target run state, phase checkpoints, and replay checkpoint.
- Append-only, commit-ordered primary mutation journal retained while active bootstrap runs need it.
- Primary writes may continue during baseline scan and replay.
- Replica baseline, orphan deletion, and replay are protected by the existing per-target lease and replica-side fencing token.
- At-least-once replay: a crash after a replica commit but before primary acknowledgement can repeat the operation without skipping it.
- Final verification at a persisted journal watermark.
- No distributed transaction, consensus, synchronous replication, or automatic primary promotion is claimed.

## Why the existing outbox is insufficient

The ordinary replication outbox is a delivery queue. It coalesces pending operations by target/document and deletes acknowledged rows. It is not a durable change history and cannot reconstruct all mutations that occur during a long baseline scan.

The previous inventory methods also materialized complete document and chunk lists in application memory. Phase 1.24 adds keyset pages and SQL-backed staging instead.

## Commit-ordered journal

Every primary document mutation supported by DBAPIStorageProvider writes its document/chunk changes, journal event, and any ordinary replication outbox intent in the same SQL transaction.

The implementation allocates a journal sequence by updating a singleton transactional clock row after the document mutation and before commit. The row lock is held through commit. A competing writer cannot allocate the next sequence until the prior transaction commits or rolls back. This serializes journal sequence allocation with commit order on PostgreSQL, MySQL, and MariaDB; a non-transactional auto-increment or sequence alone would not provide this guarantee.

Keyset cursors use bytewise ordering on all three SQL dialects so a PostgreSQL primary and MySQL/MariaDB replica traverse mixed-case identifiers in the same order. This does not change the existing MySQL/MariaDB primary-key collation: identifiers that differ only by case may be unrepresentable on a case-insensitive target. Such a collision must fail final staging comparison; bootstrap must not report success.

The journal is append-only:
- one header row per mutation, containing sequence, document ID, operation, and document payload;
- child chunk rows keyed by journal sequence and chunk ID;
- delete events are tombstones with no chunk payload.

The ordinary outbox remains coalescing and retains its existing acknowledgement semantics. Bootstrap replay reads journal headers and bounded chunk pages; it does not need to materialize a document's full chunk collection.

The singleton clock row is an intentional serialization point. Its write-contention cost must be measured under realistic concurrent write loads.

## Bootstrap lifecycle

A run is created under a lock on the journal clock row. Its starting watermark H is captured atomically with run creation. The run stores its target backend, phase, source cursors, replica transfer cursor, replay cursor, verification watermark, and fencing token. A durable target claim prevents two bootstrap runs for the same replica.

### 1. Baseline staging

The primary inventory is scanned using deterministic keyset pages:
- documents ordered by document ID;
- chunks ordered by chunk ID.

Each page's SQL staging writes and source cursor update commit in one primary transaction. Document and chunk scans are independent. The baseline is not claimed to be a point-in-time snapshot: any mutation committed after H is represented in the journal and replayed after the baseline scan.

### 2. Fenced replica staging and application

The worker acquires the existing per-target SQL lease, publishes the fencing token to the replica, and persists that token in the primary run.

Document and chunk staging pages are copied to replica-side SQL staging tables. The primary replica-transfer cursor advances only after the target-side page transaction succeeds. If the worker crashes between target commit and primary checkpoint, the same page is safely replayed.

After all staged chunks are present, documents are finalized one at a time. The replica transaction replaces each document and copies its chunks from target staging using SQL, avoiding an unbounded Python list of all chunks for a document.

The worker keyset-scans the replica's document inventory and deletes any document absent from the replica's expected staging set. Every target-side staging, finalization, and delete operation checks the fencing token atomically.

### 3. Ordered journal replay

After baseline and orphan cleanup, the worker captures and persists a committed high-watermark T. Only events in (H, T] are replayed.

For an upsert:
1. Begin a fenced target-side document stage and clear its previous staged chunks.
2. Read journal chunks in bounded keyset pages and stage them on the replica.
3. Finalize the document from target staging.
4. Atomically update primary expected staging and the primary replay checkpoint.

For a delete, the target document and its staged state are removed under the fence, then the primary expected state and replay checkpoint are updated.

If the process crashes after target commit but before primary checkpoint, the event is replayed. Target operations are idempotent. The primary expected-state update and replay cursor are committed in the same transaction. Journal sequences must be contiguous from the run's starting watermark; a gap is treated as a consistency error, not skipped.

### 4. Verification and completion

At T, the worker:
1. Compares primary expected document and chunk staging against replica expected staging using bounded keyset pages.
2. Runs SQL-native anti-join and exact-payload checks on the replica, comparing target staging against live documents/chunks and detecting missing, orphaned, mismatched, and dangling rows.
3. Completes the run only when both checks are consistent and the replay cursor has reached T.

The completion transaction validates the persisted verification watermark and the current fencing token. Writes committed after T are outside this verified snapshot. Writes submitted through the ordinary replication engine remain in the durable outbox and can be delivered after the bootstrap releases its target lease.

## Crash recovery and retention

- A crash leaves the run active with durable cursors and staging rows. A later worker can acquire a newer lease/fencing token and resume the same run.
- A target page may be replayed if the target commit succeeded but the primary cursor did not; target staging operations are idempotent.
- A journal event may be replayed if target finalization succeeded but the primary journal checkpoint did not.
- Journal pruning is capped at the minimum replay cursor of active runs. If no run is active, the caller may prune through a requested sequence. Journal child chunk rows are pruned with their header rows.
- Explicitly failed runs release their target claim and are not automatically resumable. Process interruption does not mark a run failed.

## Verification plan

Unit tests cover journal atomicity, payload preservation, keyset cursors, bootstrap state transitions, replay idempotency, retention, target-side fencing, orphan cleanup, and SQL-native drift detection.

Live integration tests must validate PostgreSQL 17, MySQL 8.4, and MariaDB 11 with separate connections. The end-to-end PostgreSQL-primary/MySQL-replica test injects a primary write during bootstrap and verifies journal replay, orphan cleanup, final convergence, and outbox replay. CI must pass on Python 3.10–3.13, SQL live integration, vector integration, FastEmbed, and license audits before merge.

## Explicit non-goals and limits

- No cross-database atomic transaction or consensus.
- No automatic primary promotion.
- No guarantee for direct writes that bypass the documented primary mutation API and ordinary replication outbox after the captured watermark T.
- A single document row's text and metadata must still be materialized as one record; chunk collections are transferred and replayed in bounded pages.
- The journal clock row serializes sequence allocation and may become a write-throughput bottleneck; this must be benchmarked rather than hidden.
