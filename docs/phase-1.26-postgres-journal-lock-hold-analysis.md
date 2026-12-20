# Phase 1.26 — PostgreSQL journal lock-hold analysis

## Objective

Determine how much PostgreSQL commit-ordered journal contention is caused by
work performed *after* the journal append but before the primary transaction
commits. The singleton clock row remains transactionally locked until commit;
therefore application work later in the same transaction extends the time for
which every competing writer must wait.

This phase is diagnostic. It does not change the production adapter, journal
schema, transaction boundaries, or sequence-allocation algorithm.

## Benchmark model

The existing benchmark invokes the real `upsert_document()` path. The new
`--transaction-hold-ms` parameter inserts a deliberate delay after
`_record_replication_change()` has completed and before the enclosing
transaction context commits.

Example:

```bash
python benchmarks/sql_replication_journal.py \
  --dialect postgresql --workers 1,2,4,8,16 --iterations 200 \
  --warmup 20 --payload-bytes 256 --chunks 1 \
  --transaction-hold-ms 10
```

The report records `post_journal_transaction_hold_ms`. Journal-append timing
stops before the artificial delay; end-to-end write latency and competing
writers' clock UPDATE timing include the resulting lock contention. This
separates journal SQL execution from lock retention caused by the rest of the
transaction.

CI compares 0 ms, 2 ms, and 10 ms post-journal holds across 1, 2, 4, 8, and
16 workers. These are controlled perturbations, not production workload
estimates.

## Correctness invariants

- The clock increment, journal header/chunks, and primary document mutation
  remain in one database transaction.
- A transaction that rolls back must leave neither a journal event nor a
  consumed clock sequence.
- A later successful transaction must receive the next contiguous sequence.
- If writer A obtains the clock lock before writer B, B cannot commit a journal
  event ahead of A while A's transaction remains unresolved.
- No non-transactional sequence, post-commit journal write, or independent
  journal transaction is introduced.

The live SQL integration suite now verifies rollback atomicity on PostgreSQL,
MySQL, and MariaDB. The existing delayed-writer test continues to verify
commit-order sequencing while the first writer holds the clock reservation.

## Acceptance criteria

1. Unit tests reject negative, non-finite, and boolean hold durations.
2. Live SQL integration tests prove that rollback restores the clock watermark
   and leaves no document/journal event; the next committed event uses exactly
   the next sequence.
3. CI produces complete benchmark reports for all configured worker levels
   and all three hold durations.
4. The results distinguish journal append execution time from transaction
   lock-hold time.
5. No production sequence-allocation change is accepted in this phase.

## Interpretation boundary

A rising clock UPDATE latency as artificial hold time increases is evidence
that lock retention contributes to contention. It does not by itself establish
that a proposed alternative is safe or faster in production. Any later
optimization must preserve contiguous committed journal visibility and pass
delayed-commit, rollback, crash/retry, and concurrent-writer correctness tests.
