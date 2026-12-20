# Phase 1.25 — SQL journal contention benchmark

## Objective

Measure the throughput and latency cost of the commit-ordered singleton
replication-journal clock before changing its serialization design. The clock
row is intentionally locked until the primary mutation transaction commits;
replacing it with an ordinary sequence or auto-increment would weaken the
commit-order guarantee.

## Harness

Run the benchmark from the repository root against a disposable PostgreSQL,
MySQL, or MariaDB database:

```bash
python benchmarks/sql_replication_journal.py \
  --dialect postgresql --workers 1,2,4,8 --iterations 500 \
  --warmup 25 --payload-bytes 512 --chunks 2
```

Set connection details through
`SELFMEMO_BENCHMARK_HOST`, `SELFMEMO_BENCHMARK_PORT`,
`SELFMEMO_BENCHMARK_DATABASE`, `SELFMEMO_BENCHMARK_USER`, and
`SELFMEMO_BENCHMARK_PASSWORD`. The database credentials are never included
in the report. The default host/ports are localhost, PostgreSQL 5432, MySQL
3306, and MariaDB 3307.

The harness invokes the real `upsert_document` transaction path, including
document/chunk writes and journal append. It reports writes/second,
end-to-end p50/p95/p99/mean latency, and journal-append p50/p95/p99 latency
for each concurrency level. It also reports per-statement p50/p95/p99/count for
the clock-row UPDATE, clock-row SELECT, journal-header INSERT, and journal-chunk
INSERT. The clock UPDATE duration includes database-side row-lock waiting and
is the primary contention signal; the INSERT timings isolate journal persistence
from the lock-acquisition statement. Warmup writes are excluded from measured samples.
The JSON output includes the run ID and payload parameters for reproducibility.

## Data and safety policy

Every measured operation creates a unique document and append-only journal
event. Benchmark rows and journal events are deliberately retained. The
harness does not delete documents, prune journal history, or mutate active
bootstrap retention state. Use a disposable database/schema only.

## Acceptance criteria

- Unit tests validate worker-level parsing and nearest-rank percentile math.
- The harness runs against each supported SQL dialect with no benchmark errors.
- Results are reported rather than compared with fixed CI timing thresholds;
  shared CI runners and service versions are not stable performance baselines.
- Compare concurrency curves and payload sizes before proposing any change to
  journal sequence allocation. Preserve the existing commit-order contract.

## Non-goals

This phase does not alter the replication protocol, journal schema, transaction
isolation, or sequence-allocation algorithm. It does not claim a throughput
target or infer production capacity from a shared CI runner.
