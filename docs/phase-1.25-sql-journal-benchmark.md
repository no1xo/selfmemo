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

The harness also has a PostgreSQL-only comparison mode:

```bash
python benchmarks/sql_replication_journal.py \\
  --dialect postgresql --clock-mode postgresql-update-returning \\
  --workers 1,2,4,8,16 --iterations 200 --warmup 20 \\
  --payload-bytes 256 --chunks 1
```

This benchmark-only candidate obtains the incremented value with
`UPDATE ... RETURNING sequence_value` instead of issuing the subsequent
`SELECT ... FOR UPDATE`. The UPDATE still acquires the same transactional row
lock, which remains held through commit; this removes a round trip without
changing the serialization point. It is not a production adapter change.
CI runs baseline and candidate against the same PostgreSQL service and checks
that candidate reports contain no clock SELECT samples and retain complete
write/header/chunk sample counts.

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


## Observed statement-level CI run

A statement-instrumented run on 2026-12-20 (commit
`a346a5333ccaef19ae0182e5497eccc3c8c67626`) completed all five worker
levels for PostgreSQL, MySQL, and MariaDB. Each level measured 200 successful
writes after 20 warmup writes, with a 256-byte document payload and one chunk.
The report validator confirmed 200 samples for each of the four instrumented
journal statements at every level, with no write errors.

The clock-row UPDATE timing (milliseconds) was:

| Dialect | Workers | p50 | p95 |
|---|---:|---:|---:|
| PostgreSQL | 1 | 0.139 | 0.180 |
| PostgreSQL | 2 | 0.245 | 6.151 |
| PostgreSQL | 4 | 3.976 | 18.124 |
| PostgreSQL | 8 | 11.465 | 46.622 |
| PostgreSQL | 16 | 27.322 | 232.492 |
| MySQL | 1 | 0.197 | 0.237 |
| MySQL | 2 | 0.210 | 0.293 |
| MySQL | 4 | 0.193 | 0.227 |
| MySQL | 8 | 0.190 | 0.231 |
| MySQL | 16 | 0.191 | 0.228 |
| MariaDB | 1 | 0.177 | 0.208 |
| MariaDB | 2 | 0.207 | 0.260 |
| MariaDB | 4 | 0.197 | 0.254 |
| MariaDB | 8 | 0.185 | 0.243 |
| MariaDB | 16 | 0.181 | 0.227 |

At PostgreSQL 16 workers, the journal header and chunk INSERT p50 values
remained approximately 0.50 ms each, while clock UPDATE p50 reached 27.32 ms
and p95 reached 232.49 ms. This isolates clock-row lock waiting as the
dominant observed concurrency penalty in this run, rather than slow journal
INSERT execution. MySQL and MariaDB did not show the same clock UPDATE
latency escalation.

These are one-run shared-CI observations, not production benchmarks. The
instrumentation adds timing overhead, and throughput varied between runs;
do not compare absolute writes/second across separate CI executions. The
statement-level shape is a diagnostic signal that requires repeat runs on
controlled hardware before making a production design decision.

## Design decision gate

Do not replace the clock with a non-transactional sequence or auto-increment:
allocation order can differ from transaction commit order. The next
investigation should compare PostgreSQL-only candidate implementations in
the benchmark harness, without changing the production adapter, and verify
the existing ordering invariant under a deliberately delayed first writer,
concurrent second writer, rollback, and crash/retry scenarios. A candidate
must reduce measured lock/round-trip cost without allowing a later committed
journal event to overtake an earlier transaction.
