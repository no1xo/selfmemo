# Final Validation Backlog

This backlog contains long-running performance and scale validations intentionally excluded from routine pull-request and main-branch CI. Do not run these during ordinary feature development. Run them as a dedicated final validation campaign after functional work is complete and the implementation/configuration is frozen.

## Deferred benchmark suites

| Area | Script / workflow | Required final evidence |
|---|---|---|
| SQL connection pooling | `benchmarks/sql_pool_contention.py` / `sql-pool-contention-benchmark` | Acquisition-wait p50/p95, throughput, saturation behavior, pool-size sweep, no connection leaks |
| Vector outbox | `benchmarks/vector_outbox_drain.py` / `vector-outbox-drain-benchmark` | Drain throughput, queue-age/lag, batch-size sweep, retry behavior, bounded memory |
| SQL replication fanout | `benchmarks/sql_replication_fanout.py` / `sql-replication-fanout-benchmark` | Per-replica throughput/lag, batch-size sweep, failure isolation, idempotent replay |
| SQL journal/replication | `benchmarks/sql_replication_journal.py` and SQL live benchmark steps | PostgreSQL/MySQL/MariaDB contention, transaction hold sensitivity, journal ordering and report parity |
| SQLite exact search | `benchmarks/sqlite_vector_search.py`, `benchmarks/sqlite_topk_heap.py` | Exact ranking parity, p50/p95, peak memory, increasing corpus sizes |
| NumPy cache | `benchmarks/sqlite_numpy_cache.py` | Cold build and warm-query latency, cache memory budget, external-write invalidation, exact top-k parity |
| SQLite batch search | `benchmarks/sqlite_batched_numpy_exact_search.py`, `benchmarks/sqlite_numpy_batch_block_sweep.py` | Batch-vs-single E2E latency, query block-size sweep, exact result parity |
| NumPy top-k alternatives | `benchmarks/numpy_topk_partition.py`, `benchmarks/numpy_batch_topk_vectorization.py`, `benchmarks/numpy_cutoff_tie_selection.py`, `benchmarks/numpy_numeric_tie_rank.py` | Candidate selection latency and allocation cost, adversarial ties, deterministic chunk-ID ordering |
| Search pipeline profiling | `benchmarks/sqlite_batch_search_stage_profile.py`, `benchmarks/numpy_search_stage_profile.py` | Scoring/top-k/SQL hydration/metadata decode breakdown, end-to-end p50/p95 |
| Numerical alternatives | `benchmarks/numpy_prenormalized_cosine.py`, `benchmarks/numpy_float32_exact_search.py`, `benchmarks/numpy_float32_adaptive_refinement.py`, `benchmarks/sqlite_float32_adaptive_refinement.py` | Near-tie/adversarial exactness, score error bounds, end-to-end latency and memory |
| Snapshot probe | `benchmarks/sqlite_snapshot_probe.py` | Snapshot establishment cost under representative database sizes |
| Batch-capable vector adapters | Qdrant, Milvus, and LanceDB batch APIs vs repeated single-query calls | Remote round-trip reduction or local scan reuse, result parity, per-query ordering, p50/p95 and throughput |

## Final campaign protocol

1. Run only on a dedicated benchmark runner/environment; record CPU, RAM, OS, Python, dependency versions, database versions, and storage configuration.
2. Use representative embedding dimensions, corpus sizes, metadata payload sizes, query counts, and concurrency levels. Include warm and cold measurements where applicable.
3. Preserve exactness checks for SQLite/Qdrant/Milvus/LanceDB batch paths: same result IDs, per-query order, scores within documented numeric tolerance, metadata, and empty-result behavior.
4. For approximate indexes, report recall@k against an exact reference and do not promote a configuration without an explicit recall target.
5. Report p50/p95 (and p99 when sample size supports it), throughput, peak memory, cache/index build cost, and first-query overhead. Do not compare isolated kernel timings as if they were end-to-end gains.
6. Validate every JSON artifact against its schema and retain the complete raw report with the commit SHA and environment manifest.
7. Promote an optimization only when representative end-to-end gains are repeatable and no correctness, consistency, or resource-bound regression is introduced.

## Routine CI policy

- Keep focused unit, regression, SQL live-integration, and provider adapter tests in routine CI.
- Keep these long benchmark suites behind `workflow_dispatch`; do not re-enable them on PR or ordinary main pushes.
- Keep explicit job timeouts and concurrency cancellation.
