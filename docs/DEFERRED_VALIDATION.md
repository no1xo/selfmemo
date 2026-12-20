# Deferred validation inventory
#
# Policy:
# - Pull requests and ordinary pushes run focused unit, regression and integration checks.
# - Long benchmarks and large-scale stress tests are intentionally manual-only.
# - Run this inventory near release / project validation, not during each development phase.
#
## Deferred performance benchmarks
- SQLite NumPy exact-cache corpus sweep (1k/5k/10k vectors, 384 dimensions).
- SQLite float32 adaptive-refinement end-to-end comparison and adversarial near-tie validation.
- Batched NumPy exact retrieval matrix, query block-size sweep, top-k vectorization and cutoff-tie sweeps.
- Numeric tie-rank isolated and SQLite end-to-end sweeps (multiple corpus sizes and k values).
- SQLite batch retrieval stage profiling and snapshot-probe microbenchmarks.
- SQLite exact / packed-BLOB / Vec1 / HNSW comparison, including HNSW parameter and recall sweep.
- SQLite bounded-heap top-k benchmark.
- Vector outbox drain batching benchmark.
- SQL connection-pool contention benchmark.
- SQL replication fan-out benchmark.

## Deferred scale, stress and resilience validation
- Large-corpus retrieval and memory-pressure tests beyond the quick CI fixture sizes.
- Sustained concurrent read/write and cache-invalidation stress.
- Long-running SQL replication, lease/fencing and repair/replay stress.
- Multi-backend failure/recovery and throughput soak tests.
- Production-shaped workload benchmarks using representative corpus distributions and query batch sizes.
- Real FastEmbed CPU model download and embedding integration test.

## Release validation order
1. Run focused CI and correctness tests for the final code state.
2. Run the deferred performance benchmarks and verify exactness/recall, p50/p95, memory and build/amortization costs.
3. Run scale, concurrency, failure/recovery and soak tests.
4. Record environment, seeds, artifacts and decisions; do not promote benchmark-only algorithms without end-to-end benefit.
