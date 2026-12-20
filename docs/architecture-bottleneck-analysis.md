# Architecture bottleneck analysis

This document records code-backed bottleneck candidates and the order in which
they should be measured. A structural cost is not automatically a production
bottleneck; workload measurements are required before changing defaults.

## Confirmed from implementation

| Area | Current behavior | Scaling risk | Evidence / response |
|---|---|---|---|
| PostgreSQL replication journal | Every primary mutation updates one clock row inside the same transaction as the mutation and journal append. | The clock row serializes writers; work after the clock update extends lock retention until commit. | Phase 1.25/1.26 contention benchmark. Keep commit-order correctness; do not move journal writes after commit. |
| Hybrid retrieval | Lexical search completes before semantic embedding and vector search begin. | Query latency is approximately lexical time plus embedding/vector time rather than their maximum. | Phase 1.27 adds opt-in two-branch concurrency for thread-safe adapters. Sequential remains the default. |
| SQLite vector store | Reads every vector in the selected embedding space, JSON-decodes each vector, computes cosine similarity in Python, then sorts all candidates. | O(N*d + N log N) query work and allocation; suitable for small/local corpora, not large-scale ANN. | README already states the scale boundary. Use an ANN VectorStore adapter for large corpora; benchmark corpus-size crossover before adding complexity to core. |
| Vector outbox reconciliation | Reads a bounded page, then embeds and upserts each document serially. | Repeated model invocation overhead and low accelerator utilization can dominate backlog drain. | Candidate for a bounded batch embed stage; preserve document-level replacement, per-item revision acknowledgement, and delete ordering. Not optimized yet. |
| SQL replication reconciliation | Applies items serially per target and renews the lease before each item. | Per-item round trips can limit replica catch-up throughput. | Measure target apply latency, lease renewal overhead, batch size, and lag before introducing batch apply semantics. |
| SQL connection pool | Bounded pool; default maximum size is five connections. | Pool acquisition wait can become the bottleneck before the database itself. | Phase 1.31 exposes capacity-blocked wait count/total/max and acquisition timeouts through pool stats; correlate with DB-side saturation before tuning. |

## Phase 1.27 change

`RAGEngine.search_hybrid(..., parallel=True)` runs the lexical branch and the
semantic branch concurrently using a query-scoped executor with exactly two
workers. The semantic branch includes embedding generation followed by vector
search. The default remains sequential.

The opt-in contract requires all participating providers to support concurrent
calls. A SQLite DB-API connection created on the caller thread is not safe to
use from a worker thread; therefore callers must not enable parallel mode for
thread-affine adapters unless those adapters provide their own safe connection
management.

## Phase 1.28 change

Vector outbox reconciliation can opt into bounded batching with
reconcile_pending(batch_size=N). Adjacent upsert intents are embedded together
and submitted through one vector-store upsert call. The default batch size is
one, preserving isolated retries. Delete tombstones flush the current batch and
act as ordering barriers; later upserts are never moved ahead of a delete.
A failed batch leaves every member pending, and each successful member is
removed only through its own revision-checked acknowledgement. This preserves
at-least-once replay; it does not provide cross-document atomicity in remote
vector databases. Applications should increase batch size only after validating
their adapter's batch and retry behavior under the target workload.

## Phase 1.29 change

SQLite and SQL-adapter outbox reconciliation now claim rows atomically using a database-clock
lease. Each claim batch receives a unique owner identifier, even when a
long-lived worker requests successive batches. Each row claim increments a
durable per-row fencing token. A competing worker cannot claim an unexpired
row; after expiry, a new worker receives a higher token. Claim renewal, failure
accounting, and acknowledgement all compare the claim owner, token, and outbox
revision. A stale worker therefore cannot
acknowledge or fail a row after another worker has reclaimed it. New document
revisions clear the old claim as part of the same outbox upsert transaction.

The fencing boundary is deliberately explicit: the generic VectorStore port
does not expose conditional writes or a fencing-token parameter. Therefore a
worker paused after its final lease check can still issue a late remote vector
write after lease expiry. Local fencing prevents stale acknowledgement, but it
cannot make that external side effect impossible. Delivery remains at-least-once;
periodic consistency audit/repair and replay are required for eventual repair.
Strict remote stale-writer exclusion requires backend-specific conditional-write
support or a versioned-vector activation protocol and is not claimed here.

SQLite claims coordinate processes sharing one SQLite database file on a
filesystem with working SQLite locking. PostgreSQL, MySQL, and MariaDB claims
use transactional row locks and database server time. SQL claims currently use
blocking row locks rather than SKIP LOCKED for compatibility across supported
server versions, so claim acquisition can serialize under high worker counts.
SQLite claims are not a distributed lease service for arbitrary network
filesystems. Lease duration must exceed expected embedding and vector-store
operation latency; workers renew immediately before remote side effects. If an
operation outlives the lease, its acknowledgement is rejected and the row
becomes eligible for another worker.

## Measurement priorities

1. **Retrieval latency decomposition:** record lexical, embedding, vector, and
   fusion p50/p95/p99 separately at fixed corpus sizes and candidate limits.
   Compare sequential and parallel modes with identical data and relevance
   output. Include CPU-bound local embedding and I/O-bound remote adapters as
   separate workload classes.
2. **Vector index crossover:** compare SQLite exact scan with ANN adapters at
   increasing vector counts, dimensions, and recall@k. Include build time,
   memory, update/delete cost, and query p95; do not compare latency without
   recall parity.
3. **Outbox drain throughput:** vary pending documents, chunks per document,
   embedding batch size, provider latency, and vector-store latency. Track
   backlog age, successful items/sec, retries, and peak memory.
4. **Replication catch-up:** vary event payload size, target latency, batch
   size, and concurrent primary writes. Track replication lag and bootstrap
   interference; retain fencing and idempotent replay.
5. **SQL pool saturation:** measure connection acquisition wait separately
   from query execution and lock wait. Correlate pool size with DB CPU, active
   sessions, and lock contention.

## Optimization guardrails

- Preserve primary mutation plus journal append atomicity and committed
  sequence order.
- Preserve at-least-once/idempotent delivery and revision-checked acknowledgments.
- Keep bounded memory and explicit batch limits.
- Never compare raw lexical and vector scores; retain rank-based RRF unless a
  calibrated scoring model is evaluated against relevance judgments.
- Require paired benchmark runs and correctness tests before changing defaults.
- Do not infer production capacity from shared GitHub runner measurements.


## Phase 1.30 measurement harness

`benchmarks/vector_outbox_drain.py` measures the real SQLite outbox claim and
`RAGEngine.reconcile_pending` orchestration path with deterministic synthetic
embedding and vector adapters. It varies document count, chunks per document,
batch size, chunk payload size, and injected adapter latency. Reports include
documents/sec, vectors/sec, embedding/upsert call counts, reconciliation
outcomes, and Python-traced peak allocation. Corpus/outbox population is
outside the timed interval.

The benchmark deliberately does not claim to represent a specific remote
vector database or model runtime. `tracemalloc` excludes native allocations
and process RSS. The CI matrix compares batch sizes 1, 4, 16, and 64 with a
fixed synthetic corpus. These results characterize orchestration overhead and
batch call reduction; real provider/backend measurements remain necessary
before changing production defaults.


### Bounded reconciliation page follow-up

The initial benchmark confirmed that claim payload memory scales with the number
of rows claimed at once. `RAGEngine.reconcile_pending` now claims and processes
pages controlled by `claim_page_size` (default 32), while `batch_size` controls vector upsert grouping and `limit` remains the maximum
number of intents attempted in one invocation. Successful pages are completed
before the next page is claimed, reducing simultaneously resident outbox
payloads from O(limit) documents to O(claim_page_size + batch_size) documents. The effective page size is rounded up to a multiple of the vector batch size to avoid extra partial batches.

A page that records a failed operation or superseded acknowledgement is fully
processed, then the invocation stops. This is intentional: failed intents may
become immediately eligible again, so fetching another page in the same call
could reclaim and retry the same poison item repeatedly. A later invocation
performs the retry. Deletes remain ordering barriers within each claimed page.
The memory bound is document-count based, not chunk/byte based; one unusually
large document remains indivisible to preserve vector-store replacement
semantics.


## Phase 1.31 — SQL pool acquisition telemetry

DBAPIConnectionPool.stats retains its instantaneous gauges (max_size, created,
idle, leased, closed) and adds cumulative acquisition contention counters:
acquire_wait_count, acquire_wait_seconds_total,
acquire_wait_seconds_max, and acquire_timeouts.

Wait duration measures time blocked because all pool capacity is unavailable:
connections may be leased or reserved by another thread creating a connection.
Consequently, a waiter can include another thread's factory duration; the
metric does not separately measure factory time. It excludes SQL execution and
database lock waits. Immediate acquisitions do not increment wait
counters. Timeout attempts are included in wait_count and separately counted
in acquire_timeouts. Counters are process-local and cumulative for the lifetime
of the pool; they are not reset automatically and are not a substitute for
per-operation histograms or database-side telemetry.

Interpretation: sustained wait time with all connections leased indicates
application-side pool saturation; low pool wait with slow statements points
elsewhere (database execution, lock contention, network, or provider latency).
Do not raise max_size solely to reduce wait counters: correlate with database
connection limits, active sessions, CPU, lock waits, and query latency first.


## Phase 1.32 — SQL pool contention benchmark

`benchmarks/sql_pool_contention.py` exercises the production
`DBAPIConnectionPool` implementation using synthetic DB-API connection
objects. It varies worker concurrency and pool size, injects a controlled
connection-factory delay and lease hold, and reports successful requests,
timeouts, throughput, end-to-end request latency percentiles, connection
creation count, and the Phase 1.31 acquisition-wait counters.

The CI matrix uses 16 workers, a fixed 320 lease attempts per run, and pool
sizes 1, 2, 4, and 8. The report validates that the pool never exceeds its
configured connection bound, all leases are returned, no acquisition times
out, and contended configurations record capacity wait.

This is a pool-mechanics benchmark, not a database benchmark: synthetic
connections execute no SQL. It cannot identify an optimal production pool
size or predict PostgreSQL/MySQL/MariaDB throughput. Production sizing must
use the same workload against the target database while collecting database
connection counts, query latency, lock waits, CPU, and pool wait telemetry.

## Phase 1.33 — bounded parallel SQL replica reconciliation

The replication worker previously processed replica target groups sequentially. Phase 1.33 adds opt-in `parallel_targets=True` with a bounded `max_target_workers` setting (1–32). Target groups are independent because each has its own durable primary-side lease and replica-side fencing group. Within each target, journal events remain strictly sequential: no parallel writes are issued to one replica, preserving per-target event order and revision-checked acknowledgement behavior.

Parallel mode requires the primary provider and every selected replica provider to support concurrent calls. It is disabled by default for compatibility with custom or thread-affine providers. The worker pool is scoped to one reconciliation invocation and its size is capped by the number of target groups.

The synthetic benchmark `benchmarks/sql_replication_fanout.py` exercises the real `SQLReplicationEngine` orchestration with thread-safe deterministic providers. It varies target count and injects per-apply latency, then verifies that all expected outbox operations were applied and acknowledged. CI compares sequential and parallel elapsed time for 1, 2, 4, and 8 targets. These results are not a real SQL/network performance forecast; they isolate target-level fan-out behavior. With one target there is no fan-out gain. Actual benefit depends on target count, provider concurrency safety, SQL pool headroom, and replica-side latency.

Correctness guardrails: target-level leases and fencing remain unchanged; operations within one target are never reordered; outbox acknowledgements remain revision-checked; the default execution path remains sequential.

## Phase 1.34 — bounded transactional SQL replication batching

The per-item replication path opened one replica transaction per event, repeatedly acquired/locked the replica fencing row, and opened one primary transaction for each revision-checked acknowledgement. Phase 1.34 adds opt-in `batch_size` (1–256, default 1) for DB-API SQL providers.

For each target batch, the replica provider validates all mutation payloads before opening a transaction, locks and checks the target fencing row once, then applies document upserts/deletes sequentially in one all-or-nothing transaction. The primary uses a bounded tuple-key delete to acknowledge matching `(id, revision)` rows in one transaction. No operations within a target are parallelized or reordered. Different targets may still use Phase 1.33 bounded fan-out.

If replica batch apply fails, the worker falls back to ordered single-item apply/ack so one malformed or poison event does not block valid events. If the replica batch commits but primary batch acknowledgement fails ambiguously, the worker retries only the acknowledgements individually; it does not reapply the committed batch in that branch. If batch apply itself has an ambiguous commit outcome, idempotent single-item replay is safe. Delivery remains at-least-once, not exactly-once.

Custom providers with neither batch method retain the sequential fallback. A provider exposing only one half of the batch contract is rejected. Custom implementations must guarantee atomic all-or-nothing batch application, ordered mutation processing, and idempotent upsert/delete behavior. Batch mode is opt-in; no default is changed.

`benchmarks/sql_replication_batching.py` measures live PostgreSQL-primary to MySQL/MariaDB-replica reconciliation with batch sizes 1, 4, 16, and 64. The timed interval includes fencing, replica apply, and primary acknowledgements; primary document/outbox creation is excluded. CI validates exact outbox drainage and publishes measured throughput without asserting a fixed speedup. This avoids treating shared CI hardware as a production capacity oracle.

## Phase 1.35 — SQLite exact vector search versus HNSW benchmark

Code inspection confirms the current SQLite vector path is O(N·D) per query and performs JSON decoding plus Python cosine arithmetic for every row in the selected embedding space. This phase adds a benchmark, not a production ANN backend.

`benchmarks/sqlite_vector_search.py` uses normalized deterministic vectors and compares the existing `SQLiteVectorStore.search_vectors()` exact results against HNSW (`hnswlib`, Apache-2.0). Exact top-k is the ground truth. It measures SQLite write/build time and storage, exact p50/p95/p99 query latency, HNSW build time and serialized index size, ANN p50/p95/p99, and recall@k across `ef_search` values. CI corpus sizes are 1k, 5k, and 10k vectors at 384 dimensions.

HNSW is a graph index with a speed/recall tradeoff controlled by search breadth. It is a strong scaling candidate, but it has memory costs and update concurrency constraints: the hnswlib API documents that `add_items` is not thread-safe with `knn_query`, so a future adapter must serialize mutation/query or use a safe snapshot strategy. Reference: [hnswlib API and thread-safety notes](https://github.com/nmslib/hnswlib/blob/master/README.md). HNSW indexes are not transactionally committed with the SQLite metadata/vector rows; crash recovery must rebuild or replay the index from durable SQLite state before it can be trusted.

SQLite's official Vec1 extension is another candidate: it supports exact flat mode and IVFADC/OPQ ANN, with ANN requiring a trained model; its manual recommends exact search for relatively small sets (roughly below 5k vectors). The extension's build/distribution and lifecycle costs will be compared before selecting it over HNSW. `sqlite-vec` remains pre-v1 and is not selected as a production dependency. Vec1's manual also states that flat mode stores vectors in packed BLOB arrays and can make exhaustive scans more than twice as fast than its row-oriented mode. References: [Vec1 user manual](https://www.sqlite.org/vec1doc.html), [Vec1 reference](https://www.sqlite.org/vec1ref.html).

Acceptance for this phase is benchmark correctness, exact recall ground-truth integrity, useful latency/recall/index-size measurements, and CI stability. No production search semantics change in this phase.

The first HNSW run exposed a quality constraint: at 10k vectors and 384 dimensions, the initial `(M=16, ef_construction=200, ef_search=128)` configuration achieved only 0.55 recall@10 despite sub-millisecond latency. Therefore the benchmark now sweeps `(M=16, ef_construction=200)` and `(M=32, ef_construction=400)` over `ef_search=64,128,256,512,1024`. The production decision gate is not latency alone: recall must be measured against exact top-k at the intended corpus size and representative embedding distribution. A fast low-recall index is not an acceptable replacement.

A second exact-search candidate is included: cache the selected embedding-space vectors in a NumPy float64 matrix, precompute vector norms, compute query cosine scores with native matrix multiplication, and select top-k using `argpartition` followed by deterministic tie ordering. This keeps exact recall while removing per-vector Python cosine loops. The benchmark reports matrix build cost, memory, p50/p95/p99, exact recall, and the number of queries required to amortize the cache build. A production implementation would need atomic cache invalidation/rebuild on `upsert_vectors` and `delete_document`, per-space bounded memory, and safe concurrent readers/writers. This may be a lower-risk exact-search optimization than introducing ANN.


## Phase 1.36 — bounded-heap exact SQLite top-k

The exact SQLite search path now streams rows from the SQLite cursor and uses
`heapq.nsmallest(k, ...)` to retain only the best k scored candidates. Ranking
semantics are unchanged: cosine score descending, then `chunk_id` ascending.
The scan remains exact and still performs O(N·D) cosine work, but candidate
selection changes from a full O(N log N) sort with O(N) ranked-row allocation
to O(N log k) selection with O(k) retained candidates. Streaming the cursor
also avoids materializing the complete SQLite result set with `fetchall()`.

The benchmark `benchmarks/sqlite_topk_heap.py` compares the former full-sort
algorithm with the production bounded-heap path on identical persisted vectors.
It verifies exact ordered top-k equality for every query and reports p50/p95/p99
latency plus Python-traced peak allocation. The scan is not ANN: no candidates
are skipped, and recall remains exact. The change does not reduce the O(N·D)
vector decoding and cosine-computation cost.


## Phase 1.37 — packed SQLite vectors and Vec1 exact-flat benchmark

This phase extends the benchmark-only evaluation; it does not change the
production SQLiteVectorStore schema, dependencies, or search semantics.

The benchmark now compares:
- Existing JSON-row SQLite exact search.
- The existing cached NumPy exact path, including cache construction and
  query-count break-even.
- A SQLite table storing vectors as packed float32 BLOBs, followed by a
  float64 NumPy cache build. This measures compact durable representation and
  extraction cost separately from cached query latency.
- SQLite's official Vec1 extension in exact flat mode with cosine distance,
  including insert, rebuild, query latency, storage, and exact top-k parity.
- HNSW ANN, with recall@k measured against the SQLite exact baseline.

Vec1's official documentation describes a flat exact mode that packs vectors
into large BLOBs and can be more than twice as fast as its row-oriented mode;
this is a vendor-documented claim, not a result for this project. Vec1 also
requires compiling a loadable extension from the SQLite source tree; it is not
part of Python's standard sqlite3 distribution and is not bundled as a
selfmemo runtime dependency. The CI benchmark builds the official extension
from the SQLite repository and loads it only in the benchmark process.

The Vec1 benchmark uses `index:"flat"` and `distance:"cos"`, so it measures
exact cosine nearest-neighbor behavior rather than trained IVFADC/OPQ ANN.
The optional extension path can also be supplied locally with
`SELFMEMO_VEC1_EXTENSION` or `--vec1-extension`. When no path is supplied,
the report marks Vec1 as unavailable; CI requires it to be available and to
match all exact top-k results.

Packed BLOB persistence is not yet a production migration proposal. A
production implementation would need a versioned schema migration, dual-read
or rebuild strategy, transactional upsert/delete consistency, and rollback
behavior. A cached NumPy matrix would additionally need bounded memory,
invalidation on every mutation, and safe snapshot semantics for concurrent
readers and writers. No production path or default is changed until these
costs and the workload-specific break-even are measured.

References:
- SQLite Vec1 overview and build instructions:
  https://www.sqlite.org/vec1.html
- SQLite Vec1 exact flat mode and configuration:
  https://www.sqlite.org/vec1doc.html
- SQLite Vec1 binary vector format and query interface:
  https://www.sqlite.org/vec1ref.html


## Phase 1.38 — bounded, opt-in NumPy exact-search cache

The Phase 1.37 synthetic benchmark found that cached NumPy exact search
substantially reduced query latency relative to repeatedly decoding JSON and
computing cosine in Python. Vec1 exact-flat was more compact on disk in that
benchmark but did not beat the NumPy cache's warm-query latency. Neither
result alone justifies a default runtime dependency or ANN migration.

The SQLite adapter now accepts `numpy_cache_max_bytes` (default `0`).
A positive value enables a lazy per-embedding-space float64 matrix cache and
requires the optional `vector-numpy` extra. The cache:
- Retains only matrix, norm, and fixed-width chunk-ID NumPy arrays.
- Enforces one aggregate byte budget across embedding spaces with LRU eviction.
- Keeps exact cosine scoring and deterministic score-descending,
  chunk-ID-ascending top-k ordering.
- Loads document IDs, text, and metadata only for the selected top-k rows.
- Invalidates after successful local upserts/deletes.
- Checks SQLite `PRAGMA data_version` around read-snapshot establishment so
  commits from other connections invalidate cached snapshots. Search and
  selected-row materialization occur in one SQLite read transaction.
- Falls back to the original dependency-free exact scan when a space exceeds
  the configured cache budget. The default zero budget leaves the old path
  unchanged.

The budget accounts for retained NumPy array bytes, not Python interpreter,
SQLite page-cache, or temporary allocator overhead. A float64 matrix uses
approximately 8 bytes per vector dimension, plus norms and chunk IDs. Operators
must choose a budget appropriate to their process memory limit. This cache is
per adapter instance and is not shared across processes; external commits are
detected independently by each instance. The SQLite connection remains
thread-affine under Python's default sqlite3 behavior.

CI tests exact top-k parity, tie ordering, local mutation invalidation,
external-connection invalidation, and memory-budget fallback. The benchmark
reports cold first-query cost, warm p50/p95/p99, baseline JSON exact latency,
post-external-write rebuild cost, and retained cache bytes for 1k/5k/10k
synthetic vectors at 384 dimensions. These results must be interpreted as
synthetic workload evidence, not a production SLA.

This phase does not change the default backend behavior, add NumPy to core
dependencies, introduce ANN semantics, or change the SQLite schema. Further
work should evaluate representative embedding distributions, larger corpus
sizes, process RSS, cache rebuild under concurrent writes, and read/write
contention before considering a different default.


## Phase 1.39 — bounded SQLite snapshot existence probe

The opt-in NumPy cache warm-search path previously issued `SELECT COUNT(*)`
for the active embedding space solely to establish a SQLite read snapshot
before comparing `PRAGMA data_version`. Counting every matching index entry
was unnecessary: the caller only needs to perform a read against the target
table so that the transaction's snapshot is established.

The probe now uses `SELECT 1 ... LIMIT 1`. It preserves the before/after
`data_version` validation and the same read transaction used to load or
query the cached matrix and materialize top-k rows. For a non-empty space the
probe stops at the first matching index entry; for an empty space it returns
no row and the existing dependency-free fallback remains unchanged.

The benchmark `benchmarks/sqlite_snapshot_probe.py` compares the previous
count query with the bounded existence probe on the production-equivalent
embedding-space index. It verifies equivalent empty/non-empty semantics,
records both query plans, and reports p50/p95/p99 latency. It deliberately
does not enforce a timing threshold because SQLite runtime, cache state, and
runner contention vary. The benchmark uses synthetic rows and is not a
production latency guarantee.

No schema, dependency, cache budget, ranking, or ANN behavior changes.


## Phase 1.40 — allocation-aware exact NumPy top-k partition

The NumPy exact cache previously called `argpartition(-scores, k - 1)`, which
materialized a full-length negated score array before selecting the largest
scores. The partition now operates directly on ascending scores and takes the
last k indices. The cutoff is still computed from those k candidates, every
score tied at the cutoff is still included, and the final ordering remains
score descending then `chunk_id` ascending.

The benchmark `benchmarks/numpy_topk_partition.py` compares the previous
negated-score partition with the direct ascending partition at 1k/10k/100k
scores. It validates exact ordered top-k parity for random and tie-heavy score
sets and reports p50/p95/p99 latency. CI does not enforce a timing threshold;
the benchmark is evidence for allocation and latency behavior, not a
production SLA.

The change does not alter cosine scores, candidate recall, cache invalidation,
snapshot validation, or result materialization.
## Phase 1.73 — backend top-k tie semantics

The generic VectorStore contract now makes the top-k boundary distinction
explicit: deterministic ordering applies to the candidates a backend returns;
it does not guarantee deterministic membership when equal-score candidates
straddle the backend's cutoff. The backend capability audit is recorded in
docs/vector-search-topk-tie-contract.md.

No remote adapter was changed to over-fetch or download the full vector
inventory. The documented pagination/range APIs do not establish exhaustive,
stably ordered tie enumeration with bounded resource use. SQLite's exact scan
continues to provide deterministic tie membership for its computed scores.
A future remote exact-tie mode must be explicit, backend-specific, bounded,
snapshot-consistent, and report when its candidate bound prevents completeness.
