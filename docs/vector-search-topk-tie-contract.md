# Vector search top-k tie contract

## Contract

The generic VectorStore port accepts a query vector and a positive result
limit. A backend selects at most that many candidates. The shared ranking
helper then orders only the candidates it receives by:

1. Similarity score descending.
2. Chunk ID ascending.
3. Document ID ascending.

This makes the order of a fixed candidate set deterministic. It does not make
candidate membership deterministic when more than one candidate has the same
score at the backend's top-k boundary.

The distinction matters. Suppose k=2 and candidates A, B, and C all have the
same score. If the backend returns A and C, local sorting cannot recover B.
Over-fetching k+1 or k*2 only reduces the chance of a boundary split; it does
not guarantee that the complete tie group was retrieved.

## Backend capability audit

| Backend | Relevant documented capability | Why it does not establish complete, stable tie membership |
|---|---|---|
| SQLiteVectorStore | The dependency-free path ranks every vector in the selected embedding space with an exact cosine calculation and a bounded heap keyed by score and chunk ID. The NumPy path expands the top-k cutoff tie set and lexicographically selects by score and chunk ID. | Exact candidate membership is deterministic for the computed scores. Chunk IDs are unique within an embedding-space namespace due to the SQLite primary key. |
| Qdrant | Query points exposes score_threshold, limit, and offset. | Thresholding and offset pagination can retrieve more candidates, but the request contract does not define a secondary chunk/document ordering for equal scores. ANN search also does not imply exhaustive recall of every vector at a score boundary. |
| Milvus | Search accepts top-K limit. Range Search still returns top-K from the selected score range. SearchIterator retrieves results in batches but has a total-result limit; the Python MilvusClient search_iterator reference marks that limit deprecated and says offset is unsupported. | Iteration changes transport/page size, not the need to choose a finite candidate count. Range Search is still top-K, not an unbounded all-ties operation. |
| LanceDB | Vector KNN requires a limit. The Python query builder accepts limits up to 2^32-1 and supports offset, but its documentation warns that large limits can read large amounts of data into memory and cause out-of-memory failures. | A very large limit is not a bounded or safe tie-expansion strategy. Offset does not define a secondary key for ties. |
| Weaviate | Ranked vector search supports limit and offset pagination. The documented QUERY_MAXIMUM_RESULTS default is 10,000; offset plus limit cannot exceed that ceiling, and cursors do not work for ranked searches. | Pagination is bounded and does not document a stable secondary ordering for equal-distance results. It cannot guarantee the complete tie group beyond the ranked-query ceiling. |

## Engineering decision

Do not add automatic over-fetching as a claimed correctness fix. It is a heuristic
whose recall improvement depends on tie-group size, index behavior, and corpus
distribution. It also adds request cost and latency to every query.

Do not silently download every remote vector when a boundary tie is observed.
That changes a common top-k operation into an O(N*d) transfer and local scoring
path, with unbounded memory and network cost. list_vectors is an inspection
capability, not a search-time fallback.

A future exact remote tie mode must be explicit and backend-capability based. It
must define:
- Whether candidate enumeration is exhaustive for the configured index.
- A hard candidate, byte, and time budget.
- Behavior when the tie group exceeds that budget (fail or report truncation,
  never silently claim exactness).
- Snapshot consistency between initial search and tie expansion.
- Single-query and batch-query parity.

Until such a capability is proven for a backend and its supported versions, the
supported guarantee is deterministic ordering among returned candidates only.
SQLite retains deterministic exact top-k tie selection for its computed scores.

## References

- Qdrant Query points API: https://api.qdrant.tech/api-reference/search/query-points
- Milvus Range Search: https://milvus.io/docs/range-search.md
- Milvus Python Search Iterator API: https://milvus.io/api-reference/pymilvus/v3.0.x/MilvusClient/Vector/search_iterator.md
- LanceDB Python query builder: https://lancedb.github.io/lancedb/python/python/
- Weaviate vector similarity search and ranked pagination limits: https://docs.weaviate.io/weaviate/search/similarity
