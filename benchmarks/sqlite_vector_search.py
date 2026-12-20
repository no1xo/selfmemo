"""Compare exact SQLite cosine search with HNSW ANN using exact results as ground truth.

Optional benchmark dependencies: numpy and hnswlib. The benchmark does not
change the production SQLiteVectorStore implementation.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sqlite3
import statistics
import tempfile
import time
from pathlib import Path

from selfmemo import EmbeddingSpace, SQLiteVectorStore, VectorRecord


def parse_int_list(
    raw: str, *, name: str, minimum: int, maximum: int, sort_values: bool = True,
) -> tuple[int, ...]:
    parts = raw.split(",")
    if not parts or any(not part.strip() for part in parts):
        raise ValueError(f"{name} must be comma-separated integers without empty entries")
    try:
        values = [int(part.strip()) for part in parts]
    except ValueError as exc:
        raise ValueError(f"{name} must be comma-separated integers") from exc
    if not values or any(value < minimum or value > maximum for value in values):
        raise ValueError(f"{name} values must be from {minimum} to {maximum}")
    if len(values) != len(set(values)):
        raise ValueError(f"{name} must not contain duplicates")
    return tuple(sorted(values) if sort_values else values)


def _percentile(values: list[float], quantile: float) -> float:
    ordered = sorted(values)
    if not ordered:
        raise ValueError("percentile requires at least one value")
    index = max(0, math.ceil(quantile * len(ordered)) - 1)
    return ordered[index]


def _latency_summary(latencies: list[float]) -> dict[str, float]:
    return {
        "p50_ms": round(statistics.median(latencies) * 1000, 4),
        "p95_ms": round(_percentile(latencies, 0.95) * 1000, 4),
        "p99_ms": round(_percentile(latencies, 0.99) * 1000, 4),
        "mean_ms": round(statistics.fmean(latencies) * 1000, 4),
        "queries_per_second": round(len(latencies) / sum(latencies), 3) if sum(latencies) else 0.0,
    }


def _numpy_top_k(matrix, norms, query, chunk_ids, neighbors, np):
    query64 = np.asarray(query, dtype=np.float64)
    scores = (matrix @ query64) / (norms * np.linalg.norm(query64))
    partition = np.argpartition(-scores, neighbors - 1)[:neighbors]
    cutoff_score = float(np.min(scores[partition]))
    candidates = np.flatnonzero(scores >= cutoff_score)
    ordered = candidates[np.lexsort((chunk_ids[candidates], -scores[candidates]))][:neighbors]
    return [int(value) for value in chunk_ids[ordered]]


def _benchmark_packed_and_vec1(vectors, queries, exact_ids, neighbors, np, vec1_extension):
    vector_count, dimensions = vectors.shape
    connection = sqlite3.connect(":memory:")
    try:
        connection.execute(
            """CREATE TABLE packed_vectors (
                id INTEGER PRIMARY KEY, document_id TEXT NOT NULL, chunk_id TEXT NOT NULL,
                provider TEXT NOT NULL, model TEXT NOT NULL, version TEXT NOT NULL,
                dimensions INTEGER NOT NULL, vector BLOB NOT NULL,
                metadata_json TEXT NOT NULL, text TEXT NOT NULL
            )"""
        )
        connection.execute(
            "CREATE INDEX idx_packed_space ON packed_vectors(provider, model, version, dimensions)"
        )
        started = time.perf_counter()
        connection.executemany(
            """INSERT INTO packed_vectors(
                id, document_id, chunk_id, provider, model, version, dimensions,
                vector, metadata_json, text
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (
                (index, f"doc-{index:08d}", f"chunk-{index:08d}", "benchmark",
                 "sqlite-packed", "1", dimensions, sqlite3.Binary(vector.tobytes()), "{}",
                 f"synthetic vector {index}")
                for index, vector in enumerate(vectors)
            ),
        )
        packed_insert_seconds = time.perf_counter() - started
        page_count = connection.execute("PRAGMA page_count").fetchone()[0]
        page_size = connection.execute("PRAGMA page_size").fetchone()[0]
        packed_storage_bytes = int(page_count) * int(page_size)

        started = time.perf_counter()
        packed_rows = connection.execute(
            "SELECT id, vector FROM packed_vectors ORDER BY id"
        ).fetchall()
        packed_matrix = np.vstack([
            np.frombuffer(row[1], dtype=np.float32).astype(np.float64)
            for row in packed_rows
        ])
        packed_ids = np.fromiter((row[0] for row in packed_rows), dtype=np.int64, count=vector_count)
        packed_norms = np.linalg.norm(packed_matrix, axis=1)
        packed_cache_build_seconds = time.perf_counter() - started

        latencies = []
        exact_matches = 0
        for query_index, query in enumerate(queries):
            started = time.perf_counter()
            returned = _numpy_top_k(
                packed_matrix, packed_norms, query, packed_ids, neighbors, np
            )
            latencies.append(time.perf_counter() - started)
            exact_matches += returned == exact_ids[query_index]

        packed_report = {
            "insert_seconds": round(packed_insert_seconds, 6),
            "cache_build_seconds": round(packed_cache_build_seconds, 6),
            **_latency_summary(latencies),
            "exact_top_k_matches": exact_matches,
            "storage_bytes": packed_storage_bytes,
            "matrix_and_norms_bytes": int(
                packed_matrix.nbytes + packed_norms.nbytes + packed_ids.nbytes
            ),
            "estimated_raw_vector_bytes_float32": vector_count * dimensions * 4,
        }
    finally:
        connection.close()

    vec1_report = {"available": False, "reason": "no Vec1 extension path configured"}
    if vec1_extension:
        vec_connection = sqlite3.connect(":memory:")
        try:
            vec_connection.enable_load_extension(True)
            try:
                vec_connection.load_extension(vec1_extension)
            finally:
                vec_connection.enable_load_extension(False)
            vec1_version = vec_connection.execute("SELECT vec1_info()").fetchone()[0]
            vec_connection.execute("CREATE VIRTUAL TABLE vec1_vectors USING vec1(vector)")
            started = time.perf_counter()
            vec_connection.executemany(
                "INSERT INTO vec1_vectors(rowid, vector) VALUES (?, ?)",
                ((index, sqlite3.Binary(vector.tobytes())) for index, vector in enumerate(vectors)),
            )
            vec1_insert_seconds = time.perf_counter() - started
            started = time.perf_counter()
            vec_connection.execute(
                "INSERT INTO vec1_vectors(cmd, arg) VALUES('rebuild', '{index:\"flat\", distance:\"cos\"}')"
            )
            vec1_rebuild_seconds = time.perf_counter() - started
            vec1_latencies = []
            vec1_exact_matches = 0
            for query_index, query in enumerate(queries):
                started = time.perf_counter()
                rows = vec_connection.execute(
                    "SELECT rowid, distance FROM vec1_vectors(?, ?)",
                    (sqlite3.Binary(query.tobytes()), json.dumps({"K": neighbors})),
                ).fetchall()
                vec1_latencies.append(time.perf_counter() - started)
                returned = [int(row[0]) for row in rows]
                vec1_exact_matches += returned == exact_ids[query_index]
            pages = vec_connection.execute("PRAGMA page_count").fetchone()[0]
            page_size = vec_connection.execute("PRAGMA page_size").fetchone()[0]
            vec1_report = {
                "available": True,
                "version": vec1_version,
                "index_mode": "flat",
                "distance": "cosine",
                "insert_seconds": round(vec1_insert_seconds, 6),
                "rebuild_seconds": round(vec1_rebuild_seconds, 6),
                **_latency_summary(vec1_latencies),
                "exact_top_k_matches": vec1_exact_matches,
                "storage_bytes": int(pages) * int(page_size),
            }
        finally:
            vec_connection.close()

    return packed_report, vec1_report


def _run_case(*, vector_count: int, dimensions: int, query_count: int,
              neighbors: int, ef_values: tuple[int, ...], m_values: tuple[int, ...],
              ef_construction_values: tuple[int, ...], seed: int,
              vec1_extension: str | None) -> dict[str, object]:
    try:
        import hnswlib
        import numpy as np
    except ImportError as exc:
        raise ImportError(
            "install benchmark dependencies with: pip install numpy hnswlib"
        ) from exc

    rng = np.random.default_rng(seed + vector_count)
    vectors = rng.standard_normal((vector_count, dimensions), dtype=np.float32)
    vectors /= np.linalg.norm(vectors, axis=1, keepdims=True)
    queries = rng.standard_normal((query_count, dimensions), dtype=np.float32)
    queries /= np.linalg.norm(queries, axis=1, keepdims=True)

    space = EmbeddingSpace("benchmark", "sqlite-exact-vs-hnsw", "1", dimensions)
    store = SQLiteVectorStore(":memory:")
    records = [
        VectorRecord(
            document_id=f"doc-{index:08d}",
            chunk_id=f"chunk-{index:08d}",
            space=space,
            values=tuple(float(value) for value in vector),
            text=f"synthetic vector {index}",
        )
        for index, vector in enumerate(vectors)
    ]
    started = time.perf_counter()
    store.upsert_vectors(records)
    sqlite_build_seconds = time.perf_counter() - started
    del records

    exact_ids: list[list[int]] = []
    exact_latencies: list[float] = []
    store.search_vectors(queries[0].tolist(), space=space, limit=neighbors)
    for query in queries:
        started = time.perf_counter()
        results = store.search_vectors(query.tolist(), space=space, limit=neighbors)
        exact_latencies.append(time.perf_counter() - started)
        exact_ids.append([int(result.chunk_id.removeprefix("chunk-")) for result in results])

    # Build an optional in-memory float64 matrix once. This preserves exact
    # cosine ranking while moving the O(N*D) arithmetic from Python loops to
    # optimized native matrix multiplication.
    matrix_started = time.perf_counter()
    rows = store.list_vectors(space=space)
    matrix = np.empty((vector_count, dimensions), dtype=np.float64)
    chunk_ids = np.empty(vector_count, dtype=np.int64)
    if len(rows) != vector_count:
        raise RuntimeError("SQLite vector row count changed during benchmark matrix extraction")
    for row_index, row in enumerate(rows):
        matrix[row_index, :] = json.loads(row["vector_json"])
        chunk_ids[row_index] = int(row["chunk_id"].removeprefix("chunk-"))
    matrix_norms = np.linalg.norm(matrix, axis=1)
    numpy_build_seconds = time.perf_counter() - matrix_started
    # Warm up BLAS dispatch and any one-time native initialization outside
    # the measured query sample.
    matrix @ np.asarray(queries[0], dtype=np.float64)
    numpy_exact_latencies = []
    numpy_recalls = []
    for query_index, query in enumerate(queries):
        query64 = np.asarray(query, dtype=np.float64)
        started = time.perf_counter()
        scores = (matrix @ query64) / (matrix_norms * np.linalg.norm(query64))
        partition = np.argpartition(-scores, neighbors - 1)[:neighbors]
        cutoff_score = float(np.min(scores[partition]))
        # Include every vector tied at the kth score before deterministic
        # score-descending/chunk-id-ascending ordering. Sorting only the
        # partition can otherwise discard the correct tie-break winner.
        candidates = np.flatnonzero(scores >= cutoff_score)
        ordered = candidates[np.lexsort((chunk_ids[candidates], -scores[candidates]))][:neighbors]
        returned_ids = [int(value) for value in chunk_ids[ordered]]
        numpy_exact_latencies.append(time.perf_counter() - started)
        numpy_recalls.append(
            len(set(returned_ids).intersection(exact_ids[query_index])) / neighbors
        )

    packed_report, vec1_report = _benchmark_packed_and_vec1(
        vectors, queries, exact_ids, neighbors, np, vec1_extension
    )

    configurations = []
    for m, ef_construction in zip(m_values, ef_construction_values):
        index = hnswlib.Index(space="cosine", dim=dimensions)
        started = time.perf_counter()
        index.init_index(
            max_elements=vector_count, M=m,
            ef_construction=ef_construction, random_seed=seed,
        )
        index.add_items(vectors, ids=np.arange(vector_count, dtype=np.int64), num_threads=1)
        hnsw_build_seconds = time.perf_counter() - started
        index.set_num_threads(1)

        hnsw_results = []
        for requested_ef in ef_values:
            actual_ef = min(max(requested_ef, neighbors), vector_count)
            index.set_ef(actual_ef)
            # Warm up native code paths outside the measured query sample.
            index.knn_query(queries[:1], k=neighbors, num_threads=1)
            latencies = []
            recalls = []
            for query_index, query in enumerate(queries):
                started = time.perf_counter()
                labels, _ = index.knn_query(query.reshape(1, -1), k=neighbors, num_threads=1)
                latencies.append(time.perf_counter() - started)
                returned = set(int(value) for value in labels[0])
                recalls.append(len(returned.intersection(exact_ids[query_index])) / neighbors)
            hnsw_results.append({
                "requested_ef_search": requested_ef,
                "ef_search": actual_ef,
                **_latency_summary(latencies),
                "recall_at_k": round(statistics.fmean(recalls), 6),
            })

        with tempfile.TemporaryDirectory() as directory:
            index_path = Path(directory) / "hnsw.index"
            index.save_index(str(index_path))
            hnsw_index_bytes = index_path.stat().st_size
        configurations.append({
            "M": m,
            "ef_construction": ef_construction,
            "build_seconds": round(hnsw_build_seconds, 6),
            "serialized_index_bytes": hnsw_index_bytes,
            "results_by_ef": hnsw_results,
        })
        del index

    page_count = store._connection.execute("PRAGMA page_count").fetchone()[0]
    page_size = store._connection.execute("PRAGMA page_size").fetchone()[0]
    sqlite_storage_bytes = int(page_count) * int(page_size)
    store.close()

    exact_summary = _latency_summary(exact_latencies)
    return {
        "vector_count": vector_count,
        "dimensions": dimensions,
        "query_count": query_count,
        "k": neighbors,
        "sqlite_exact": {
            "build_seconds": round(sqlite_build_seconds, 6),
            **exact_summary,
            "storage_bytes": sqlite_storage_bytes,
        },
        "numpy_exact": {
            "matrix_build_seconds": round(numpy_build_seconds, 6),
            **_latency_summary(numpy_exact_latencies),
            "recall_at_k": round(statistics.fmean(numpy_recalls), 6),
            "matrix_and_norms_bytes": int(matrix.nbytes + matrix_norms.nbytes + chunk_ids.nbytes),
            "p50_speedup_vs_sqlite": round(
                exact_summary["p50_ms"] / _latency_summary(numpy_exact_latencies)["p50_ms"], 3
            ),
            "break_even_queries": (
                math.ceil(
                    numpy_build_seconds /
                    max(1e-12, statistics.fmean(exact_latencies) - statistics.fmean(numpy_exact_latencies))
                )
                if statistics.fmean(exact_latencies) > statistics.fmean(numpy_exact_latencies)
                else None
            ),
        },
        "sqlite_packed_blob_exact": packed_report,
        "sqlite_vec1_flat_exact": vec1_report,
        "hnsw_configurations": configurations,
        "estimated_raw_vector_bytes_float32": vector_count * dimensions * 4,
    }

def run_benchmark(args: argparse.Namespace) -> dict[str, object]:
    vector_counts = parse_int_list(
        args.vector_counts, name="vector_counts", minimum=100, maximum=100000,
    )
    ef_values = parse_int_list(args.ef_values, name="ef_values", minimum=1, maximum=100000)
    # These two lists are positional pairs; preserve user order rather than
    # sorting each independently and silently changing (M, ef_construction).
    m_values = parse_int_list(
        args.m_values, name="m_values", minimum=2, maximum=100, sort_values=False,
    )
    ef_construction_values = parse_int_list(
        args.ef_construction_values, name="ef_construction_values",
        minimum=10, maximum=1000, sort_values=False,
    )
    if len(m_values) != len(ef_construction_values):
        raise ValueError("m_values and ef_construction_values must contain the same number of entries")
    if isinstance(args.dimensions, bool) or not isinstance(args.dimensions, int) or not 2 <= args.dimensions <= 4096:
        raise ValueError("dimensions must be an integer from 2 to 4096")
    if isinstance(args.queries, bool) or not isinstance(args.queries, int) or not 5 <= args.queries <= 1000:
        raise ValueError("queries must be an integer from 5 to 1000")
    if isinstance(args.k, bool) or not isinstance(args.k, int) or not 1 <= args.k <= 1000:
        raise ValueError("k must be an integer from 1 to 1000")
    if any(args.k > count for count in vector_counts):
        raise ValueError("k cannot exceed any vector_count")
    max_vectors = max(vector_counts)
    if max_vectors * args.dimensions > 10_000_000:
        raise ValueError("largest vector_count * dimensions workload exceeds the 10,000,000-value safety limit")
    if args.queries * args.dimensions > 4_000_000:
        raise ValueError("queries * dimensions workload exceeds the 4,000,000-value safety limit")
    if isinstance(args.seed, bool) or not isinstance(args.seed, int) or args.seed < 0:
        raise ValueError("seed must be a non-negative integer")
    return {
        "benchmark": "sqlite-exact-vs-hnsw",
        "synthetic": True,
        "distance": "cosine",
        "hnsw_parameter_sweep": [
            {"M": m, "ef_construction": ef}
            for m, ef in zip(m_values, ef_construction_values)
        ],
        "ef_values": ef_values,
        "results": [
            _run_case(
                vector_count=count, dimensions=args.dimensions, query_count=args.queries,
                neighbors=args.k, ef_values=ef_values, m_values=m_values,
                ef_construction_values=ef_construction_values, seed=args.seed,
                vec1_extension=args.vec1_extension,
            )
            for count in vector_counts
        ],
        "limitations": [
            "Synthetic normalized Gaussian vectors; embedding distributions and metadata filters may change recall.",
            "Exact SQLite search is the ground-truth reference; HNSW results are approximate.",
            "HNSW serialized index size is reported, not total process RSS or peak native allocator usage.",
            "Index build time excludes vector generation and SQLite persistence setup.",
            "This benchmark evaluates search/index tradeoffs only; it does not implement crash-safe SQLite/HNSW dual-store persistence.",
        ],
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--vector-counts", default="1000,5000,10000")
    parser.add_argument("--dimensions", type=int, default=384)
    parser.add_argument("--queries", type=int, default=20)
    parser.add_argument("--k", type=int, default=10)
    parser.add_argument("--ef-values", default="64,128,256,512,1024")
    parser.add_argument("--m-values", default="16,32")
    parser.add_argument("--ef-construction-values", default="200,400")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--vec1-extension",
        default=os.environ.get("SELFMEMO_VEC1_EXTENSION"),
        help="Optional path to a loadable SQLite Vec1 extension (or SELFMEMO_VEC1_EXTENSION).",
    )
    args = parser.parse_args()
    try:
        report = run_benchmark(args)
    except (ValueError, ImportError, RuntimeError) as exc:
        parser.error(str(exc))
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
